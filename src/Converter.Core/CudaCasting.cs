using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace ModelFormatConverter;

internal interface IGpuCasting : IDisposable
{
    string Name { get; }
    string Api { get; }
    string? Uuid { get; }
    void Cast(byte[] source, int sourceOffset, int sourceBytes, byte[] output, int outputOffset, int outputBytes, string format);
}

internal sealed class CastBackend(DevicePreference preference, ResourcePreferences? resources) : IDisposable
{
    private sealed record Lane(IGpuCasting? Gpu, int Threads, double Milliseconds);
    private bool _selected;
    private bool _cpuTuned;
    private Lane[] _chosen = [];
    private readonly int _cpuLimit = Math.Min(Environment.ProcessorCount, resources?.CpuThreads ?? int.MaxValue);
    private readonly List<BackendTrial> _trials = [];
    private readonly List<IGpuCasting> _devices = [];
    private IReadOnlyList<int>? _cudaIds;
    private IReadOnlyList<VulkanCasting.Adapter>? _vulkanIds;
    private int _cpuThreads = 1;
    internal TransferTiles Tiles { get; } = new();
    internal IReadOnlyList<BackendTrial> Trials => _trials;
    internal string Device => _chosen.Length == 0
        ? (_cpuLimit > 1 ? $"CPU (up to {_cpuLimit} threads)" : "CPU")
        : string.Join(" + ", _chosen.Select(Label));

    internal ParallelOptions CpuOptions(CancellationToken token) => new()
    { CancellationToken = token, MaxDegreeOfParallelism = _cpuLimit };
    internal static bool RequiresGpu(DevicePreference choice) => choice is DevicePreference.Cuda or DevicePreference.Vulkan;
    private IReadOnlyList<int> CudaIds => _cudaIds ??= preference is DevicePreference.Auto or DevicePreference.Cuda ? CudaCasting.Enumerate() : [];
    private IReadOnlyList<VulkanCasting.Adapter> VulkanIds => _vulkanIds ??= preference is DevicePreference.Auto or DevicePreference.Vulkan
        ? VulkanCasting.Enumerate() : [];
    internal int CastTileBytes(string dtype) => dtype == "F32" && CudaIds.Count + VulkanIds.Count > 1 && resources?.GpuDevices != 1
        ? TransferTiles.MaximumInputBytes : 4 * 1024 * 1024;

    internal void Apply(byte[] source, int read, byte[] target, int write, string dtype, string format, string name,
        ref ErrorMeasure error)
    {
        if (dtype != "F32" && RequiresGpu(preference))
            throw new ConversionException($"This source dtype has no {preference} cast implementation.");
        bool largeTile = read >= 512 * 1024;
        bool tuneCpu = largeTile && !_cpuTuned;
        bool tuneGpu = dtype == "F32" && !_selected && preference != DevicePreference.Cpu && (largeTile || RequiresGpu(preference));
        if (tuneCpu || tuneGpu)
        {
            _cpuTuned = true;
            _selected |= tuneGpu;
            Benchmark(source, read, target, write, dtype, format, name, ref error);
            return;
        }
        if (dtype == "F32" && _chosen.Any(lane => lane.Gpu is not null))
        {
            try
            {
                MixedCast(_chosen, source, read, target, format, name, ref error);
                return;
            }
            catch (Exception e) when (preference == DevicePreference.Auto && IsCastFailure(e))
            {
                _chosen = [new Lane(null, _cpuThreads, 1)];
                _trials.Add(new BackendTrial("CPU fallback after a device error", 0, true));
                foreach (var device in _devices) device.Dispose();
                _devices.Clear();
            }
        }
        ParallelCast(source, read, target, write, dtype, format, name, _cpuThreads, ref error);
    }

    private void Benchmark(byte[] source, int read, byte[] target, int write, string dtype, string format, string name,
        ref ErrorMeasure error)
    {
        Quantization.Cast(source.AsSpan(0, read), target.AsSpan(0, write), dtype, format, name, ref error);
        var candidate = new byte[write];
        var cpuCheck = new ErrorMeasure();
        long start = Stopwatch.GetTimestamp();
        Quantization.Cast(source.AsSpan(0, read), candidate, dtype, format, name, ref cpuCheck);
        double cpuMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        _trials.Add(new BackendTrial("CPU", cpuMs, true));
        var cpu = new Lane(null, 1, cpuMs);
        foreach (int threads in new[] { Math.Min(2, _cpuLimit), Math.Min(4, _cpuLimit), _cpuLimit }.Distinct().Where(t => t > 1))
        {
            start = Stopwatch.GetTimestamp();
            var ignored = new ErrorMeasure();
            ParallelCast(source, read, candidate, write, dtype, format, name, threads, ref ignored);
            double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            bool equal = candidate.AsSpan().SequenceEqual(target.AsSpan(0, write));
            var alternative = new Lane(null, threads, elapsed);
            _trials.Add(new BackendTrial(Label(alternative), elapsed, equal));
            if (equal && elapsed * 1.05 < cpu.Milliseconds) cpu = alternative;
        }
        _cpuThreads = cpu.Threads;
        var lanes = new List<Lane>();
        if (dtype == "F32")
        {
            foreach (int device in CudaIds) TestGpu($"CUDA device {device}", () => new CudaCasting(device));
            foreach (var device in VulkanIds) TestGpu($"{device.Name} (Vulkan)", () => new VulkanCasting(device));
        }
        if (lanes.Count == 0 && RequiresGpu(preference))
            throw new ConversionException($"No {preference} device produced the reference cast bytes.");
        var gpus = new List<Lane>();
        foreach (var lane in lanes.OrderBy(lane => lane.Milliseconds))
        {
            if (gpus.Any(selected => SameAdapter(selected.Gpu!, lane.Gpu!))) continue;
            gpus.Add(lane);
            if (gpus.Count >= (resources?.GpuDevices ?? int.MaxValue)) break;
        }
        Lane[] candidates = RequiresGpu(preference) ? [.. gpus] : [cpu, .. gpus];
        Lane fastest = candidates.OrderBy(lane => lane.Milliseconds).First();
        if (preference == DevicePreference.Auto && fastest.Milliseconds * 1.05 >= cpu.Milliseconds) fastest = cpu;
        _chosen = [fastest];
        if (candidates.Length >= 2 && read >= 2 * 1024 * 1024 &&
            WorkPartition.Allocate(read / 4, Rates(candidates)).Length >= 2)
        {
            try
            {
                start = Stopwatch.GetTimestamp();
                var ignored = new ErrorMeasure();
                MixedCast(candidates, source, read, candidate, format, name, ref ignored);
                double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                bool equal = candidate.AsSpan().SequenceEqual(target.AsSpan(0, write));
                _trials.Add(new BackendTrial(string.Join(" + ", candidates.Select(Label)), elapsed, equal));
                if (equal && elapsed * 1.08 < fastest.Milliseconds) _chosen = candidates;
            }
            catch (Exception e) when (IsCastFailure(e))
            {
                _trials.Add(new BackendTrial("Combined cast", 0, false));
            }
        }
        foreach (var device in _devices.Where(device => _chosen.All(lane => lane.Gpu != device)).ToArray())
        {
            device.Dispose();
            _devices.Remove(device);
        }

        void TestGpu(string fallbackName, Func<IGpuCasting> create)
        {
            IGpuCasting? gpu = null;
            try
            {
                gpu = create();
                // Warm up transfers and adapter allocation before comparing throughput.
                gpu.Cast(source, 0, read, candidate, 0, write, format);
                start = Stopwatch.GetTimestamp();
                gpu.Cast(source, 0, read, candidate, 0, write, format);
                var ignored = new ErrorMeasure();
                CheckGpuResult(source.AsSpan(0, read), candidate, format, name, ref ignored);
                double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                bool equal = candidate.AsSpan().SequenceEqual(target.AsSpan(0, write));
                var lane = new Lane(gpu, 1, elapsed);
                _trials.Add(new BackendTrial(Label(lane), elapsed, equal));
                if (!equal) return;
                lanes.Add(lane);
                _devices.Add(gpu);
                gpu = null;
            }
            catch (ConversionException)
            {
                _trials.Add(new BackendTrial(gpu is null ? fallbackName : $"{gpu.Name} ({gpu.Api} casts)", 0, false));
            }
            finally { gpu?.Dispose(); }
        }
    }

    private static bool IsCastFailure(Exception error) => error is ConversionException ||
        error is AggregateException aggregate && aggregate.Flatten().InnerExceptions.All(e => e is ConversionException);

    private static bool SameAdapter(IGpuCasting first, IGpuCasting second) => first.Uuid is { } a && second.Uuid is { } b
        ? a == b : first.Api != second.Api && first.Name.Equals(second.Name, StringComparison.OrdinalIgnoreCase);

    private static string Label(Lane lane) => lane.Gpu is not null ? $"{lane.Gpu.Name} ({lane.Gpu.Api} casts)" :
        lane.Threads == 1 ? "CPU" : $"CPU ({lane.Threads} threads)";

    private static double[] Rates(IEnumerable<Lane> lanes) => lanes.Select(lane => 1 / Math.Max(0.001, lane.Milliseconds)).ToArray();

    private static void MixedCast(Lane[] lanes, byte[] source, int read, byte[] target, string format, string name,
        ref ErrorMeasure error)
    {
        var slices = WorkPartition.Allocate(read / 4, Rates(lanes));
        try
        {
            if (slices.Length == 1) Encode(slices[0]);
            else Parallel.ForEach(slices, new ParallelOptions { MaxDegreeOfParallelism = slices.Length }, Encode);
        }
        catch (AggregateException e) when (IsCastFailure(e)) { throw (ConversionException)e.Flatten().InnerExceptions[0]; }
        CheckGpuResult(source.AsSpan(0, read), target.AsSpan(0, read / 2), format, name, ref error);

        void Encode(WorkSlice slice)
        {
            var lane = lanes[slice.Device];
            if (lane.Gpu is not null)
                lane.Gpu.Cast(source, slice.Start * 4, slice.Count * 4, target, slice.Start * 2, slice.Count * 2, format);
            else
            {
                var ignored = new ErrorMeasure();
                Quantization.Cast(source.AsSpan(slice.Start * 4, slice.Count * 4), target.AsSpan(slice.Start * 2, slice.Count * 2),
                    "F32", format, name, ref ignored);
            }
        }
    }

    private static void ParallelCast(byte[] source, int read, byte[] target, int write, string dtype, string format, string name,
        int threads, ref ErrorMeasure error)
    {
        int count = write / 2;
        int lanes = Math.Min(threads, count / 32768);
        if (lanes < 2)
        {
            Quantization.Cast(source.AsSpan(0, read), target.AsSpan(0, write), dtype, format, name, ref error);
            return;
        }
        int width = BinaryInput.Width(dtype);
        int tile = (count / lanes / 64) * 64;
        var errors = new ErrorMeasure[lanes];
        try
        {
            Parallel.For(0, lanes, new ParallelOptions { MaxDegreeOfParallelism = lanes }, index =>
            {
                int offset = index * tile;
                int length = index == lanes - 1 ? count - offset : tile;
                Quantization.Cast(source.AsSpan(offset * width, length * width), target.AsSpan(offset * 2, length * 2), dtype, format,
                    name, ref errors[index]);
            });
        }
        catch (AggregateException e) when (IsCastFailure(e)) { throw (ConversionException)e.Flatten().InnerExceptions[0]; }
        foreach (var measured in errors) error.Merge(measured);
    }

    private static void CheckGpuResult(ReadOnlySpan<byte> source, ReadOnlySpan<byte> output, string target,
        string tensor, ref ErrorMeasure error)
    {
        int mask = target == "F16" ? 0x7c00 : 0x7f80;
        int index = 0;
        foreach (ushort u in MemoryMarshal.Cast<byte, ushort>(output))
        {
            if ((u & mask) == mask)
                throw new ConversionException($"{tensor} contains nonfinite values or exceeds the target dtype range.");
            if ((index & 63) == 0)
            {
                float original = BinaryPrimitives.ReadSingleLittleEndian(source[(index * 4)..]);
                float value = target == "F16" ? (float)BitConverter.UInt16BitsToHalf(u) :
                    BitConverter.Int32BitsToSingle(u << 16);
                error.Add(original, value);
            }
            index++;
        }
    }

    public void Dispose()
    {
        foreach (var device in _devices) device.Dispose();
    }
}

internal sealed unsafe class CudaCasting : IGpuCasting
{
    private nint _context;
    private nint _module;
    private ulong _source;
    private ulong _destination;
    private nuint _capacity;
    private nint _fp16;
    private nint _bf16;
    public string Name { get; }
    public string Api => "CUDA";
    public string? Uuid { get; }

    internal static IReadOnlyList<int> Enumerate()
    {
        if (!OperatingSystem.IsWindows()) return [];
        try
        {
            if (Init(0) != 0 || DeviceGetCount(out int count) != 0) return [];
            var devices = new List<int>();
            for (int i = 0; i < count; i++)
                if (DeviceGet(out int device, i) == 0 && DeviceGetAttribute(out int major, 75, device) == 0 && major >= 8)
                    devices.Add(device);
            return devices;
        }
        catch (DllNotFoundException) { return []; }
        catch (EntryPointNotFoundException) { return []; }
    }

    internal static IReadOnlyList<string> Names()
    {
        var names = new List<string>();
        foreach (int device in Enumerate())
        {
            var name = new byte[128];
            if (DeviceGetName(name, name.Length, device) == 0)
                names.Add(Encoding.UTF8.GetString(name).TrimEnd('\0'));
        }
        return names;
    }

    internal CudaCasting(int device)
    {
        Name = $"CUDA device {device}";
        try
        {
            var name = new byte[128];
            Check(DeviceGetName(name, name.Length, device), "read device");
            Name = Encoding.UTF8.GetString(name).TrimEnd('\0');
            var id = stackalloc byte[16];
            try { if (DeviceGetUuid(id, device) == 0) Uuid = Convert.ToHexString(new ReadOnlySpan<byte>(id, 16)); }
            catch (EntryPointNotFoundException) { }
            Check(ContextCreate(out _context, 0, device), "create context");
            var code = Encoding.ASCII.GetBytes(Ptx + '\0');
            fixed (byte* ptx = code)
                Check(ModuleLoadData(out _module, ptx), "load PTX");
            fixed (byte* symbol = "f32_fp16\0"u8)
                Check(ModuleGetFunction(out _fp16, _module, symbol), "load FP16 cast");
            fixed (byte* symbol = "f32_bf16\0"u8)
                Check(ModuleGetFunction(out _bf16, _module, symbol), "load BF16 cast");
            Check(ContextSetCurrent(0), "release the device context");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public void Cast(byte[] source, int sourceOffset, int size, byte[] target, int targetOffset, int output, string dtype)
    {
        ObjectDisposedException.ThrowIf(_context == 0, this);
        Check(ContextSetCurrent(_context), "select context");
        try
        {
            CastCurrent(source, sourceOffset, size, target, targetOffset, output, dtype);
        }
        catch
        {
            CheckCleanup(ContextSetCurrent(0), "release the device context");
            throw;
        }
        Check(ContextSetCurrent(0), "release the device context");
    }

    private void CastCurrent(byte[] source, int sourceOffset, int size, byte[] target, int targetOffset, int output, string dtype)
    {
        if (_capacity < (nuint)size)
        {
            ReleaseBuffers();
            Check(MemAlloc(out _source, (nuint)size), "allocate input buffer");
            Check(MemAlloc(out _destination, (nuint)output), "allocate output buffer");
            _capacity = (nuint)size;
        }
        uint n = checked((uint)size / 4);
        ulong x = _source, y = _destination;
        nint* args = stackalloc nint[3] { (nint)(&x), (nint)(&y), (nint)(&n) };
        fixed (byte* origin = source)
        fixed (byte* result = target)
        {
            Check(CopyToDevice(x, origin + sourceOffset, (nuint)size), "upload cast input");
            Check(LaunchKernel(dtype == "F16" ? _fp16 : _bf16, (n + 255) / 256, 1, 1, 256, 1, 1, 0, 0, args, null),
                "convert weights");
            Check(CopyFromDevice(result + targetOffset, y, (nuint)output), "read cast output");
        }
    }

    private static void Check(int result, string call)
    {
        if (result != 0) throw new ConversionException($"CUDA could not {call} (driver status {result}).");
    }

    private static void CheckCleanup(int result, string call)
    {
        if (result != 0) Trace.TraceWarning($"CUDA could not {call} (driver status {result}).");
    }

    private void ReleaseBuffers(bool disposing = false)
    {
        _capacity = 0;
        Release(ref _source, "free the input buffer");
        Release(ref _destination, "free the output buffer");

        void Release(ref ulong address, string operation)
        {
            if (address == 0) return;
            int result = MemFree(address);
            if (result == 0) address = 0;
            else if (disposing) CheckCleanup(result, operation);
            else Check(result, operation);
        }
    }

    public void Dispose()
    {
        if (_context == 0) return;
        int current = ContextSetCurrent(_context);
        if (current == 0)
        {
            ReleaseBuffers(disposing: true);
            if (_module != 0) CheckCleanup(ModuleUnload(_module), "unload the module");
            _module = 0;
        }
        else CheckCleanup(current, "select the context for cleanup");
        int destroyed = ContextDestroy(_context);
        if (destroyed == 0) _context = 0;
        else CheckCleanup(destroyed, "destroy the context");
    }

    // Use the driver that shipped with the GPU. The kernels need no CUDA toolkit or Python runtime.
    private static readonly string Ptx = ".version 7.1\n.target sm_80\n.address_size 64\n" +
        Kernel("f32_fp16", "f16") + Kernel("f32_bf16", "bf16");

    private static string Kernel(string entry, string type) =>
        ".visible .entry " + entry + "(" +
        ".param .u64 px, .param .u64 py, .param .u32 pn) {\n" +
        ".reg .b64 %p0,%p1,%p2,%p3; .reg .b32 %a,%b,%c,%i,%n; .reg .b16 %q; .reg .f32 %f; .reg .pred %stop;\n" +
        "ld.param.u64 %p0,[px]; ld.param.u64 %p1,[py]; ld.param.u32 %n,[pn];\n" +
        "mov.u32 %a,%ctaid.x; mov.u32 %b,%ntid.x; mov.u32 %c,%tid.x; mad.lo.u32 %i,%a,%b,%c;\n" +
        "setp.ge.u32 %stop,%i,%n; @%stop bra done;\n" +
        "mul.wide.u32 %p2,%i,4; add.u64 %p2,%p0,%p2; ld.global.f32 %f,[%p2];\n" +
        "cvt.rn." + type + ".f32 %q,%f; mul.wide.u32 %p3,%i,2; add.u64 %p3,%p1,%p3; st.global.b16 [%p3],%q;\n" +
        "done: ret; }\n";

    private const string Driver = "nvcuda.dll";
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuInit")] private static extern int Init(uint flags);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuDeviceGetCount")] private static extern int DeviceGetCount(out int n);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuDeviceGet")] private static extern int DeviceGet(out int d, int i);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuDeviceGetAttribute")] private static extern int DeviceGetAttribute(out int value, int attribute, int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuDeviceGetName")] private static extern int DeviceGetName([Out] byte[] buffer, int size, int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuDeviceGetUuid")] private static extern int DeviceGetUuid(byte* uuid, int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuCtxCreate_v2")] private static extern int ContextCreate(out nint context, uint flags, int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuCtxDestroy_v2")] private static extern int ContextDestroy(nint context);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuCtxSetCurrent")] private static extern int ContextSetCurrent(nint context);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuModuleLoadData")] private static extern int ModuleLoadData(out nint module, byte* text);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuModuleGetFunction", ExactSpelling = true)]
    private static extern int ModuleGetFunction(out nint function, nint module, byte* name);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuModuleUnload")] private static extern int ModuleUnload(nint module);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuMemAlloc_v2")] private static extern int MemAlloc(out ulong ptr, nuint bytes);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuMemFree_v2")] private static extern int MemFree(ulong ptr);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuMemcpyHtoD_v2")] private static extern int CopyToDevice(ulong dest, byte* source, nuint bytes);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuMemcpyDtoH_v2")] private static extern int CopyFromDevice(byte* dest, ulong source, nuint bytes);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport(Driver, EntryPoint = "cuLaunchKernel")] private static extern int LaunchKernel(nint fn,
        uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint sharedBytes, nint stream, nint* args, nint* extra);
}
