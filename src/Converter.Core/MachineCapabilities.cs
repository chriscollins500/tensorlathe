using System.Runtime.InteropServices;
using Microsoft.Win32;

namespace ModelFormatConverter;

public sealed record ProcessorCapacity(string Name, string Architecture, int AvailableLogicalProcessors,
    int? PhysicalCores, int? Sockets, int? ProcessorGroups, int? PerformanceCores);
public sealed record GraphicsCapacity(string Name, long DedicatedBytes, long SharedBytes, bool CudaCasts,
    bool VulkanCasts = false, bool? Integrated = null);
public sealed record VolumeCapacity(string Root, long AvailableBytes, long TotalBytes);
public sealed record MachineCapabilities(ProcessorCapacity Processor, IReadOnlyList<GraphicsCapacity> Graphics,
    long? PhysicalMemoryBytes, long? AvailableMemoryBytes, string Power, int? BatteryPercent,
    IReadOnlyList<VolumeCapacity> Volumes, bool GgufBackend, bool LegacyWorker, bool RuntimeWorker)
{
    public static MachineCapabilities Read(params string?[] paths)
    {
        var cpu = new ProcessorCapacity(RuntimeInformation.ProcessArchitecture.ToString(),
            RuntimeInformation.OSArchitecture.ToString(), Environment.ProcessorCount, null, null, null, null);
        List<GraphicsCapacity> graphics = [];
        long? memory = null, available = null;
        string power = "Unknown";
        int? battery = null;
        if (OperatingSystem.IsWindows())
        {
            var topology = WindowsTopology.Read();
            cpu = cpu with { Name = ReadCpuName() ?? cpu.Name, PhysicalCores = topology.Cores, Sockets = topology.Sockets,
                ProcessorGroups = topology.Groups, PerformanceCores = topology.PerformanceCores };
            graphics = WindowsTopology.Graphics();
            var status = new MemoryStatus { Length = 64 };
            if (GlobalMemoryStatusEx(ref status))
            {
                memory = (long)status.TotalPhysical;
                available = (long)status.AvailablePhysical;
            }
            if (GetSystemPowerStatus(out var source))
            {
                power = source.Ac switch { 0 => "Battery", 1 => "AC", _ => "Unknown" };
                if ((source.BatteryFlags & 128) == 0 && source.Percent <= 100) battery = source.Percent;
            }
        }
        var volumes = new List<VolumeCapacity>();
        foreach (var root in paths.Where(p => !string.IsNullOrWhiteSpace(p)).Select(p => Path.GetPathRoot(Path.GetFullPath(p!)))
                     .OfType<string>().Distinct(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal))
        {
            try
            {
                var drive = new DriveInfo(root);
                if (drive.IsReady) volumes.Add(new VolumeCapacity(root, drive.AvailableFreeSpace, drive.TotalSize));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
        return new MachineCapabilities(cpu, graphics, memory, available, power, battery, volumes,
            GgmlCodec.Available, LegacyImporter.Available, RuntimeEvaluator.Available);
    }

    [System.Runtime.Versioning.SupportedOSPlatform("windows")]
    private static string? ReadCpuName()
    {
        try
        {
            using var key = Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
            return (key?.GetValue("ProcessorNameString") as string)?.Trim();
        }
        catch (Exception e) when (e is UnauthorizedAccessException or System.Security.SecurityException) { return null; }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatus
    {
        public uint Length, Load;
        public ulong TotalPhysical, AvailablePhysical, TotalPage, AvailablePage, TotalVirtual, AvailableVirtual, Extended;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PowerStatus
    {
        public byte Ac, BatteryFlags, Percent, Saver;
        public uint SecondsRemaining, FullSeconds;
    }

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("kernel32.dll", ExactSpelling = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatus status);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("kernel32.dll", ExactSpelling = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetSystemPowerStatus(out PowerStatus status);
}

internal static unsafe class WindowsTopology
{
    internal readonly record struct Layout(int? Cores, int? Sockets, int? Groups, int? PerformanceCores);

    internal static Layout Read()
    {
        uint bytes = 0;
        _ = GetLogicalProcessorInformationEx(0xffff, null, ref bytes);
        if (bytes < 8 || bytes > 16 * 1024 * 1024) return default;
        byte[] buffer = new byte[bytes];
        fixed (byte* start = buffer)
        {
            if (!GetLogicalProcessorInformationEx(0xffff, start, ref bytes)) return default;
            int cores = 0, sockets = 0, groups = 0, bestCount = 0;
            byte bestEfficiency = 0;
            for (uint offset = 0; bytes - offset >= 8;)
            {
                byte* entry = start + offset;
                uint relation = *(uint*)entry;
                uint size = *(uint*)(entry + 4);
                if (size < 8 || size > bytes - offset) return default;
                if (relation == 0 && size >= 10)
                {
                    cores++;
                    byte efficiency = entry[9];
                    if (efficiency > bestEfficiency) { bestEfficiency = efficiency; bestCount = 0; }
                    if (efficiency == bestEfficiency) bestCount++;
                }
                if (relation == 3) sockets++;
                if (relation == 4 && size >= 12) groups = *(ushort*)(entry + 10);
                offset += size;
            }
            return new Layout(cores > 0 ? cores : null, sockets > 0 ? sockets : null,
                groups > 0 ? groups : null, bestCount > 0 ? bestCount : null);
        }
    }

    internal static List<GraphicsCapacity> Graphics()
    {
        var cuda = CudaCasting.Names();
        var vulkan = VulkanCasting.Enumerate().GroupBy(device => device.Name, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(devices => devices.Key, devices => devices.All(device => device.Integrated), StringComparer.OrdinalIgnoreCase);
        var result = new List<GraphicsCapacity>();
        Guid factoryId = new("770aae78-f26f-4dba-a829-253c83d1b387");
        try
        {
            if (CreateDXGIFactory1(in factoryId, out nint factory) >= 0)
            {
                try
                {
                    nint* factoryMethods = *(nint**)factory;
                    var enumerate = (delegate* unmanaged[Stdcall]<nint, uint, nint*, int>)factoryMethods[12];
                    for (uint index = 0; index < 64; index++)
                    {
                        nint adapter = 0;
                        if (enumerate(factory, index, &adapter) < 0) break;
                        try
                        {
                            nint* adapterMethods = *(nint**)adapter;
                            var describe = (delegate* unmanaged[Stdcall]<nint, AdapterDescription*, int>)adapterMethods[10];
                            AdapterDescription record = default;
                            if (describe(adapter, &record) >= 0 && (record.Flags & 2) == 0)
                            {
                                string name = new string(record.Name).Trim();
                                result.Add(Capacity(name, (long)record.DedicatedVideo, (long)record.Shared));
                            }
                        }
                        finally { Marshal.Release(adapter); }
                    }
                }
                finally { Marshal.Release(factory); }
            }
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException) { }
        foreach (string name in cuda.Union(vulkan.Keys, StringComparer.OrdinalIgnoreCase)
                     .Where(name => !result.Any(g => g.Name.Equals(name, StringComparison.OrdinalIgnoreCase))))
            result.Add(Capacity(name, 0, 0));
        return result;

        GraphicsCapacity Capacity(string name, long dedicated, long shared)
        {
            bool hasVulkan = vulkan.TryGetValue(name, out bool integrated);
            return new GraphicsCapacity(name, dedicated, shared, cuda.Contains(name, StringComparer.OrdinalIgnoreCase),
                hasVulkan, hasVulkan ? integrated : null);
        }
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct AdapterDescription
    {
        public fixed char Name[128];
        public uint Vendor, Device, Subsystem, Revision;
        public nuint DedicatedVideo, DedicatedSystem, Shared;
        public uint AdapterLow;
        public int AdapterHigh;
        public uint Flags;
    }

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("dxgi.dll", ExactSpelling = true)]
    private static extern int CreateDXGIFactory1(in Guid guid, out nint factory);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("kernel32.dll", ExactSpelling = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetLogicalProcessorInformationEx(uint relationship, byte* buffer, ref uint length);
}
