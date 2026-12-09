using System.Runtime.InteropServices;
using Silk.NET.Vulkan;
using VkBuffer = Silk.NET.Vulkan.Buffer;

namespace ModelFormatConverter;

internal sealed unsafe class VulkanCasting : IGpuCasting
{
    internal sealed record Adapter(int Index, string Name, string? Uuid, bool Integrated);

    private readonly Vk _vk;
    private Instance _instance;
    private PhysicalDevice _physical;
    private Device _device;
    private Queue _queue;
    private CommandPool _commands;
    private CommandBuffer _command;
    private DescriptorSetLayout _bindings;
    private DescriptorPool _descriptors;
    private DescriptorSet _set;
    private PipelineLayout _layout;
    private Pipeline _pipeline;
    private HostBuffer? _input;
    private HostBuffer? _output;

    public string Name { get; }
    public string Api => "Vulkan";
    public string? Uuid { get; }

    internal static IReadOnlyList<Adapter> Enumerate()
    {
        try
        {
            using var vk = Vk.GetApi();
            Instance instance = CreateInstance(vk, out bool deviceIds);
            try
            {
                var result = new List<Adapter>();
                var devices = PhysicalDevices(vk, instance);
                for (int i = 0; i < devices.Length; i++)
                {
                    vk.GetPhysicalDeviceProperties(devices[i], out var properties);
                    if (properties.DeviceType is not (PhysicalDeviceType.DiscreteGpu or PhysicalDeviceType.IntegratedGpu or
                        PhysicalDeviceType.VirtualGpu) || ComputeFamily(vk, devices[i]) is null)
                        continue;
                    vk.GetPhysicalDeviceMemoryProperties(devices[i], out var memory);
                    if (!HasCoherentMemory(memory)) continue;
                    string? uuid = null;
                    if (deviceIds && properties.ApiVersion >= Vk.Version11)
                    {
                        var id = new PhysicalDeviceIDProperties { SType = StructureType.PhysicalDeviceIDProperties };
                        var details = new PhysicalDeviceProperties2 { SType = StructureType.PhysicalDeviceProperties2, PNext = &id };
                        vk.GetPhysicalDeviceProperties2(devices[i], &details);
                        var bytes = new ReadOnlySpan<byte>(id.DeviceUuid, 16);
                        if (bytes.ContainsAnyExcept((byte)0)) uuid = Convert.ToHexString(bytes);
                    }
                    string name = Marshal.PtrToStringUTF8((nint)properties.DeviceName) ?? $"Vulkan device {i}";
                    result.Add(new Adapter(i, name.Trim(), uuid, properties.DeviceType == PhysicalDeviceType.IntegratedGpu));
                }
                return result;
            }
            finally { vk.DestroyInstance(instance, null); }
        }
        catch (Exception error) when (Unavailable(error)) { return []; }
    }

    internal VulkanCasting(Adapter adapter)
    {
        Name = adapter.Name;
        Uuid = adapter.Uuid;
        try { _vk = Vk.GetApi(); }
        catch (Exception error) when (Unavailable(error))
        { throw new ConversionException($"The Vulkan loader is unavailable. {error.Message}"); }

        try
        {
            _instance = CreateInstance(_vk, out _);
            var devices = PhysicalDevices(_vk, _instance);
            if ((uint)adapter.Index >= devices.Length) throw new ConversionException("The Vulkan adapter is no longer present.");
            _physical = devices[adapter.Index];
            uint family = ComputeFamily(_vk, _physical) ?? throw new ConversionException("The Vulkan adapter has no compute queue.");
            float priority = 1;
            var request = new DeviceQueueCreateInfo
            {
                SType = StructureType.DeviceQueueCreateInfo, QueueFamilyIndex = family, QueueCount = 1, PQueuePriorities = &priority
            };
            var info = new DeviceCreateInfo { SType = StructureType.DeviceCreateInfo, QueueCreateInfoCount = 1, PQueueCreateInfos = &request };
            Check(_vk.CreateDevice(_physical, &info, null, out _device), "create compute device");
            _vk.CurrentDevice = _device;
            _vk.GetDeviceQueue(_device, family, 0, out _queue);
            CreatePipeline();
            var pool = new CommandPoolCreateInfo { SType = StructureType.CommandPoolCreateInfo, QueueFamilyIndex = family };
            Check(_vk.CreateCommandPool(_device, &pool, null, out _commands), "create command pool");
            var commands = new CommandBufferAllocateInfo
            {
                SType = StructureType.CommandBufferAllocateInfo, CommandPool = _commands,
                Level = CommandBufferLevel.Primary, CommandBufferCount = 1
            };
            Check(_vk.AllocateCommandBuffers(_device, &commands, out _command), "allocate compute command");
        }
        catch (Exception error)
        {
            Dispose();
            if (!Unavailable(error)) throw;
            throw new ConversionException($"Vulkan compute could not start. {error.Message}");
        }
    }

    private static bool Unavailable(Exception error) => error is ConversionException or DllNotFoundException or
        EntryPointNotFoundException or TypeInitializationException or PlatformNotSupportedException;

    private static Instance CreateInstance(Vk vk, out bool deviceIds)
    {
        uint version = 0;
        try { deviceIds = vk.EnumerateInstanceVersion(&version) == Result.Success && version >= Vk.Version11; }
        catch (EntryPointNotFoundException) { deviceIds = false; }
        var app = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = deviceIds ? Vk.Version11 : Vk.Version10 };
        var info = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &app };
        Check(vk.CreateInstance(&info, null, out var instance), "create compute instance");
        vk.CurrentInstance = instance;
        return instance;
    }

    private static PhysicalDevice[] PhysicalDevices(Vk vk, Instance instance)
    {
        uint count = 0;
        Check(vk.EnumeratePhysicalDevices(instance, &count, null), "count devices");
        if (count == 0 || count > 128) return [];
        var devices = new PhysicalDevice[count];
        fixed (PhysicalDevice* pointer = devices)
            Check(vk.EnumeratePhysicalDevices(instance, &count, pointer), "list devices");
        return devices[..(int)count];
    }

    private static uint? ComputeFamily(Vk vk, PhysicalDevice device)
    {
        uint count = 0;
        vk.GetPhysicalDeviceQueueFamilyProperties(device, &count, null);
        if (count == 0 || count > 256) return null;
        var families = new QueueFamilyProperties[count];
        fixed (QueueFamilyProperties* pointer = families)
            vk.GetPhysicalDeviceQueueFamilyProperties(device, &count, pointer);
        uint? fallback = null;
        for (uint i = 0; i < count; i++)
        {
            var family = families[i];
            if (family.QueueCount == 0 || (family.QueueFlags & QueueFlags.ComputeBit) == 0) continue;
            if ((family.QueueFlags & QueueFlags.GraphicsBit) == 0) return i;
            fallback ??= i;
        }
        return fallback;
    }

    private const MemoryPropertyFlags HostMemory = MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit;

    private static bool HasCoherentMemory(PhysicalDeviceMemoryProperties memory)
    {
        for (int i = 0; i < memory.MemoryTypeCount; i++)
            if ((memory.MemoryTypes[i].PropertyFlags & HostMemory) == HostMemory) return true;
        return false;
    }

    private void CreatePipeline()
    {
        var bindings = stackalloc DescriptorSetLayoutBinding[2];
        for (uint index = 0; index < 2; index++)
            bindings[index] = new DescriptorSetLayoutBinding
            {
                Binding = index, DescriptorCount = 1, DescriptorType = DescriptorType.StorageBuffer, StageFlags = ShaderStageFlags.ComputeBit
            };
        var bindingInfo = new DescriptorSetLayoutCreateInfo
        { SType = StructureType.DescriptorSetLayoutCreateInfo, BindingCount = 2, PBindings = bindings };
        Check(_vk.CreateDescriptorSetLayout(_device, &bindingInfo, null, out _bindings), "create buffer bindings");
        var binding = _bindings;
        var push = new PushConstantRange { StageFlags = ShaderStageFlags.ComputeBit, Size = 8 };
        var layoutInfo = new PipelineLayoutCreateInfo
        {
            SType = StructureType.PipelineLayoutCreateInfo, SetLayoutCount = 1, PSetLayouts = &binding,
            PushConstantRangeCount = 1, PPushConstantRanges = &push
        };
        Check(_vk.CreatePipelineLayout(_device, &layoutInfo, null, out _layout), "create compute layout");
        var poolSize = new DescriptorPoolSize { Type = DescriptorType.StorageBuffer, DescriptorCount = 2 };
        var poolInfo = new DescriptorPoolCreateInfo
        { SType = StructureType.DescriptorPoolCreateInfo, MaxSets = 1, PoolSizeCount = 1, PPoolSizes = &poolSize };
        Check(_vk.CreateDescriptorPool(_device, &poolInfo, null, out _descriptors), "create buffer binding pool");
        var setInfo = new DescriptorSetAllocateInfo
        { SType = StructureType.DescriptorSetAllocateInfo, DescriptorPool = _descriptors, DescriptorSetCount = 1, PSetLayouts = &binding };
        Check(_vk.AllocateDescriptorSets(_device, &setInfo, out _set), "allocate buffer bindings");

        using var stream = typeof(VulkanCasting).Assembly.GetManifestResourceStream("ModelFormatConverter.Fp32Cast.spv")
            ?? throw new ConversionException("The packaged Vulkan cast shader is missing.");
        byte[] shaderBytes = new byte[stream.Length];
        stream.ReadExactly(shaderBytes);
        fixed (byte* shaderCode = shaderBytes)
        {
            var shaderInfo = new ShaderModuleCreateInfo
            { SType = StructureType.ShaderModuleCreateInfo, CodeSize = (nuint)shaderBytes.Length, PCode = (uint*)shaderCode };
            Check(_vk.CreateShaderModule(_device, &shaderInfo, null, out var shader), "load cast shader");
            try
            {
                var main = stackalloc byte[] { (byte)'m', (byte)'a', (byte)'i', (byte)'n', 0 };
                var stage = new PipelineShaderStageCreateInfo
                { SType = StructureType.PipelineShaderStageCreateInfo, Stage = ShaderStageFlags.ComputeBit, Module = shader, PName = main };
                var pipelineInfo = new ComputePipelineCreateInfo
                { SType = StructureType.ComputePipelineCreateInfo, Stage = stage, Layout = _layout, BasePipelineIndex = -1 };
                Check(_vk.CreateComputePipelines(_device, default, 1, &pipelineInfo, null, out _pipeline), "compile cast shader");
            }
            finally { _vk.DestroyShaderModule(_device, shader, null); }
        }
    }

    public void Cast(byte[] source, int sourceOffset, int sourceBytes, byte[] output, int outputOffset, int outputBytes, string format)
    {
        if (sourceBytes == 0) return;
        int packedBytes = (outputBytes + 3) & ~3;
        _input = EnsureBuffer(_input, sourceBytes);
        _output = EnsureBuffer(_output, packedBytes, readback: true);
        source.AsSpan(sourceOffset, sourceBytes).CopyTo(new Span<byte>(_input.Pointer, sourceBytes));

        var inputs = stackalloc DescriptorBufferInfo[2];
        inputs[0] = new DescriptorBufferInfo { Buffer = _input.Buffer, Range = (ulong)sourceBytes };
        inputs[1] = new DescriptorBufferInfo { Buffer = _output.Buffer, Range = (ulong)packedBytes };
        var writes = stackalloc WriteDescriptorSet[2];
        for (uint index = 0; index < 2; index++)
            writes[index] = new WriteDescriptorSet
            {
                SType = StructureType.WriteDescriptorSet, DstSet = _set, DstBinding = index, DescriptorCount = 1,
                DescriptorType = DescriptorType.StorageBuffer, PBufferInfo = inputs + index
            };
        _vk.UpdateDescriptorSets(_device, 2, writes, 0, null);

        Check(_vk.ResetCommandPool(_device, _commands, 0), "reuse compute command");
        var begin = new CommandBufferBeginInfo { SType = StructureType.CommandBufferBeginInfo, Flags = CommandBufferUsageFlags.OneTimeSubmitBit };
        Check(_vk.BeginCommandBuffer(_command, &begin), "begin cast command");
        _vk.CmdBindPipeline(_command, PipelineBindPoint.Compute, _pipeline);
        var bindings = _set;
        _vk.CmdBindDescriptorSets(_command, PipelineBindPoint.Compute, _layout, 0, 1, &bindings, 0, null);
        uint count = (uint)sourceBytes / 4;
        var parameters = stackalloc uint[] { count, format == "BF16" ? 1u : 0u };
        _vk.CmdPushConstants(_command, _layout, ShaderStageFlags.ComputeBit, 0, 8, parameters);
        _vk.CmdDispatch(_command, (count + 127) / 128, 1, 1);
        var barrier = new MemoryBarrier
        { SType = StructureType.MemoryBarrier, SrcAccessMask = AccessFlags.ShaderWriteBit, DstAccessMask = AccessFlags.HostReadBit };
        _vk.CmdPipelineBarrier(_command, PipelineStageFlags.ComputeShaderBit, PipelineStageFlags.HostBit, 0, 1, &barrier, 0, null, 0, null);
        Check(_vk.EndCommandBuffer(_command), "finish cast command");
        var command = _command;
        var submit = new SubmitInfo { SType = StructureType.SubmitInfo, CommandBufferCount = 1, PCommandBuffers = &command };
        Check(_vk.QueueSubmit(_queue, 1, &submit, default), "submit cast");
        Check(_vk.QueueWaitIdle(_queue), "complete cast");
        new ReadOnlySpan<byte>(_output.Pointer, outputBytes).CopyTo(output.AsSpan(outputOffset, outputBytes));
    }

    private HostBuffer EnsureBuffer(HostBuffer? current, int size, bool readback = false)
    {
        if (current?.Size >= size) return current;
        var replacement = new HostBuffer(_vk, _device, _physical, Math.Max(size, 256 * 1024), readback);
        current?.Dispose();
        return replacement;
    }

    private static void Check(Result result, string operation)
    {
        if (result != Result.Success) throw new ConversionException($"Vulkan could not {operation} ({result}).");
    }

    public void Dispose()
    {
        if (_device.Handle != 0)
        {
            _vk.DeviceWaitIdle(_device);
            _input?.Dispose();
            _output?.Dispose();
            if (_commands.Handle != 0) _vk.DestroyCommandPool(_device, _commands, null);
            if (_pipeline.Handle != 0) _vk.DestroyPipeline(_device, _pipeline, null);
            if (_descriptors.Handle != 0) _vk.DestroyDescriptorPool(_device, _descriptors, null);
            if (_layout.Handle != 0) _vk.DestroyPipelineLayout(_device, _layout, null);
            if (_bindings.Handle != 0) _vk.DestroyDescriptorSetLayout(_device, _bindings, null);
            _vk.DestroyDevice(_device, null);
        }
        if (_instance.Handle != 0) _vk.DestroyInstance(_instance, null);
        _vk.Dispose();
    }

    private sealed class HostBuffer : IDisposable
    {
        private readonly Vk _vk;
        private readonly Device _device;
        private DeviceMemory _memory;
        internal VkBuffer Buffer { get; }
        internal void* Pointer { get; }
        internal int Size { get; }

        internal HostBuffer(Vk vk, Device device, PhysicalDevice physical, int bytes, bool readback)
        {
            _vk = vk;
            _device = device;
            Size = bytes;
            var buffer = new BufferCreateInfo
            { SType = StructureType.BufferCreateInfo, Size = (ulong)bytes, Usage = BufferUsageFlags.StorageBufferBit, SharingMode = SharingMode.Exclusive };
            Check(vk.CreateBuffer(device, &buffer, null, out var handle), "create mapped storage buffer");
            Buffer = handle;
            try
            {
                vk.GetBufferMemoryRequirements(device, Buffer, out var requirements);
                vk.GetPhysicalDeviceMemoryProperties(physical, out var memory);
                int bestScore = -1;
                uint bestType = 0;
                for (int i = 0; i < memory.MemoryTypeCount; i++)
                {
                    if ((requirements.MemoryTypeBits & (1u << i)) == 0) continue;
                    var flags = memory.MemoryTypes[i].PropertyFlags;
                    if ((flags & HostMemory) != HostMemory) continue;
                    int score = (flags & MemoryPropertyFlags.DeviceLocalBit) != 0 ? 2 : 0;
                    // Cache host readback so the CPU can copy shader results efficiently.
                    if ((flags & MemoryPropertyFlags.HostCachedBit) != 0) score += readback ? 4 : 1;
                    if (score <= bestScore) continue;
                    bestScore = score;
                    bestType = (uint)i;
                }
                if (bestScore < 0) throw new ConversionException("The Vulkan driver has no coherent host-visible memory for this buffer.");
                var allocation = new MemoryAllocateInfo
                { SType = StructureType.MemoryAllocateInfo, AllocationSize = requirements.Size, MemoryTypeIndex = bestType };
                Check(vk.AllocateMemory(device, &allocation, null, out _memory), "allocate mapped buffer memory");
                Check(vk.BindBufferMemory(device, Buffer, _memory, 0), "bind mapped buffer memory");
                void* pointer = null;
                Check(vk.MapMemory(device, _memory, 0, (ulong)bytes, 0, &pointer), "map buffer memory");
                Pointer = pointer;
            }
            catch { Dispose(); throw; }
        }

        public void Dispose()
        {
            if (Pointer != null) _vk.UnmapMemory(_device, _memory);
            _vk.DestroyBuffer(_device, Buffer, null);
            if (_memory.Handle != 0) _vk.FreeMemory(_device, _memory, null);
        }
    }
}
