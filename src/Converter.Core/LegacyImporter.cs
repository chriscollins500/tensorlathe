using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace ModelFormatConverter;

public sealed record LegacyImportReport(
    string Schema, string Source, string Sha256, string ModelFile, string ModelSha256, int Tensors, string Boundary);

public static class LegacyImporter
{
    private const string Worker = "legacy_import.py";
    public static bool Available => ModelWorkers.HasScript(Worker);

    public static bool LooksLikeLegacy(string path) => Path.GetExtension(path).ToLowerInvariant() is ".pt" or ".pth" or ".bin" or ".ckpt";

    public static async Task<LegacyImportReport> Import(string input, string outputFolder, CancellationToken token = default)
    {
        if (!Available) throw new ConversionException("This build is missing the isolated PyTorch import worker.");
        string source = Path.GetFullPath(input);
        string destination = Path.TrimEndingDirectorySeparator(Path.GetFullPath(outputFolder));
        string parent = Path.GetDirectoryName(destination) ?? throw new ConversionException("Invalid import destination.");
        if (!Directory.Exists(parent) || Directory.Exists(destination) || File.Exists(destination))
            throw new ConversionException("Choose a new import folder inside an existing directory.");
        if (!File.Exists(source) || !LooksLikeLegacy(source))
            throw new ConversionException("Choose a local PyTorch checkpoint.");
        if (new DriveInfo(Path.GetPathRoot(parent)!).AvailableFreeSpace < new FileInfo(source).Length)
            throw new ConversionException("The import destination has insufficient free space.");

        var staging = Path.Combine(parent, "." + Path.GetFileName(destination) + "." + Guid.NewGuid().ToString("N") + ".import-partial");
        if (Path.GetDirectoryName(Path.GetFullPath(staging)) != parent)
            throw new ConversionException("The import staging folder crossed the destination boundary.");
        Directory.CreateDirectory(staging);
        string model = Path.Combine(staging, "model.safetensors");
        string report = Path.Combine(staging, "import.json");
        try
        {
            using var held = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.Read);
            var inputHash = Convert.ToHexStringLower(await SHA256.HashDataAsync(held, token));
            using var job = new WorkerJob(8L * 1024 * 1024 * 1024);
            using var process = new Process
            {
                StartInfo = new ProcessStartInfo(ModelWorkers.Python)
                {
                    ArgumentList = { "-I", "-B", Path.Combine(ModelWorkers.Root, Worker), source, model },
                    UseShellExecute = false, RedirectStandardInput = true,
                    RedirectStandardOutput = true, RedirectStandardError = true,
                    CreateNoWindow = true, WorkingDirectory = staging
                }
            };
            process.StartInfo.Environment["CUDA_VISIBLE_DEVICES"] = "";
            process.StartInfo.Environment["HF_HUB_OFFLINE"] = "1";
            process.StartInfo.Environment["TRANSFORMERS_OFFLINE"] = "1";
            process.StartInfo.Environment.Remove("SSLKEYLOGFILE");
            if (!process.Start()) throw new ConversionException("Could not start the isolated import worker.");
            using var limit = CancellationTokenSource.CreateLinkedTokenSource(token);
            limit.CancelAfter(TimeSpan.FromMinutes(30));
            try
            {
                job.Assign(process);
                await process.StandardInput.WriteLineAsync("import".AsMemory(), limit.Token);
                process.StandardInput.Close();
                var error = process.StandardError.ReadToEndAsync(limit.Token);
                var result = process.StandardOutput.ReadToEndAsync(limit.Token);
                await process.WaitForExitAsync(limit.Token);
                string errorText = await error;
                _ = await result;
                if (process.ExitCode != 0)
                {
                    string detail = errorText.Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
                        .FirstOrDefault() ?? "The tensor-only worker rejected the file or exceeded its resource limit.";
                    throw new ConversionException("Legacy import failed. " + detail[..Math.Min(detail.Length, 400)]);
                }
            }
            catch (OperationCanceledException) when (!token.IsCancellationRequested)
            {
                throw new ConversionException("The legacy import exceeded its time limit.");
            }
            finally
            {
                if (!process.HasExited) process.Kill(entireProcessTree: true);
            }
            int tensors = ConversionEngine.Inspect(model).TensorCount;
            string modelHash;
            using (var imported = File.OpenRead(model))
                modelHash = Convert.ToHexStringLower(await SHA256.HashDataAsync(imported, token));
            var manifest = new LegacyImportReport("model-format-converter/legacy-import/v1", source, inputHash,
                Path.Combine(destination, "model.safetensors"), modelHash, tensors, "Tensor-only ZIP, isolated CPU worker");
            ConversionEngine.WriteJson(report, manifest, token);
            token.ThrowIfCancellationRequested();
            Directory.Move(staging, destination);
            return manifest;
        }
        finally
        {
            if (Directory.Exists(staging) &&
                !File.GetAttributes(staging).HasFlag(FileAttributes.ReparsePoint))
            {
                foreach (string file in new[] { model, report, report + ".new" })
                    if (File.Exists(file) && !File.GetAttributes(file).HasFlag(FileAttributes.ReparsePoint))
                        File.Delete(file);
                if (!Directory.EnumerateFileSystemEntries(staging).Any()) Directory.Delete(staging);
            }
        }
    }
}

internal sealed class WorkerJob : IDisposable
{
    private nint _handle;

    internal WorkerJob(long bytes, uint processLimit = 1)
    {
        _handle = CreateJobObject(0, null);
        if (_handle == 0) throw new ConversionException("Could not create a Windows resource boundary.");
        var limit = new ExtendedLimits();
        limit.Basic.Flags = 0x100 | 0x2000 | 0x8; // process memory, kill on close, process count
        limit.Basic.Processes = processLimit;
        limit.ProcessMemory = (nuint)bytes;
        if (processLimit > 1)
        {
            limit.Basic.Flags |= 0x200; // bound the combined commit of the launcher and its native worker
            limit.JobMemory = (nuint)bytes;
        }
        if (!SetInformationJobObject(_handle, 9, ref limit, (uint)Marshal.SizeOf<ExtendedLimits>()))
        {
            Dispose();
            throw new ConversionException("Could not apply the import worker's resource limits.");
        }
    }

    internal void Assign(Process process)
    {
        if (!AssignProcessToJobObject(_handle, process.Handle))
            throw new ConversionException("The model worker could not be isolated. The input was not opened.");
    }

    public void Dispose()
    {
        if (_handle == 0) return;
        CloseHandle(_handle);
        _handle = 0;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BasicLimits
    {
        public long ProcessTime, JobTime;
        public uint Flags;
        public nuint MinWorkingSet, MaxWorkingSet;
        public uint Processes;
        public nuint Affinity;
        public uint Priority, Scheduling;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Counters
    {
        public ulong ReadOperations, WriteOperations, OtherOperations, ReadBytes, WriteBytes, OtherBytes;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedLimits
    {
        public BasicLimits Basic;
        public Counters Io;
        public nuint ProcessMemory, JobMemory, PeakProcessMemory, PeakJobMemory;
    }

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern nint CreateJobObject(nint attributes, string? name);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetInformationJobObject(nint job, int informationClass, ref ExtendedLimits info, uint bytes);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool AssignProcessToJobObject(nint job, nint process);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CloseHandle(nint handle);
}
