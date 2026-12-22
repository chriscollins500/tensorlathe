using System.IO;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using Microsoft.Win32;

namespace ModelFormatConverter.Desktop;

internal sealed class WindowsActivation : IDisposable
{
    private readonly Mutex _instance;
    private readonly CancellationTokenSource _shutdown = new();
    private readonly string _pipeName;
    private Task? _listener;
    private const int MaximumRequestBytes = 16 * 1024;
    private static readonly UTF8Encoding Utf8 = new(false, true);
    internal bool IsPrimary { get; }

    internal WindowsActivation(string profile)
    {
        using var user = WindowsIdentity.GetCurrent();
        string identity = (user.User?.Value ?? Environment.UserName) + "\n" + profile.ToUpperInvariant();
        string fingerprint = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(identity)));
        _pipeName = "ModelFormatConverter-" + fingerprint[..24];
        _instance = new Mutex(initiallyOwned: true, "Local\\" + _pipeName, out bool primary);
        IsPrimary = primary;
    }

    internal bool Forward(string? path)
    {
        try
        {
            var bytes = Utf8.GetBytes(path ?? "");
            if (bytes.Length > MaximumRequestBytes) return false;
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(4));
            using var stream = new NamedPipeClientStream(".", _pipeName, PipeDirection.InOut,
                PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous);
            return Send().GetAwaiter().GetResult();

            async Task<bool> Send()
            {
                await stream.ConnectAsync(timeout.Token);
                await stream.WriteAsync(BitConverter.GetBytes(bytes.Length), timeout.Token);
                await stream.WriteAsync(bytes, timeout.Token);
                var reply = new byte[1];
                await stream.ReadExactlyAsync(reply, timeout.Token);
                return reply[0] == 1;
            }
        }
        catch (Exception ex) when (ex is IOException or OperationCanceledException or UnauthorizedAccessException or EncoderFallbackException)
        {
            return false;
        }
    }

    internal void Listen(Func<string?, Task<bool>> receive) => _listener = Task.Run(async () =>
    {
        while (!_shutdown.IsCancellationRequested)
        {
            using var server = new NamedPipeServerStream(_pipeName, PipeDirection.InOut, 1, PipeTransmissionMode.Byte,
                PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
            try
            {
                await server.WaitForConnectionAsync(_shutdown.Token);
                using var request = CancellationTokenSource.CreateLinkedTokenSource(_shutdown.Token);
                request.CancelAfter(TimeSpan.FromSeconds(3));
                var size = new byte[4];
                await server.ReadExactlyAsync(size, request.Token);
                int count = BitConverter.ToInt32(size);
                if (count is < 0 or > MaximumRequestBytes) continue;
                var content = new byte[count];
                await server.ReadExactlyAsync(content, request.Token);
                bool accepted = await receive(count == 0 ? null : Utf8.GetString(content));
                await server.WriteAsync(new[] { accepted ? (byte)1 : (byte)0 }, request.Token);
            }
            catch (Exception e) when (e is IOException or OperationCanceledException or UnauthorizedAccessException or DecoderFallbackException) { }
        }
    });

    internal static string? SupportedPath(string? path)
    {
        if (string.IsNullOrWhiteSpace(path) || path.Length > 4096) return null;
        try
        {
            string full = Path.GetFullPath(path);
            if (full.StartsWith(@"\\.\", StringComparison.Ordinal) || full.StartsWith(@"\\?\", StringComparison.Ordinal)) return null;
            return Directory.Exists(full) || File.Exists(full) &&
                (WindowsShellRegistration.Extensions.Contains(Path.GetExtension(full), StringComparer.OrdinalIgnoreCase) ||
                 full.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase)) ? full : null;
        }
        catch (Exception ex) when (ex is ArgumentException or IOException or UnauthorizedAccessException) { return null; }
    }

    public void Dispose()
    {
        _shutdown.Cancel();
        if (IsPrimary) _instance.ReleaseMutex();
        _instance.Dispose();
        if (_listener is null || _listener.IsCompleted) _shutdown.Dispose();
        else _ = _listener.ContinueWith(_ => _shutdown.Dispose(), CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
    }
}

internal static class WindowsShellRegistration
{
    internal static readonly string[] Extensions = [".safetensors", ".gguf", ".ckpt", ".pt", ".pth"];
    private const string Owner = "Model Format Converter";
    private const string Application = @"Applications\ModelFormatConverter.exe";
    private const string DirectoryVerb = @"Directory\shell\ModelFormatConverter.OpenModel";
    private static string Exe => Path.Combine(AppContext.BaseDirectory, "ModelFormatConverter.exe");

    internal static bool Installed()
    {
        using var key = Registry.CurrentUser.OpenSubKey(@"Software\Classes\" + Application);
        return key?.GetValue("ConverterInstall") is string path && path.Equals(Exe, StringComparison.OrdinalIgnoreCase);
    }

    internal static bool Set(bool enabled)
    {
        using var root = Registry.CurrentUser.CreateSubKey(@"Software\Classes");
        Apply(root, Exe, enabled);
        SHChangeNotify(0x08000000, 0, 0, 0);
        return Installed();
    }

    internal static void Apply(RegistryKey root, string exe, bool enabled)
    {
        if (!File.Exists(exe) || exe.Contains('"')) throw new ConversionException("The converter executable is missing.");
        var verbs = Extensions.Select(ext => ($@"SystemFileAssociations\{ext}\shell\ModelFormatConverter.OpenModel", "Open in TensorLathe"))
            .Append((DirectoryVerb, "Open model folder in TensorLathe")).ToArray();
        string[] paths = [Application, .. verbs.Select(v => v.Item1)];
        foreach (string path in paths)
        {
            using var key = root.OpenSubKey(path);
            if (enabled && key is not null && key.GetValue("ConverterOwner") as string != Owner)
                throw new ConversionException("An existing Explorer registration uses the converter's name.");
        }
        if (!enabled)
        {
            foreach (string path in paths)
            {
                bool owned;
                using (var key = root.OpenSubKey(path))
                    owned = key?.GetValue("ConverterOwner") as string == Owner &&
                        string.Equals(key.GetValue("ConverterInstall") as string, exe, StringComparison.OrdinalIgnoreCase);
                if (owned) root.DeleteSubKeyTree(path, throwOnMissingSubKey: false);
            }
            return;
        }

        string command = $"\"{exe}\" \"%1\"";
        using (var entry = Own(root, Application, exe))
        {
            entry.SetValue("FriendlyAppName", Owner);
            using var types = entry.CreateSubKey("SupportedTypes");
            foreach (string ext in Extensions) types.SetValue(ext, "");
            using var open = entry.CreateSubKey(@"shell\open\command");
            open.SetValue("", command);
        }
        foreach (var (path, label) in verbs)
        {
            using var entry = Own(root, path, exe);
            entry.SetValue("MUIVerb", label);
            entry.SetValue("Icon", exe);
            entry.SetValue("MultiSelectModel", "Single");
            using var action = entry.CreateSubKey("command");
            action.SetValue("", command);
        }
    }

    private static RegistryKey Own(RegistryKey root, string path, string exe)
    {
        var entry = root.CreateSubKey(path);
        entry.SetValue("ConverterOwner", Owner);
        entry.SetValue("ConverterInstall", exe);
        return entry;
    }

    internal static void Reveal(string file)
    {
        if (!File.Exists(file)) throw new ConversionException("The exported weights have moved.");
        Marshal.ThrowExceptionForHR(SHParseDisplayName(file, 0, out nint item, 0, out _));
        try { Marshal.ThrowExceptionForHR(SHOpenFolderAndSelectItems(item, 0, 0, 0)); }
        finally { Marshal.FreeCoTaskMem(item); }
    }

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("shell32.dll", ExactSpelling = true)]
    private static extern void SHChangeNotify(int eventId, uint flags, nint first, nint second);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("shell32.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int SHParseDisplayName(string name, nint binding, out nint item, uint query, out uint flags);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("shell32.dll", ExactSpelling = true)]
    private static extern int SHOpenFolderAndSelectItems(nint folder, uint count, nint children, uint flags);
}
