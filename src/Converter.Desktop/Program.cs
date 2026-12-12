using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Media;
using System.Windows.Shell;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.Wpf;
using Microsoft.Win32;

namespace ModelFormatConverter.Desktop;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        string profile = Path.GetFullPath(Environment.GetEnvironmentVariable("MFC_PROFILE_DIRECTORY") ??
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Model Format Converter"));
        string? source = WindowsActivation.SupportedPath(args.FirstOrDefault());
        using var activation = new WindowsActivation(profile);
        if (!activation.IsPrimary)
        {
            if (!activation.Forward(source)) MessageBox.Show("This workspace is already open. Switch to its window.", "TensorLathe");
            return;
        }
        var app = new Application { ShutdownMode = ShutdownMode.OnMainWindowClose };
        var window = new ConverterWindow(profile, source);
        activation.Listen(path => window.Dispatcher.InvokeAsync(() => window.ActivateFromShell(path)).Task);
        app.Run(window);
    }
}

internal sealed class ConverterWindow : Window
{
    private const string Address = "https://converter.local/index.html";
    private readonly string _profile;
    private readonly WebView2 _view = new();
    private readonly string? _initialSource;
    private SourceInspection? _source;
    private string? _parent;
    private CancellationTokenSource? _active;
    private bool _closeAfterJob;
    private LocalWorkspace _workspace = new();
    private ConversionRequest? _branch;
    private bool _pageReady;
    private string? _queuedShellPath;
    private FileSystemWatcher? _sourceWatcher;
    private DateTime _sourceChanged;
    private System.Windows.Forms.NotifyIcon? _windowsNotice;
    private bool _importing;

    public ConverterWindow(string profile, string? initialSource)
    {
        _profile = profile;
        _initialSource = initialSource;
        Title = "TensorLathe";
        Width = 1400;
        Height = 900;
        MinWidth = 850;
        MinHeight = 640;
        WindowStartupLocation = WindowStartupLocation.CenterScreen;
        TaskbarItemInfo = new TaskbarItemInfo();
        Background = new SolidColorBrush(Color.FromRgb(15, 18, 20));
        Content = _view;
        AllowDrop = true;
        PreviewDragOver += (_, e) =>
        {
            e.Effects = _active is null && e.Data.GetDataPresent(DataFormats.FileDrop)
                ? DragDropEffects.Copy : DragDropEffects.None;
            e.Handled = true;
        };
        PreviewDrop += async (_, e) =>
        {
            if (_active is null && e.Data.GetData(DataFormats.FileDrop) is string[] { Length: 1 } dropped)
                await OpenSourceFromShell(dropped[0]);
            e.Handled = true;
        };
        Loaded += Initialize;
        Closing += (_, e) =>
        {
            if (_active is null) return;
            e.Cancel = true;
            _closeAfterJob = true;
            _active.Cancel();
        };
        Closed += (_, _) =>
        {
            _sourceWatcher?.Dispose();
            _windowsNotice?.Dispose();
            _view.Dispose();
        };
    }

    internal bool ActivateFromShell(string? source)
    {
        if (source is not null && WindowsActivation.SupportedPath(source) is null) return false;
        if (WindowState == WindowState.Minimized) WindowState = WindowState.Normal;
        Activate();
        if (source is null) return true;
        _queuedShellPath = source;
        DeliverShellSelection();
        return true;
    }

    private void DeliverShellSelection()
    {
        if (!_pageReady || _queuedShellPath is null || _closeAfterJob) return;
        if (_active is not null || _importing)
        {
            Send(new { eventName = "notice", data = "A model from Explorer will open after the active job stops." });
            return;
        }
        string source = _queuedShellPath;
        _queuedShellPath = null;
        Dispatcher.BeginInvoke(new Action(() => _ = OpenSourceFromShell(source)), System.Windows.Threading.DispatcherPriority.Background);
    }

    private async void Initialize(object sender, RoutedEventArgs args)
    {
        try
        {
            Directory.CreateDirectory(_profile);
            _workspace = LocalWorkspace.Load(WorkspacePath);
            if (Environment.GetEnvironmentVariable("MFC_EVALUATION_PROFILE") is null && File.Exists(_workspace.ComfyProfile))
                Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", _workspace.ComfyProfile);
            var environment = await CoreWebView2Environment.CreateAsync(userDataFolder: Path.Combine(_profile, "WebView2"));
            await _view.EnsureCoreWebView2Async(environment);
            var browser = _view.CoreWebView2;
            browser.Settings.AreDevToolsEnabled = false;
            browser.Settings.AreDefaultContextMenusEnabled = false;
            browser.Settings.IsStatusBarEnabled = false;
            browser.Settings.IsZoomControlEnabled = false;
            browser.Settings.IsWebMessageEnabled = true;
            _view.AllowExternalDrop = false;
            browser.NavigationStarting += (_, e) => e.Cancel = e.Uri != Address;
            browser.NewWindowRequested += (_, e) => e.Handled = true;
            browser.PermissionRequested += (_, e) => e.State = CoreWebView2PermissionState.Deny;
            browser.DownloadStarting += (_, e) => e.Cancel = true;
            browser.SetVirtualHostNameToFolderMapping("converter.local", Path.Combine(AppContext.BaseDirectory, "ui"),
                CoreWebView2HostResourceAccessKind.DenyCors);
            browser.WebMessageReceived += OnMessage;
            browser.Navigate(Address);
        }
        catch (Exception ex)
        {
            Content = new System.Windows.Controls.TextBlock
            {
                Margin = new Thickness(32),
                TextWrapping = TextWrapping.Wrap,
                Foreground = Brushes.White,
                Text = "The desktop workspace could not open. Check the Microsoft Edge WebView2 Runtime. " + ex.Message
            };
        }
    }

    private string WorkspacePath => Path.Combine(_profile, "workspace.json");

    private async void OnMessage(object? sender, CoreWebView2WebMessageReceivedEventArgs e)
    {
        if (!string.Equals(e.Source, Address, StringComparison.Ordinal) || e.WebMessageAsJson.Length > 128 * 1024) return;
        long id = 0;
        try
        {
            using var json = JsonDocument.Parse(e.WebMessageAsJson, new JsonDocumentOptions { MaxDepth = 12 });
            var root = json.RootElement;
            id = root.GetProperty("id").GetInt64();
            if (id <= 0) return;
            string command = root.GetProperty("command").GetString() ?? "";
            JsonElement input = root.GetProperty("data");
            object? answer = command switch
            {
                "ready" => await Ready(),
                "openModel" => await PickFile(),
                "openModelFolder" => await PickModelFolder(),
                "inspectOnline" => await OnlineModelCatalog.Inspect(input.GetProperty("url").GetString() ?? ""),
                "downloadModel" => await DownloadModel(input),
                "matchOnlineModel" => await MatchOnlineModel(input),
                "resumeDownload" => await ResumeDownload(),
                "mergeShards" => await MergeShards(),
                "comfyCoverage" => await ComfyCoverage.Query(_source?.Path),
                "checkComfyLoad" => await CheckComfyLoad(input.TryGetProperty("id", out var loadId) ? loadId.GetGuid() : null),
                "chooseComfyProfile" => ChooseComfyProfile(),
                "chooseDestination" => PickDestination(),
                "importSampling" => PickSampling(),
                "chooseLanguageCalibration" => PickLanguageCalibration(),
                "plan" => await Task.Run(() => ConversionEngine.Plan(Request(input))),
                "run" => await StartConversion(Request(input), false),
                "resume" => await StartConversion(Request(input), true),
                "cancel" => Cancel(),
                "saveRecipe" => SaveRecipe(input),
                "removeRecipe" => RemoveRecipe(input.GetProperty("id").GetGuid()),
                "branch" => await Branch(input.GetProperty("id").GetGuid()),
                "verify" => await Verify(input.GetProperty("id").GetGuid()),
                "verifyRuntime" => await VerifyRuntime(input.GetProperty("id").GetGuid()),
                "showExport" => ShowExport(input.GetProperty("id").GetGuid()),
                "windowsInfo" => await WindowsInfo(),
                "setWindowsShell" => SetWindowsShell(input.GetProperty("enabled").GetBoolean()),
                "setWindowsNotifications" => SetWindowsNotifications(input.GetProperty("enabled").GetBoolean()),
                "copyServerPath" => CopyServerPath(),
                "reloadSource" => await ReloadSource(),
                _ => throw new ConversionException("Unknown workspace action.")
            };
            Send(new { id, result = answer });
        }
        catch (OperationCanceledException)
        {
            Send(new { id, error = "Job paused. Its staged data is available to resume." });
        }
        catch (Exception ex) when (ex is ConversionException or IOException or UnauthorizedAccessException or ArgumentException or
            JsonException or InvalidOperationException or KeyNotFoundException or OverflowException or System.Net.Http.HttpRequestException or
            System.ComponentModel.Win32Exception)
        {
            Send(new { id, error = ex.Message });
        }
    }

    private async Task<object> Ready()
    {
        string? initial = _initialSource ?? _workspace.LastSource;
        if (_source is null && !string.IsNullOrWhiteSpace(initial) && (File.Exists(initial) || Directory.Exists(initial)))
        {
            try { await Open(initial); }
            catch (Exception ex) when (ex is ConversionException or IOException or JsonException or OverflowException)
            {
                Send(new { eventName = "notice", data = ex.Message });
            }
        }
        if (Directory.Exists(_workspace.LastDestination)) _parent = _workspace.LastDestination;
        _pageReady = true;
        DeliverShellSelection();
        return Snapshot();
    }

    private object Snapshot() => new
    {
        source = _source is null ? null : ViewSource(_source),
        destination = _parent,
        history = _workspace.History,
        recipes = _workspace.Recipes,
        branch = _branch,
        pending = _workspace.Pending,
        pendingDownload = _workspace.PendingDownload,
        onlineMatch = _source is { } source && SameFile(_workspace.OnlineMatch?.File, source.Path)
            ? _workspace.OnlineMatch : null,
        runtimeEvaluationAvailable = RuntimeEvaluator.Available,
        comfyCoverageAvailable = ComfyCoverage.Available,
        suggestion = _source is null ? null : _workspace.Suggest(_source)
    };

    private static object ViewSource(SourceInspection input) => new
    {
        input.Path, input.Container, input.Kind, input.Architecture, input.AlreadyQuantized,
        input.SourceBytes, input.Shards, input.TensorCount, input.Targets, input.Warnings,
        appCompatibility = input.Kind == ArtifactKind.LanguageModel ? null : ImageAppCompatibility.Describe(input),
        tensors = input.Tensors.Take(20_000)
    };

    private async Task<object> PickFile()
    {
        EnsureIdle();
        var dialog = new OpenFileDialog
        {
            Filter = "Model weights|*.safetensors;*.gguf;*.safetensors.index.json;*.ckpt;*.pt;*.pth|All files|*.*",
            Multiselect = false,
            Title = "Open source model"
        };
        if (dialog.ShowDialog(this) == true)
            await Open(dialog.FileName);
        return Snapshot();
    }

    private object? PickSampling()
    {
        EnsureIdle();
        var dialog = new OpenFileDialog
        {
            Title = "Open ComfyUI workflow exported in API format",
            Filter = "Workflow JSON|*.json",
            Multiselect = false
        };
        if (dialog.ShowDialog(this) != true) return null;
        return new { Name = Path.GetFileName(dialog.FileName), Workload = ComfyImageWorkflow.Read(dialog.FileName) };
    }

    private async Task<object> PickModelFolder()
    {
        EnsureIdle();
        var dialog = new OpenFolderDialog { Title = "Open model or shard folder" };
        if (dialog.ShowDialog(this) == true)
            await Open(dialog.FolderName);
        return Snapshot();
    }

    private string? PickLanguageCalibration()
    {
        EnsureIdle();
        var dialog = new OpenFileDialog { Title = "Choose language calibration text", Filter = "Text files|*.txt;*.md" };
        return dialog.ShowDialog(this) == true ? dialog.FileName : null;
    }

    private object ChooseComfyProfile()
    {
        EnsureIdle();
        var dialog = new OpenFileDialog { Title = "Choose a trusted local ComfyUI runtime profile", Filter = "ComfyUI runtime profile|*.json" };
        if (dialog.ShowDialog(this) != true) return Snapshot();
        const string setting = "MFC_EVALUATION_PROFILE";
        string? previous = Environment.GetEnvironmentVariable(setting);
        Environment.SetEnvironmentVariable(setting, dialog.FileName);
        if (!ComfyCoverage.Available)
        {
            Environment.SetEnvironmentVariable(setting, previous);
            throw new ConversionException("The profile must point to a local ComfyUI folder and its working Python interpreter.");
        }
        _workspace.ComfyProfile = dialog.FileName;
        _workspace.Save(WorkspacePath);
        return Snapshot();
    }

    private string? PickDestination()
    {
        EnsureIdle();
        var dialog = new OpenFolderDialog { Title = "Choose an export location", InitialDirectory = _parent ?? "" };
        if (dialog.ShowDialog(this) == true)
        {
            _parent = dialog.FolderName;
            _workspace.LastDestination = _parent;
            _workspace.Save(WorkspacePath);
        }
        return _parent;
    }

    private string? PickSourceDestination(string file, string action)
    {
        string name = Path.GetFileNameWithoutExtension(file);
        if (name.Length is 0 or > 120 || name is "." or ".." || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            throw new ConversionException("The model filename cannot be used as a folder name.");
        var dialog = new OpenFolderDialog { Title = $"Choose a parent folder for {action} {name}", InitialDirectory = _parent ?? "" };
        return dialog.ShowDialog(this) == true ? Path.Combine(dialog.FolderName, name) : null;
    }

    private async Task<object> DownloadModel(JsonElement input)
    {
        EnsureIdle();
        string url = OnlineModelCatalog.ValidateUrl(input.GetProperty("url").GetString() ?? "");
        string file = input.GetProperty("name").GetString() ?? "";
        string id = input.GetProperty("fileId").GetString() ?? "";
        string? destination = PickSourceDestination(file, "downloading");
        return destination is null ? Snapshot() : await RunDownload(new(url, destination, id));
    }

    private async Task<object> MatchOnlineModel(JsonElement input)
    {
        EnsureIdle();
        string url = OnlineModelCatalog.ValidateUrl(input.GetProperty("url").GetString() ?? "");
        string id = input.GetProperty("fileId").GetString() ?? "";
        var dialog = new OpenFileDialog { Title = "Choose the existing copy of this model",
            Filter = "Model weights|*.safetensors;*.gguf", Multiselect = false };
        if (dialog.ShowDialog(this) != true) return Snapshot();
        using var cancellation = new CancellationTokenSource();
        _active = cancellation;
        try
        {
            ReportProgress(new ConversionProgress("Checking existing model", null, 0, 0, "Verifying the file against the publisher's SHA-256"));
            var match = await Task.Run(() => OnlineModelDownloader.MatchLocalFile(url, id, dialog.FileName, cancellation.Token));
            await Open(match.File);
            _workspace.OnlineMatch = match;
            _workspace.Save(WorkspacePath);
            return Snapshot();
        }
        finally
        {
            _active = null;
            if (_closeAfterJob) Close();
            else DeliverShellSelection();
        }
    }

    private Task<object> ResumeDownload() => RunDownload(_workspace.PendingDownload ??
        throw new ConversionException("There is no pending model download."));

    private async Task<object> RunDownload(OnlineDownloadRequest request)
    {
        EnsureIdle();
        using var cancellation = new CancellationTokenSource();
        _active = cancellation;
        try
        {
            _workspace.PendingDownload = request;
            _workspace.Save(WorkspacePath);
            ReportProgress(new ConversionProgress("Preparing download", null, 0, 0, "Resolving the model and its file sizes"));
            var progress = new Progress<ConversionProgress>(ReportProgress);
            var result = await Task.Run(() => OnlineModelDownloader.Run(request, progress, cancellation.Token));
            _workspace.PendingDownload = null;
            string downloaded = Path.Combine(request.Destination, result.ModelFile);
            await Open(downloaded);
            _workspace.OnlineMatch = new(downloaded, result.ModelSha256, result.ModelBytes, result.Provider, result.Revision);
            _workspace.Save(WorkspacePath);
            NotifyWindows("Model download complete", result.ModelFile);
            return Snapshot();
        }
        finally
        {
            _active = null;
            DeliverShellSelection();
        }
    }

    private async Task<object> MergeShards()
    {
        EnsureIdle();
        var source = _source ?? throw new ConversionException("Open a model shard index first.");
        string? destination = PickSourceDestination(Path.GetFileName(source.Path).Replace(".index.json", ""), "merging");
        if (destination is null) return Snapshot();
        using var cancellation = new CancellationTokenSource();
        _active = cancellation;
        try
        {
            var progress = new Progress<ConversionProgress>(ReportProgress);
            var result = await Task.Run(() => OnlineModelDownloader.MergeLocal(source.Path, destination, progress, cancellation.Token));
            await Open(Path.Combine(destination, result.ModelFile));
            NotifyWindows("Model shards merged", result.ModelFile);
            return Snapshot();
        }
        finally
        {
            _active = null;
            DeliverShellSelection();
        }
    }

    private async Task Open(string path)
    {
        _importing = true;
        try
        {
            if (LegacyImporter.LooksLikeLegacy(path))
            {
                if (!LegacyImporter.Available)
                    throw new ConversionException("The legacy import worker is missing from this build.");
                string imports = Path.Combine(_profile, "imports");
                Directory.CreateDirectory(imports);
                Send(new { eventName = "progress", data = new ConversionProgress("Importing", null, 0, 0, "Reading the tensor-only checkpoint") });
                var import = await LegacyImporter.Import(path, Path.Combine(imports, "checkpoint-" + Guid.NewGuid().ToString("N")));
                path = import.ModelFile;
                Send(new { eventName = "progress", data = new ConversionProgress("Imported", null, 1, 1, "The imported weights are ready", 1) });
            }
            _source = await Task.Run(() => ConversionEngine.Inspect(path));
            WatchSource(_source.Path);
            _workspace.LastSource = path;
            _workspace.Save(WorkspacePath);
            _branch = null;
        }
        finally
        {
            _importing = false;
            DeliverShellSelection();
        }
    }

    private void WatchSource(string path)
    {
        _sourceWatcher?.Dispose();
        _sourceWatcher = null;
        try
        {
            var watcher = new FileSystemWatcher(Path.GetDirectoryName(path)!, Path.GetFileName(path))
            {
                NotifyFilter = NotifyFilters.LastWrite | NotifyFilters.Size | NotifyFilters.FileName
            };
            watcher.Changed += Changed;
            watcher.Renamed += Changed;
            watcher.Deleted += Changed;
            watcher.EnableRaisingEvents = true;
            _sourceWatcher = watcher;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException) { }

        void Changed(object sender, FileSystemEventArgs args) => Dispatcher.BeginInvoke(new Action(() =>
        {
            if (sender != _sourceWatcher || DateTime.UtcNow - _sourceChanged < TimeSpan.FromSeconds(1)) return;
            _sourceChanged = DateTime.UtcNow;
            Send(new { eventName = "sourceChanged", data = "The source file changed in Windows. Reload it before using a saved forecast." });
        }));
    }

    private async Task OpenSourceFromShell(string path)
    {
        try
        {
            await Open(path);
            Send(new { eventName = "workspace", data = Snapshot() });
        }
        catch (Exception ex) when (ex is ConversionException or JsonException or IOException or ArgumentException or OverflowException)
        {
            Send(new { eventName = "notice", data = ex.Message });
        }
    }

    private ConversionRequest Request(JsonElement input)
    {
        var model = _source ?? throw new ConversionException("Open a source model first.");
        string parent = _parent ?? throw new ConversionException("Choose where exports should be saved.");
        var recipe = input.Deserialize<RecipeDraft>(ConverterJson.Options) ??
            throw new ConversionException("Invalid conversion settings.");
        string name = recipe.ExportName.Trim();
        if (name.Length is 0 or > 120 || name is "." or ".." || name.EndsWith('.') ||
            name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            throw new ConversionException("Use a valid name for the new export folder.");
        return new ConversionRequest(model.Path, Path.Combine(parent, name), recipe.Target, recipe.Depth, recipe.Device,
            recipe.MaximumBytes, recipe.Preserve, recipe.Requantize, Resources: recipe.Resources, GpuFit: recipe.GpuFit,
            FullPrecisionMatmul: recipe.FullPrecisionMatmul, LanguageCalibration: recipe.LanguageCalibration);
    }

    private async Task<object?> StartConversion(ConversionRequest request, bool resume)
    {
        EnsureIdle();
        if (!resume && request.Depth == SearchDepth.Fidelity && _source?.Kind == ArtifactKind.LoRA)
        {
            var dialog = new OpenFileDialog { Title = "Select the LoRA's matching SDXL base", Filter = "SDXL checkpoint|*.safetensors" };
            if (dialog.ShowDialog(this) != true) return null;
            request = request with { EvaluationBase = dialog.FileName };
        }
        using var cancellation = new CancellationTokenSource();
        _active = cancellation;
        try
        {
            _workspace.Pending = request;
            _workspace.Save(WorkspacePath);
            var progress = new Progress<ConversionProgress>(ReportProgress);
            var report = await Task.Run(() => ConversionEngine.Run(request, resume, progress, cancellation.Token));
            var history = new ExportHistory(Guid.NewGuid(), request, report);
            _workspace.History.Insert(0, history);
            _workspace.Pending = null;
            _workspace.Save(WorkspacePath);
            NotifyWindows("Model export complete", Path.GetFileName(request.Destination));
            return history;
        }
        finally
        {
            _active = null;
            if (_closeAfterJob) Close();
            else DeliverShellSelection();
        }
    }

    private bool Cancel()
    {
        _active?.Cancel();
        return _active is not null;
    }

    private IReadOnlyList<SavedRecipe> SaveRecipe(JsonElement data)
    {
        string name = data.GetProperty("name").GetString()?.Trim() ?? "";
        if (name.Length is 0 or > 70) throw new ConversionException("Enter a short name for this recipe.");
        var draft = data.GetProperty("recipe").Deserialize<RecipeDraft>(ConverterJson.Options) ??
            throw new ConversionException("The recipe is missing.");
        int version = _workspace.Recipes.Where(r => r.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            .Select(r => r.Version).DefaultIfEmpty().Max() + 1;
        _workspace.Recipes.Insert(0, new SavedRecipe(Guid.NewGuid(), name, version, draft));
        _workspace.Save(WorkspacePath);
        return _workspace.Recipes;
    }

    private IReadOnlyList<SavedRecipe> RemoveRecipe(Guid id)
    {
        _workspace.Recipes.RemoveAll(r => r.Id == id);
        _workspace.Save(WorkspacePath);
        return _workspace.Recipes;
    }

    private async Task<object> Branch(Guid id)
    {
        EnsureIdle();
        var job = Job(id);
        await Open(job.Request.Source);
        _parent = Path.GetDirectoryName(job.Request.Destination);
        _branch = job.Request;
        return Snapshot();
    }

    private ExportHistory Job(Guid id) => _workspace.History.FirstOrDefault(j => j.Id == id) ??
        throw new ConversionException("The export is not in this workspace.");

    private Task<ConversionReport> Verify(Guid id)
    {
        var job = Job(id);
        return Task.Run(() => ConversionEngine.Verify(job.Request.Destination));
    }

    private async Task<ComfyLoadEvidence> CheckComfyLoad(Guid? id)
    {
        EnsureIdle();
        var source = _source;
        string? export = id is { } exportId ? Job(exportId).Request.Destination : null;
        if (source is null && export is null) throw new ConversionException("Open a model or select an export first.");
        string? digest = source is not null && SameFile(_workspace.OnlineMatch?.File, source.Path) ?
            _workspace.OnlineMatch?.Sha256 : null;
        using var cancellation = new CancellationTokenSource();
        _active = cancellation;
        try
        {
            ReportProgress(new ConversionProgress("Checking ComfyUI load", null, 0, 0, "Opening the weights with the local loader"));
            var proof = await Task.Run(() => export is null
                ? ComfyCoverage.VerifyModelLoad(source!.Path, digest, cancellation.Token)
                : ComfyCoverage.VerifyExportLoad(export, cancellation.Token));
            if (id is { } checkedId)
            {
                var item = Job(checkedId);
                _workspace.History[_workspace.History.IndexOf(item)] = item with { ComfyLoad = proof };
                _workspace.Save(WorkspacePath);
            }
            return proof;
        }
        finally
        {
            _active = null;
            if (_closeAfterJob) Close();
            else DeliverShellSelection();
        }
    }

    private static bool SameFile(string? left, string right) =>
        string.Equals(left, right, StringComparison.OrdinalIgnoreCase);

    private async Task<ExportHistory?> VerifyRuntime(Guid id)
    {
        EnsureIdle();
        var item = Job(id);
        if (!RuntimeEvaluator.Supports(item.Report))
            throw new ConversionException("Paired runtime evaluation is unavailable for this export.");
        string? baseModel = null;
        if (item.Report.Kind == ArtifactKind.LoRA)
        {
            var dialog = new OpenFileDialog { Title = "Select the LoRA's matching SDXL base", Filter = "SDXL checkpoint|*.safetensors" };
            if (dialog.ShowDialog(this) != true) return null;
            baseModel = dialog.FileName;
        }
        using var cancellation = new CancellationTokenSource();
        _active = cancellation;
        try
        {
            var progress = new Progress<ConversionProgress>(ReportProgress);
            var report = await Task.Run(() => RuntimeEvaluator.Run(item.Request.Destination, baseModel,
                DevicePreference.Auto, progress, cancellation.Token));
            var completed = item with { Report = report };
            _workspace.History[_workspace.History.IndexOf(item)] = completed;
            _workspace.Save(WorkspacePath);
            NotifyWindows("Runtime comparison complete", report.RuntimeVerified ? "The export passed its comparison." :
                "Open the result to review the measured fidelity.");
            return completed;
        }
        finally
        {
            _active = null;
            if (_closeAfterJob) Close();
            else DeliverShellSelection();
        }
    }

    private bool ShowExport(Guid id)
    {
        var item = Job(id);
        WindowsShellRegistration.Reveal(Path.Combine(item.Request.Destination, item.Report.ArtifactFile));
        return true;
    }

    private async Task<object> WindowsInfo()
    {
        string? source = _source?.Path, output = _parent;
        return new { machine = await Task.Run(() => MachineCapabilities.Read(source, output)),
            explorer = WindowsShellRegistration.Installed(), notifications = _workspace.NotifyWhenBackground,
            server = Path.Combine(AppContext.BaseDirectory, "server", "ModelFormatConverter.Server.exe") };
    }

    private bool SetWindowsShell(bool enabled) => WindowsShellRegistration.Set(enabled);

    private bool SetWindowsNotifications(bool enabled)
    {
        _workspace.NotifyWhenBackground = enabled;
        _workspace.Save(WorkspacePath);
        if (!enabled) { _windowsNotice?.Dispose(); _windowsNotice = null; }
        return enabled;
    }

    private bool CopyServerPath()
    {
        string exe = Path.Combine(AppContext.BaseDirectory, "server", "ModelFormatConverter.Server.exe");
        if (!File.Exists(exe)) throw new ConversionException("The integration server is missing from this build.");
        Clipboard.SetText(exe);
        return true;
    }

    private async Task<object> ReloadSource()
    {
        EnsureIdle();
        await Open(_source?.Path ?? throw new ConversionException("Open a source model first."));
        return Snapshot();
    }

    private void NotifyWindows(string title, string text)
    {
        if (!_workspace.NotifyWhenBackground || IsActive) return;
        if (_windowsNotice is null)
        {
            _windowsNotice = new System.Windows.Forms.NotifyIcon { Icon = System.Drawing.SystemIcons.Application,
                Text = "TensorLathe", Visible = true };
            _windowsNotice.BalloonTipClicked += (_, _) => Dispatcher.BeginInvoke(new Action(() =>
            {
                ActivateFromShell(null);
                Send(new { eventName = "showResults" });
            }));
        }
        _windowsNotice.ShowBalloonTip(4_000, title, text, System.Windows.Forms.ToolTipIcon.Info);
    }

    private void EnsureIdle()
    {
        if (_active is not null || _importing) throw new ConversionException("Wait for the active model operation before changing workspace files.");
    }

    private void Send(object message)
    {
        if (_view.CoreWebView2 is { } browser)
            browser.PostWebMessageAsJson(JsonSerializer.Serialize(message, ConverterJson.Options));
    }

    private void ReportProgress(ConversionProgress progress)
    {
        if (TaskbarItemInfo is { } taskbar)
        {
            taskbar.Description = progress.Phase;
            taskbar.ProgressState = progress.Fraction switch
            {
                1 when progress.Phase is "Complete" or "Runtime comparison complete" => TaskbarItemProgressState.None,
                null => TaskbarItemProgressState.Indeterminate,
                _ => TaskbarItemProgressState.Normal
            };
            taskbar.ProgressValue = Math.Clamp(progress.Fraction ?? 0, 0, 1);
        }
        Send(new { eventName = "progress", data = progress });
    }
}

internal sealed record RecipeDraft(string ExportName, TargetFormat Target, SearchDepth Depth, DevicePreference Device,
    long? MaximumBytes, string[] Preserve, bool Requantize, ResourcePreferences? Resources = null, GpuFitOptions? GpuFit = null,
    IReadOnlyList<string>? FullPrecisionMatmul = null, string? LanguageCalibration = null);
internal sealed record SavedRecipe(Guid Id, string Name, int Version, RecipeDraft Draft);
internal sealed record ExportHistory(Guid Id, ConversionRequest Request, ConversionReport Report)
{
    public bool RuntimeComparable => RuntimeEvaluator.Supports(Report);
    public ComfyLoadEvidence? ComfyLoad { get; init; }
}

internal sealed class LocalWorkspace
{
    public string? LastSource { get; set; }
    public string? LastDestination { get; set; }
    public ConversionRequest? Pending { get; set; }
    public OnlineDownloadRequest? PendingDownload { get; set; }
    public OnlineModelMatch? OnlineMatch { get; set; }
    public string? ComfyProfile { get; set; }
    public bool NotifyWhenBackground { get; set; }
    public List<SavedRecipe> Recipes { get; set; } = [];
    public List<ExportHistory> History { get; set; } = [];

    internal static LocalWorkspace Load(string path)
    {
        if (!File.Exists(path)) return new();
        try
        {
            return JsonSerializer.Deserialize<LocalWorkspace>(File.ReadAllBytes(path), ConverterJson.Options) ?? new();
        }
        catch (JsonException)
        {
            File.Copy(path, path + ".invalid-" + DateTime.UtcNow.Ticks);
            return new();
        }
    }

    internal void Save(string path)
    {
        string tmp = path + ".new";
        using (var stream = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            JsonSerializer.Serialize(stream, this, ConverterJson.Options);
            stream.Flush(flushToDisk: true);
        }
        File.Move(tmp, path, overwrite: true);
    }

    internal object? Suggest(SourceInspection source)
    {
        var matched = History.Where(h => h.Report.Architecture == source.Architecture && h.Report.Kind == source.Kind &&
            source.Targets.Any(t => t.Format == h.Report.Target && t.Available))
            .GroupBy(h => h.Report.Target).OrderByDescending(g => g.Count()).FirstOrDefault();
        return matched is not null && matched.Count() >= 2 ? new { target = matched.Key, count = matched.Count() } : null;
    }
}
