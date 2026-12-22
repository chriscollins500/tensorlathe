using System.IO;
using System.Text.Json;
using System.Windows.Shell;
using Microsoft.Win32;

namespace ModelFormatConverter.Desktop;

internal sealed partial class ConverterWindow
{
    // Picker IDs grant this page access only to the file or directory chosen for that role.
    // A single-use plan binds those choices, the output folder and both reviewed input digests.
    private sealed record PairChoice(Guid Id, string Path);
    private sealed record PairReview(Guid Id, TinyVaePairRequest Request);
    private sealed record PairExport(Guid Id, string Destination, TinyVaePairReport Report);
    private readonly Dictionary<string, PairChoice> _tinyChoices = new(StringComparer.Ordinal);
    private PairReview? _tinyReview;
    private PairExport? _tinyExport;
    private bool _tinyBusy;

    private bool DismissTinyPair()
    {
        if (_tinyBusy) return false;
        _tinyChoices.Clear();
        _tinyReview = null;
        return true;
    }

    private PairChoice? PickTinyPart(string? role)
    {
        EnsureIdle();
        string path;
        if (role == "parent")
        {
            var folder = new OpenFolderDialog { Title = "Choose where to create the pair folder", InitialDirectory = _parent ?? "" };
            if (folder.ShowDialog(this) != true) return null;
            path = folder.FolderName;
        }
        else if (role is "encoder" or "decoder")
        {
            var file = new OpenFileDialog
            {
                Title = $"Choose the FP32 tiny VAE {role}",
                Filter = "Safetensors weights|*.safetensors",
                Multiselect = false
            };
            if (file.ShowDialog(this) != true) return null;
            path = file.FileName;
            if (!Path.GetExtension(path).Equals(".safetensors", StringComparison.OrdinalIgnoreCase))
                throw new ConversionException("Choose an FP32 .safetensors file.");
        }
        else throw new ConversionException("Choose an encoder, decoder or output location.");

        _tinyReview = null;
        return _tinyChoices[role] = new PairChoice(Guid.NewGuid(), path);
    }

    private async Task<object> PlanTinyPair(JsonElement input)
    {
        EnsureIdle();
        _tinyReview = null;
        string Selected(string role) =>
            _tinyChoices.TryGetValue(role, out var choice) && choice.Id == input.GetProperty(role).GetGuid()
                ? choice.Path : throw new ConversionException($"Choose the {role} again before reviewing this pair.");
        string name = (input.GetProperty("name").GetString() ?? "").Trim();
        if (name.Length is 0 or > 120 || name.EndsWith('.') || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            throw new ConversionException("Enter a name for a new folder inside the selected location.");
        string? family = input.GetProperty("family").GetString();
        if (family is not (null or "taesd" or "taesdxl" or "taesd3" or "taef1"))
            throw new ConversionException("Choose one of the listed tiny VAE families.");
        var request = new TinyVaePairRequest(Selected("encoder"), Selected("decoder"),
            Path.Combine(Selected("parent"), name), family);
        var plan = await TinyOperation((_, token) => TinyVaePair.Plan(request, token: token));
        _tinyReview = new PairReview(Guid.NewGuid(), request with
        {
            Family = plan.Family,
            EncoderSha256 = plan.EncoderSha256,
            DecoderSha256 = plan.DecoderSha256
        });
        return new { _tinyReview.Id, plan.Family, plan.KnownPair, plan.SourceBytes, plan.EstimatedBytes,
            plan.Destination, plan.EncoderFile, plan.DecoderFile };
    }

    private async Task<object> RunTinyPair(Guid id)
    {
        EnsureIdle();
        if (_tinyReview is not { } review || review.Id != id)
            throw new ConversionException("Check the pair again before converting.");
        _tinyReview = null;
        var report = await TinyOperation((progress, token) => TinyVaePair.Run(review.Request, progress, token: token));
        _tinyChoices.Clear();
        _tinyExport = new PairExport(Guid.NewGuid(), review.Request.Destination, report);
        return new { _tinyExport.Id, _tinyExport.Destination, report.Family, report.OutputBytes, report.EncoderFile,
            report.DecoderFile, report.Bf16Elements, report.Elements, report.MeasuredPair, report.Evidence };
    }

    private PairExport LastPair(Guid id) => _tinyExport is { } item && item.Id == id ? item :
        throw new ConversionException("This pair is no longer available in the current window.");

    private async Task<bool> VerifyTinyPair(Guid id)
    {
        var item = LastPair(id);
        var report = await TinyOperation((_, token) => TinyVaePair.Verify(item.Destination, token: token));
        if (JsonSerializer.Serialize(report, ConverterJson.Options) != JsonSerializer.Serialize(item.Report, ConverterJson.Options))
            throw new ConversionException("The pair report has changed since conversion.");
        return true;
    }

    private bool RevealTinyPair(Guid id)
    {
        EnsureIdle();
        var item = LastPair(id);
        WindowsShellRegistration.Reveal(Path.Combine(item.Destination, item.Report.EncoderFile));
        return true;
    }

    private async Task<T> TinyOperation<T>(Func<IProgress<ConversionProgress>, CancellationToken, T> operation)
    {
        EnsureIdle();
        using var cancellation = new CancellationTokenSource();
        _active = cancellation;
        _tinyBusy = true;
        try
        {
            var progress = new Progress<ConversionProgress>(update =>
            {
                if (_active != cancellation) return;
                if (TaskbarItemInfo is { } bar)
                {
                    bar.Description = update.Phase;
                    bar.ProgressState = update.Fraction.HasValue ? TaskbarItemProgressState.Normal : TaskbarItemProgressState.Indeterminate;
                    bar.ProgressValue = Math.Clamp(update.Fraction ?? 0, 0, 1);
                }
                Send(new { eventName = "tinyProgress", data = update });
            });
            return await Task.Run(() => operation(progress, cancellation.Token), cancellation.Token);
        }
        catch (OperationCanceledException)
        {
            throw new ConversionException("Canceled.");
        }
        finally
        {
            _active = null;
            _tinyBusy = false;
            if (TaskbarItemInfo is { } bar) bar.ProgressState = TaskbarItemProgressState.None;
            if (_closeAfterJob) Close();
            else DeliverShellSelection();
        }
    }
}
