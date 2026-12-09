using Microsoft.Win32;
using ModelFormatConverter.Desktop;

if (args.Length != 2 || !File.Exists(args[0])) throw new ArgumentException("Supply a packaged converter EXE and a fixture directory.");
string exe = Path.GetFullPath(args[0]);
string profile = Path.GetFullPath(args[1]);
Directory.CreateDirectory(profile);
string path = Path.Combine(profile, "activation fixture.safetensors");
using (File.Create(path)) { }

using (var primary = new WindowsActivation(profile))
using (var secondary = new WindowsActivation(profile))
{
    Require(primary.IsPrimary && !secondary.IsPrimary, "Single-instance ownership did not hold.");
    using var separate = new WindowsActivation(Path.Combine(profile, "different-profile"));
    Require(separate.IsPrimary, "Independent profiles collided.");
    var selection = new TaskCompletionSource<string?>(TaskCreationOptions.RunContinuationsAsynchronously);
    primary.Listen(received =>
    {
        selection.SetResult(received);
        return Task.FromResult(true);
    });
    Require(WindowsActivation.SupportedPath(path) == path && WindowsActivation.SupportedPath(path + ".exe") is null,
        "Windows accepted an unsupported selection.");
    Require(secondary.Forward(path), "Same-user activation failed.");
    Require(selection.Task.Wait(TimeSpan.FromSeconds(4)) && selection.Task.Result == path,
        "The original model selection did not reach the existing workspace.");
    Console.WriteLine("PASS same-user Windows activation, model path preservation, and independent profiles");
}

string testKey = @"Software\ModelFormatConverterTest\" + Guid.NewGuid().ToString("N");
try
{
    using var root = Registry.CurrentUser.CreateSubKey(testKey);
    using (var existing = root.CreateSubKey(@".safetensors"))
        existing.SetValue("", "Existing association");
    WindowsShellRegistration.Apply(root, exe, true);
    using (var entry = root.OpenSubKey(@"SystemFileAssociations\.safetensors\shell\ModelFormatConverter.OpenModel\command")!)
        Require(entry.GetValue("") as string == $"\"{exe}\" \"%1\"", "Explorer command missing or incorrectly quoted.");
    using (var directory = root.OpenSubKey(@"Directory\shell\ModelFormatConverter.OpenModel\command")!)
        Require(directory.GetValue("") as string == $"\"{exe}\" \"%1\"", "Folder activation command is missing.");
    WindowsShellRegistration.Apply(root, exe, false);
    using (var entry = root.OpenSubKey(@"Applications\ModelFormatConverter.exe"))
        Require(entry is null, "Owned application registration remained.");
    using (var existing = root.OpenSubKey(".safetensors")!)
        Require(existing.GetValue("") as string == "Existing association", "An unrelated association changed.");
    Console.WriteLine("PASS reversible Explorer commands and unrelated association preservation in an isolated registry branch");
}
finally { Registry.CurrentUser.DeleteSubKeyTree(testKey, throwOnMissingSubKey: false); }

static void Require(bool result, string reason) { if (!result) throw new InvalidOperationException(reason); }
