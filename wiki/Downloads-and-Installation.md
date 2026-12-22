# Downloads and installation

Go to the [TensorLathe download page](https://chriscollins500.github.io/tensorlathe/#downloads) or [GitHub Releases](https://github.com/chriscollins500/tensorlathe/releases). [Preview 4](https://github.com/chriscollins500/tensorlathe/releases/tag/v0.16.0-preview.4) offers **Setup EXE**, **MSI** and **portable ZIP**. Most people should choose the Setup EXE. All three downloads are unsigned. Windows may show an unknown publisher warning.

## What you need

- Windows 11 on a 64-bit Intel or AMD processor. This download targets Windows x64.
- Microsoft .NET Desktop Runtime 10 for x64. [Get the .NET runtime](https://dotnet.microsoft.com/en-us/download/dotnet/10.0)
- Microsoft Edge WebView2 Evergreen Runtime. Windows may already have it. [Get WebView2](https://developer.microsoft.com/microsoft-edge/webview2/)
- Room for the model you are opening, a separate export, and any temporary files. Conversion speed depends on the model and device.

The command-line converter is in `cli`. If you use the optional local server in `server`, install Microsoft ASP.NET Core Runtime 10 for x64. [Get the ASP.NET Core runtime](https://dotnet.microsoft.com/en-us/download/dotnet/10.0)

## Open the portable ZIP

1. Download `TensorLathe-windows-x64.zip` from the release assets. The **Source code** ZIP on GitHub is for people building the app.
2. Right-click the downloaded ZIP, choose **Extract All**, and choose a location you can write to, such as a folder under Documents.
3. Open the extracted folder and run `ModelFormatConverter.exe`. Keep the other files and folders beside it.
4. Follow [your first conversion](Getting-Started).

The ZIP release has GitHub build provenance and a published checksum. It has no Windows Authenticode signature. If Windows shows a security prompt, check the version and file on GitHub and leave your Windows security controls enabled. The [release verification guide](Release-Verification) explains how to check the exact download.

## Install for your Windows account

Choose `TensorLathe-windows-x64-setup.exe` or `TensorLathe-windows-x64.msi` from the official release page. They install the same app for your Windows account. The installer adds a Start menu shortcut, and you can choose whether to create a desktop shortcut or open TensorLathe after setup. You can verify either download using its checksum and GitHub build attestation. See [privacy and code signing](Privacy-and-Code-Signing).

## Update or remove TensorLathe

- **Portable ZIP.** Extract an update to a new folder. Keep the previous copy until you finish any paused conversions. Remove the extracted program folder when you finish using it. Keep your model and export folders.
- **Installed copy.** When an update is available, run its installer. Open **Settings**, then **Apps**, then **Installed apps** to uninstall TensorLathe. Keep model inputs and exports in their own folders.
- **Windows shortcuts.** If you enabled **Explorer model actions** or **Background completion notifications**, turn them off in **Integrations** before removing a portable copy. See [Windows and hardware](Windows-and-Hardware).
