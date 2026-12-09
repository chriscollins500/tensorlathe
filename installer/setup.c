#define WIN32_LEAN_AND_MEAN
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <msi.h>
#include <objbase.h>
#include <shellapi.h>
#include <strsafe.h>

/* This id is also read by release verification without loading executable code. */
#define EMBEDDED_MSI 101

typedef INSTALLUILEVEL (WINAPI *SetInstallerUi)(INSTALLUILEVEL, HWND *);
typedef UINT (WINAPI *EnableInstallerLog)(DWORD, LPCWSTR, DWORD);
typedef UINT (WINAPI *InstallMsi)(LPCWSTR, LPCWSTR);

struct SetupOptions {
    BOOL quiet;
    const wchar_t *desktopShortcut;
    const wchar_t *folder;
    const wchar_t *log;
};

static BOOL ParseOptions(const wchar_t *const *args, int count, struct SetupOptions *options) {
    for (int i = 1; i < count; i++) {
        if (!_wcsicmp(args[i], L"/quiet")) {
            options->quiet = TRUE;
        } else if (!_wcsicmp(args[i], L"/norestart")) {
            /* Reboots are always suppressed. Accept the familiar installer option. */
        } else if (!_wcsicmp(args[i], L"/log") && !options->log && i + 1 < count) {
            options->log = args[++i];
        } else if (!_wcsicmp(args[i], L"/desktopshortcut") && !options->desktopShortcut) {
            options->desktopShortcut = L" INSTALLDESKTOPSHORTCUT=1";
        } else if (!_wcsicmp(args[i], L"/nodesktopshortcut") && !options->desktopShortcut) {
            options->desktopShortcut = L" INSTALLDESKTOPSHORTCUT=0";
        } else if (!_wcsnicmp(args[i], L"INSTALLFOLDER=", 14) && !options->folder) {
            options->folder = args[i] + 14;
            if (!options->folder[0] || wcschr(options->folder, L'"')) {
                return FALSE;
            }
        } else {
            return FALSE;
        }
    }
    return TRUE;
}

static DWORD StageMsi(HINSTANCE instance, wchar_t *directory, wchar_t *msiPath) {
    HRSRC resource = FindResourceW(instance, MAKEINTRESOURCEW(EMBEDDED_MSI), RT_RCDATA);
    DWORD length = resource ? SizeofResource(instance, resource) : 0;
    HGLOBAL handle = resource ? LoadResource(instance, resource) : NULL;
    const void *bytes = handle ? LockResource(handle) : NULL;
    if (!bytes || !length) {
        return ERROR_INSTALL_PACKAGE_INVALID;
    }

    GUID id;
    wchar_t uniqueName[40];
    wchar_t tempDirectory[MAX_PATH];
    DWORD count = GetTempPathW(ARRAYSIZE(tempDirectory), tempDirectory);
    if (!count || count >= ARRAYSIZE(tempDirectory) ||
        FAILED(CoCreateGuid(&id)) || !StringFromGUID2(&id, uniqueName, ARRAYSIZE(uniqueName)) ||
        FAILED(StringCchPrintfW(directory, MAX_PATH, L"%stensorlathe-%s", tempDirectory, uniqueName)) ||
        FAILED(StringCchPrintfW(msiPath, MAX_PATH, L"%s\\TensorLathe-windows-x64.msi", directory))) {
        return ERROR_INSTALL_PACKAGE_OPEN_FAILED;
    }
    if (!CreateDirectoryW(directory, NULL)) {
        return ERROR_INSTALL_PACKAGE_OPEN_FAILED;
    }
    HANDLE file = CreateFileW(msiPath, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        RemoveDirectoryW(directory);
        return ERROR_INSTALL_PACKAGE_OPEN_FAILED;
    }
    DWORD written = 0;
    BOOL wroteFile = WriteFile(file, bytes, length, &written, NULL);
    CloseHandle(file);
    if (!wroteFile || written != length) {
        DeleteFileW(msiPath);
        RemoveDirectoryW(directory);
        return ERROR_INSTALL_PACKAGE_OPEN_FAILED;
    }
    return ERROR_SUCCESS;
}

static UINT RunInstaller(HINSTANCE instance, const struct SetupOptions *options) {
    HMODULE library = LoadLibraryExW(L"msi.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!library) {
        return ERROR_INSTALL_SERVICE_FAILURE;
    }
#pragma warning(push)
#pragma warning(disable : 4191)
    SetInstallerUi setUi = (SetInstallerUi)GetProcAddress(library, "MsiSetInternalUI");
    EnableInstallerLog enableLog = (EnableInstallerLog)GetProcAddress(library, "MsiEnableLogW");
    InstallMsi install = (InstallMsi)GetProcAddress(library, "MsiInstallProductW");
#pragma warning(pop)
    wchar_t properties[MAX_PATH + 80] = L"REBOOT=ReallySuppress";
    if ((options->folder &&
         FAILED(StringCchPrintfW(properties, ARRAYSIZE(properties),
            L"REBOOT=ReallySuppress INSTALLFOLDER=\"%s\"", options->folder))) ||
        (options->desktopShortcut &&
         FAILED(StringCchCatW(properties, ARRAYSIZE(properties), options->desktopShortcut)))) {
        FreeLibrary(library);
        return ERROR_INVALID_PARAMETER;
    }
    if (!setUi || !enableLog || !install) {
        FreeLibrary(library);
        return ERROR_INSTALL_SERVICE_FAILURE;
    }
    if (options->log) {
        DWORD mode = INSTALLLOGMODE_VERBOSE | INSTALLLOGMODE_ERROR | INSTALLLOGMODE_WARNING |
                     INSTALLLOGMODE_INFO | INSTALLLOGMODE_ACTIONSTART | INSTALLLOGMODE_PROPERTYDUMP;
        UINT logStatus = enableLog(mode, options->log, INSTALLLOGATTRIBUTES_FLUSHEACHLINE);
        if (logStatus != ERROR_SUCCESS) {
            FreeLibrary(library);
            return logStatus;
        }
    }

    wchar_t directory[MAX_PATH];
    wchar_t msiPath[MAX_PATH];
    UINT status = StageMsi(instance, directory, msiPath);
    if (status == ERROR_SUCCESS) {
        setUi(options->quiet ? INSTALLUILEVEL_NONE : INSTALLUILEVEL_FULL, NULL);
        status = install(msiPath, properties);
        DeleteFileW(msiPath);
        RemoveDirectoryW(directory);
    }
    FreeLibrary(library);
    return status;
}

int WINAPI wWinMain(_In_ HINSTANCE instance, _In_opt_ HINSTANCE previous, _In_ PWSTR commandLine, _In_ int show) {
    (void)previous;
    (void)commandLine;
    (void)show;
    int count = 0;
    LPWSTR *args = CommandLineToArgvW(GetCommandLineW(), &count);
    if (!args) {
        return ERROR_OUTOFMEMORY;
    }
    struct SetupOptions options = {0};
    if (!ParseOptions((const wchar_t *const *)args, count, &options)) {
        if (!options.quiet) {
            MessageBoxW(NULL, L"Supported options: /quiet /norestart /log <path> INSTALLFOLDER=<path>\n"
                        L"Use /desktopshortcut or /nodesktopshortcut to set your desktop shortcut preference.",
                        L"TensorLathe Setup", MB_OK | MB_ICONINFORMATION);
        }
        LocalFree(args);
        return ERROR_INVALID_PARAMETER;
    }
    UINT status = RunInstaller(instance, &options);
    LocalFree(args);
    if (!options.quiet && status != ERROR_SUCCESS && status != ERROR_INSTALL_USEREXIT &&
        status != ERROR_SUCCESS_REBOOT_REQUIRED && status != ERROR_SUCCESS_REBOOT_INITIATED) {
        wchar_t error[120];
        if (SUCCEEDED(StringCchPrintfW(error, ARRAYSIZE(error),
                      L"Windows Installer returned error %u. You can run setup with /log <path> to record details.", status))) {
            MessageBoxW(NULL, error, L"TensorLathe Setup", MB_OK | MB_ICONERROR);
        }
    }
    return (int)status;
}
