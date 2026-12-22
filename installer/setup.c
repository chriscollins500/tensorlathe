#include "include/tensorlathe/setup_win64.h"

#define ARRAYSIZE(values) (sizeof(values) / sizeof((values)[0]))
#define FAILED(status) ((status) < 0)

/* This id is also read by release verification without loading executable code. */
enum { EMBEDDED_MSI = 101, RAW_DATA = 10, OPTIONS_ALIGNMENT = 32 };
static const WCHAR folderPrefix[] = L"INSTALLFOLDER=";

struct SetupOptions {
    _Alignas(OPTIONS_ALIGNMENT) BOOL quiet;
    const WCHAR *desktopShortcut;
    const WCHAR *folder;
    const WCHAR *log;
};

static DWORD Format(LPWSTR dest, DWORD capacity, LPCWSTR pattern, ULONG_PTR first, ULONG_PTR second) {
    ULONG_PTR values[] = {first, second};
    return FormatMessageW((DWORD)FORMAT_MESSAGE_FROM_STRING | (DWORD)FORMAT_MESSAGE_ARGUMENT_ARRAY, pattern,
                          0, 0, dest, capacity, (char **)(void *)values);
}

static BOOL IsOption(LPCWSTR value, LPCWSTR option) {
    return CompareStringOrdinal(value, -1, option, -1, 1) == CSTR_EQUAL;
}

static BOOL ParseOptions(const WCHAR *const *args, int count, struct SetupOptions *options) {
#ifdef __clang__
#pragma unroll 2
#endif
    for (int i = 1; i < count; i++) {
        if (IsOption(args[i], L"/quiet")) {
            options->quiet = 1;
        } else if (IsOption(args[i], L"/norestart")) {
            /* Reboots are always suppressed. Accept the familiar installer option. */
        } else if (IsOption(args[i], L"/log") && !options->log && i + 1 < count) {
            options->log = args[++i];
        } else if (IsOption(args[i], L"/desktopshortcut") && !options->desktopShortcut) {
            options->desktopShortcut = L" INSTALLDESKTOPSHORTCUT=1";
        } else if (IsOption(args[i], L"/nodesktopshortcut") && !options->desktopShortcut) {
            options->desktopShortcut = L" INSTALLDESKTOPSHORTCUT=0";
        } else if (!options->folder && lstrlenW(args[i]) >= (int)ARRAYSIZE(folderPrefix) - 1 &&
                   CompareStringOrdinal(args[i], ARRAYSIZE(folderPrefix) - 1, folderPrefix, -1, 1) == CSTR_EQUAL) {
            options->folder = args[i] + (ARRAYSIZE(folderPrefix) - 1);
            if (!options->folder[0] || StrChrW(options->folder, L'"')) {
                return 0;
            }
        } else {
            return 0;
        }
    }
    return 1;
}

static DWORD StageMsi(HINSTANCE instance, WCHAR *directory, WCHAR *msiPath) {
    union ResourceId {
        ULONG_PTR number;
        LPCWSTR name;
    };
    const union ResourceId payload = {EMBEDDED_MSI};
    const union ResourceId type = {RAW_DATA};
    HRSRC resource = FindResourceW(instance, payload.name, type.name);
    DWORD length = resource ? SizeofResource(instance, resource) : 0;
    HGLOBAL handle = resource ? LoadResource(instance, resource) : 0;
    const void *bytes = handle ? LockResource(handle) : 0;
    if (!bytes || !length) {
        return ERROR_INSTALL_PACKAGE_INVALID;
    }

    GUID instanceId;
    WCHAR uniqueName[ARRAYSIZE(L"{00000000-0000-0000-0000-000000000000}")];
    WCHAR tempDirectory[MAX_PATH];
    DWORD count = GetTempPathW(ARRAYSIZE(tempDirectory), tempDirectory);
    if (!count || count >= ARRAYSIZE(tempDirectory) ||
        FAILED(CoCreateGuid(&instanceId)) || !StringFromGUID2(&instanceId, uniqueName, ARRAYSIZE(uniqueName)) ||
        !Format(directory, MAX_PATH, L"%1tensorlathe-%2", (ULONG_PTR)tempDirectory, (ULONG_PTR)uniqueName) ||
        !Format(msiPath, MAX_PATH, L"%1\\TensorLathe-windows-x64.msi", (ULONG_PTR)directory, 0)) {
        return ERROR_INSTALL_PACKAGE_OPEN_FAILED;
    }
    if (!CreateDirectoryW(directory, 0)) {
        return ERROR_INSTALL_PACKAGE_OPEN_FAILED;
    }
    HANDLE file = CreateFileW(msiPath, GENERIC_WRITE, 0, 0, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, 0);
    if ((ULONG_PTR)file == (ULONG_PTR)-1) {
        RemoveDirectoryW(directory);
        return ERROR_INSTALL_PACKAGE_OPEN_FAILED;
    }
    DWORD written = 0;
    BOOL wroteFile = WriteFile(file, bytes, length, &written, 0);
    CloseHandle(file);
    if (!wroteFile || written != length) {
        DeleteFileW(msiPath);
        RemoveDirectoryW(directory);
        return ERROR_INSTALL_PACKAGE_OPEN_FAILED;
    }
    return ERROR_SUCCESS;
}

static UINT RunInstaller(HINSTANCE instance, const struct SetupOptions *options) {
    HMODULE library = LoadLibraryExW(L"msi.dll", 0, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!library) {
        return ERROR_INSTALL_SERVICE_FAILURE;
    }
    union {
        FARPROC address;
        SetInstallerUi setUi;
        EnableInstallerLog enableLog;
        InstallMsi install;
    } api = {GetProcAddress(library, "MsiSetInternalUI")};
    SetInstallerUi setUi = api.setUi;
    api.address = GetProcAddress(library, "MsiEnableLogW");
    EnableInstallerLog enableLog = api.enableLog;
    api.address = GetProcAddress(library, "MsiInstallProductW");
    InstallMsi install = api.install;
    enum { propertySuffix = ARRAYSIZE(L"REBOOT=ReallySuppress INSTALLFOLDER=\"\" INSTALLDESKTOPSHORTCUT=1") };
    WCHAR properties[MAX_PATH + propertySuffix];
    LPCWSTR shortcut = options->desktopShortcut ? options->desktopShortcut : L"";
    LPCWSTR folder = options->folder ? options->folder : L"";
    LPCWSTR pattern = options->folder ? L"REBOOT=ReallySuppress INSTALLFOLDER=\"%1\"%2" : L"REBOOT=ReallySuppress%2";
    if (!Format(properties, ARRAYSIZE(properties), pattern, (ULONG_PTR)folder, (ULONG_PTR)shortcut)) {
        FreeLibrary(library);
        return ERROR_INVALID_PARAMETER;
    }
    if (!setUi || !enableLog || !install) {
        FreeLibrary(library);
        return ERROR_INSTALL_SERVICE_FAILURE;
    }
    if (options->log) {
        DWORD mode = (DWORD)INSTALLLOGMODE_VERBOSE | (DWORD)INSTALLLOGMODE_ERROR | (DWORD)INSTALLLOGMODE_WARNING |
                     (DWORD)INSTALLLOGMODE_INFO | (DWORD)INSTALLLOGMODE_ACTIONSTART | (DWORD)INSTALLLOGMODE_PROPERTYDUMP;
        UINT logStatus = enableLog(mode, options->log, INSTALLLOGATTRIBUTES_FLUSHEACHLINE);
        if (logStatus != ERROR_SUCCESS) {
            FreeLibrary(library);
            return logStatus;
        }
    }

    WCHAR directory[MAX_PATH];
    WCHAR msiPath[MAX_PATH];
    UINT status = StageMsi(instance, directory, msiPath);
    if (status == ERROR_SUCCESS) {
        setUi(options->quiet ? INSTALLUILEVEL_NONE : INSTALLUILEVEL_FULL, 0);
        status = install(msiPath, properties);
        DeleteFileW(msiPath);
        RemoveDirectoryW(directory);
    }
    FreeLibrary(library);
    return status;
}

int main(void) {
    HINSTANCE hInstance = GetModuleHandleW(0);
    if (!hInstance) {
        return ERROR_INVALID_PARAMETER;
    }
    int count = 0;
    LPWSTR *args = CommandLineToArgvW(GetCommandLineW(), &count);
    if (!args) {
        return ERROR_OUTOFMEMORY;
    }
    struct SetupOptions options = {0};
    if (!ParseOptions((const WCHAR *const *)args, count, &options)) {
        if (!options.quiet) {
            MessageBoxW(0, L"Supported options: /quiet /norestart /log <path> INSTALLFOLDER=<path>\n"
                        L"Use /desktopshortcut or /nodesktopshortcut to set your desktop shortcut preference.",
                        L"TensorLathe Setup", MB_ICONINFORMATION);
        }
        LocalFree((HLOCAL)args);
        return ERROR_INVALID_PARAMETER;
    }
    UINT status = RunInstaller(hInstance, &options);
    LocalFree((HLOCAL)args);
    if (!options.quiet && status != ERROR_SUCCESS && status != ERROR_INSTALL_USEREXIT &&
        status != ERROR_SUCCESS_REBOOT_REQUIRED && status != ERROR_SUCCESS_REBOOT_INITIATED) {
        WCHAR error[MAX_PATH];
        if (Format(error, ARRAYSIZE(error),
                      L"Windows Installer returned error %1!u!. You can run setup with /log <path> to record details.", status, 0)) {
            MessageBoxW(0, error, L"TensorLathe Setup", MB_ICONERROR);
        }
    }
    return (int)status;
}
