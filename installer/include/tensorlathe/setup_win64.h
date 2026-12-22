#ifndef TENSORLATHE_SETUP_WIN64_H
#define TENSORLATHE_SETUP_WIN64_H
#ifndef _M_X64
#error TensorLathe Setup requires Windows x64.
#endif

typedef unsigned short WCHAR;
typedef unsigned long long ULONG_PTR;
typedef unsigned long DWORD;
typedef unsigned int UINT;
typedef int BOOL;
typedef void *HANDLE;
typedef struct HINSTANCE__ *HINSTANCE;
typedef HINSTANCE HMODULE;
typedef struct HRSRC__ *HRSRC;
typedef struct HGLOBAL__ *HGLOBAL;
typedef struct HLOCAL__ *HLOCAL;
typedef struct HWND__ *HWND;
typedef struct SecurityAttributes *LPSECURITY_ATTRIBUTES;
typedef struct Overlapped *LPOVERLAPPED;
typedef unsigned long GUID[4];
typedef long long (*FARPROC)(void);
typedef const WCHAR *LPCWSTR;
typedef WCHAR *LPWSTR;
typedef const char *LPCSTR;
typedef int INSTALLUILEVEL;
typedef INSTALLUILEVEL (*SetInstallerUi)(INSTALLUILEVEL, HWND *);
typedef UINT (*EnableInstallerLog)(DWORD, LPCWSTR, DWORD);
typedef UINT (*InstallMsi)(LPCWSTR, LPCWSTR);

enum {
    FORMAT_MESSAGE_FROM_STRING = 1024,
    FORMAT_MESSAGE_ARGUMENT_ARRAY = 8192,
    MAX_PATH = 260,
    CREATE_NEW = 1,
    FILE_ATTRIBUTE_NORMAL = 128,
    LOAD_LIBRARY_SEARCH_SYSTEM32 = 2048,
    ERROR_SUCCESS = 0,
    ERROR_OUTOFMEMORY = 14,
    ERROR_INVALID_PARAMETER = 87,
    ERROR_INSTALL_SERVICE_FAILURE = 1601,
    ERROR_INSTALL_USEREXIT = 1602,
    ERROR_INSTALL_PACKAGE_OPEN_FAILED = 1619,
    ERROR_INSTALL_PACKAGE_INVALID = 1620,
    ERROR_SUCCESS_REBOOT_INITIATED = 1641,
    ERROR_SUCCESS_REBOOT_REQUIRED = 3010,
    INSTALLUILEVEL_NONE = 2,
    INSTALLUILEVEL_FULL = 5,
    INSTALLLOGMODE_VERBOSE = 4096,
    INSTALLLOGMODE_ERROR = 2,
    INSTALLLOGMODE_WARNING = 4,
    INSTALLLOGMODE_INFO = 16,
    INSTALLLOGMODE_ACTIONSTART = 256,
    INSTALLLOGMODE_PROPERTYDUMP = 1024,
    INSTALLLOGATTRIBUTES_FLUSHEACHLINE = 2,
    GENERIC_WRITE = 0x40000000,
    MB_ICONERROR = 16,
    MB_ICONINFORMATION = 64,
    CSTR_EQUAL = 2,
};

__declspec(dllimport) HMODULE GetModuleHandleW(LPCWSTR);
__declspec(dllimport) HRSRC FindResourceW(HMODULE, LPCWSTR, LPCWSTR);
__declspec(dllimport) DWORD SizeofResource(HMODULE, HRSRC);
__declspec(dllimport) HGLOBAL LoadResource(HMODULE, HRSRC);
__declspec(dllimport) void *LockResource(HGLOBAL);
__declspec(dllimport) DWORD GetTempPathW(DWORD, LPWSTR);
__declspec(dllimport) long CoCreateGuid(GUID *);
__declspec(dllimport) int StringFromGUID2(const GUID *, LPWSTR, int);
__declspec(dllimport) BOOL CreateDirectoryW(LPCWSTR, LPSECURITY_ATTRIBUTES);
__declspec(dllimport) HANDLE CreateFileW(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
__declspec(dllimport) BOOL RemoveDirectoryW(LPCWSTR);
__declspec(dllimport) BOOL DeleteFileW(LPCWSTR);
__declspec(dllimport) BOOL WriteFile(HANDLE, const void *, DWORD, DWORD *, LPOVERLAPPED);
__declspec(dllimport) BOOL CloseHandle(HANDLE);
__declspec(dllimport) HMODULE LoadLibraryExW(LPCWSTR, HANDLE, DWORD);
__declspec(dllimport) FARPROC GetProcAddress(HMODULE, LPCSTR);
__declspec(dllimport) BOOL FreeLibrary(HMODULE);
__declspec(dllimport) LPWSTR GetCommandLineW(void);
__declspec(dllimport) LPWSTR *CommandLineToArgvW(LPCWSTR, int *);
__declspec(dllimport) int MessageBoxW(HWND, LPCWSTR, LPCWSTR, UINT);
__declspec(dllimport) HLOCAL LocalFree(HLOCAL);

__declspec(dllimport) int CompareStringOrdinal(LPCWSTR, int, LPCWSTR, int, BOOL);
__declspec(dllimport) int lstrlenW(LPCWSTR);
__declspec(dllimport) LPWSTR StrChrW(LPCWSTR, WCHAR);
__declspec(dllimport) DWORD FormatMessageW(DWORD, const void *, DWORD, DWORD, LPWSTR, DWORD, char **);

enum { GUID_BYTES = 16, POINTER_BYTES = 8 };
_Static_assert((_Bool)(sizeof(GUID) == GUID_BYTES && _Alignof(GUID) == 4), "GUID storage");
_Static_assert((_Bool)(sizeof(HANDLE) == POINTER_BYTES && sizeof(ULONG_PTR) == POINTER_BYTES &&
                       sizeof(WCHAR) == 2), "Windows x64");
_Static_assert((_Bool)(sizeof(INSTALLUILEVEL) == sizeof(int)), "MSI UI level");

#endif
