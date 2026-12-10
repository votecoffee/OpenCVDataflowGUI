#define UNICODE
#define _UNICODE
#include <windows.h>
#include <strsafe.h>
#include <wchar.h>

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR arguments, int show)
{
    (void)instance;
    (void)previous;
    (void)show;

    wchar_t runtime[32768];
    wchar_t command[32768];
    DWORD length = GetModuleFileNameW(NULL, runtime, ARRAYSIZE(runtime));
    if (!length || length >= ARRAYSIZE(runtime))
        return 2;
    wchar_t *filename = wcsrchr(runtime, L'\\');
    if (!filename || FAILED(StringCchCopyW(
            filename + 1, ARRAYSIZE(runtime) - (filename + 1 - runtime),
            L"runtime\\pythonw.exe")))
        return 2;
    if (FAILED(StringCchPrintfW(command, ARRAYSIZE(command),
            L"\"%ls\" -B -m opencv_dataflow.app %ls", runtime, arguments)))
        return 2;

    STARTUPINFOW startup = { sizeof(startup) };
    PROCESS_INFORMATION process = { 0 };
    if (!CreateProcessW(runtime, command, NULL, NULL, FALSE, 0, NULL, NULL,
            &startup, &process)) {
        MessageBoxW(NULL, L"Extract the entire ZIP before opening OpenCVDataflowGUI.exe.",
            L"OpenCV Dataflow GUI", MB_OK | MB_ICONERROR);
        return 2;
    }

    CloseHandle(process.hThread);
    DWORD result = 2;
    if (WaitForSingleObject(process.hProcess, INFINITE) == WAIT_OBJECT_0)
        GetExitCodeProcess(process.hProcess, &result);
    CloseHandle(process.hProcess);
    return (int)result;
}
