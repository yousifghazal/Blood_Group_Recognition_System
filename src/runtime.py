"""Process settings for long training jobs."""
import sys


def full_speed() -> None:
    """Ask Windows not to slow this process down while its window is in the background.

    Windows 11 moves background programs to slow cores ("efficiency mode"), which made
    training about five times slower. The setting affects only the calling process.
    """
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]

    try:
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        s = PowerThrottling(1, 1, 0)
        k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s))
    except (OSError, AttributeError):  # older Windows: nothing to change
        pass
