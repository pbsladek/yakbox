"""Read the current memory charge for a local model process."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


class _RusageInfoV0(ctypes.Structure):
    """Layout of Darwin's rusage_info_v0 from sys/resource.h."""

    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("pkg_idle_wkups", ctypes.c_uint64),
        ("interrupt_wkups", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("wired_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("proc_start_abstime", ctypes.c_uint64),
        ("proc_exit_abstime", ctypes.c_uint64),
    ]


def process_memory_bytes(pid: int) -> int | None:
    """Read current physical footprint on macOS or current RSS on Linux."""
    try:
        if sys.platform == "darwin":
            info = _RusageInfoV0()
            proc = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
            proc.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
            if proc(pid, 0, ctypes.byref(info)) == 0:
                return int(info.phys_footprint)
        elif sys.platform.startswith("linux"):
            pages = Path(f"/proc/{pid}/statm").read_text().split()
            return int(pages[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError, AttributeError, IndexError, ValueError:
        pass
    return None
