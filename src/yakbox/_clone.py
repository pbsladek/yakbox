"""Best-effort copy-on-write file cloning for supported filesystems."""

from __future__ import annotations

import ctypes
import fcntl
import os
import sys
from pathlib import Path


def clone_file(source: Path, destination: Path) -> bool:
    """Create an independent file with shared extents when available."""
    try:
        if sys.platform == "darwin":
            return _clone_darwin(source, destination)
        if sys.platform.startswith("linux") and (
            request := getattr(fcntl, "FICLONE", None)
        ):
            with source.open("rb") as reader, destination.open("xb") as writer:
                fcntl.ioctl(writer.fileno(), request, reader.fileno())
            return True
    except AttributeError, OSError:
        pass
    return False


def _clone_darwin(source: Path, destination: Path) -> bool:
    clone = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True).clonefile
    clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32)
    clone.restype = ctypes.c_int
    return int(clone(os.fsencode(source), os.fsencode(destination), 0)) == 0
