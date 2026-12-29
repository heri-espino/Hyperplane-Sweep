"""Register the existing Conda environment's DLL directories before CUDA imports.

On Windows, Python 3.8+ uses an explicit DLL search path for extension-module
dependencies. Adding Conda's Library/bin to PATH alone is not sufficient.
Handles returned by os.add_dll_directory must remain alive for the process.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

IS_WINDOWS = os.name == "nt"
_DLL_HANDLES = []
_REGISTERED_DIRS = set()


def configure_conda_dll_search(prefix: str | Path | None = None) -> tuple[str, ...]:
    """Register DLL directories from the active Conda prefix, once per process."""
    if not IS_WINDOWS:
        return ()

    active_prefix = Path(prefix or os.environ.get("CONDA_PREFIX") or sys.prefix)
    candidates = (
        active_prefix / "Library" / "bin",
        active_prefix / "Library" / "usr" / "bin",
        active_prefix / "Library" / "mingw-w64" / "bin",
        active_prefix / "Scripts",
        active_prefix,
    )
    added = []
    for directory in candidates:
        if not directory.is_dir():
            continue
        resolved = str(directory.resolve())
        key = resolved.casefold()
        if key in _REGISTERED_DIRS:
            continue
        try:
            handle = os.add_dll_directory(resolved)
        except (AttributeError, OSError) as exc:
            raise RuntimeError(
                f"Could not register Conda DLL search directory {resolved!r}: {exc}"
            ) from exc
        _DLL_HANDLES.append(handle)  # Keep the handle alive for this process.
        _REGISTERED_DIRS.add(key)
        added.append(resolved)
    return tuple(added)
