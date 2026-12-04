"""Application bootstrap for launching the nuLLm Desktop GUI or CLI."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def _ensure_matching_tcltk() -> None:
    """Ensure TCL_LIBRARY/TK_LIBRARY match this Python interpreter's own tcl folder on Windows."""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    tcl_dir = Path(sys.base_prefix) / "tcl"
    tcl_lib = tcl_dir / "tcl8.6"
    tk_lib = tcl_dir / "tk8.6"
    if tcl_lib.exists():
        os.environ["TCL_LIBRARY"] = str(tcl_lib)
    if tk_lib.exists():
        os.environ["TK_LIBRARY"] = str(tk_lib)


def launch_gui() -> None:
    """Initialize logging and start the Tkinter + Matplotlib desktop application."""
    _ensure_matching_tcltk()
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,
    )
    from .ui import NuLLMDesktopApp

    app = NuLLMDesktopApp()
    app.run()
