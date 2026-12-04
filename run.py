"""Entry point for the nuLLm desktop scientific application and Rich terminal CLI."""

from __future__ import annotations

import sys

from nullm.terminal import main_cli

if __name__ == "__main__":
    raise SystemExit(main_cli(sys.argv[1:]))
