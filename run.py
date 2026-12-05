"""Compatibility entry point for ``python run.py``.

The installable package remains importable as ``breeze_stt``; this file keeps
the original project command working from the repository root.
"""

from breeze_stt.cli import run

if __name__ == "__main__":
    raise SystemExit(run())
