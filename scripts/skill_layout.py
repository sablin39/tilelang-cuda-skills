#!/usr/bin/env python3
"""Source-checkout CLI wrapper around ``tilelang_cuda_skills.layout``."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tilelang_cuda_skills.layout import (  # noqa: E402
    LINK,
    check,
    links,
    main,
    reachable_errors,
    relocate,
    relocated,
    roots,
)

__all__ = [
    "LINK",
    "check",
    "links",
    "main",
    "reachable_errors",
    "relocate",
    "relocated",
    "roots",
]

if __name__ == "__main__":
    raise SystemExit(main())
