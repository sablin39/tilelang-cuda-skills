"""Allow ``python -m tilelang_cuda_skills`` execution."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
