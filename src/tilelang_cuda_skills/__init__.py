"""Agent skills and installer CLI for TileFoundry, TileLang, and CUDA/CuTe C++."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .skills import (
    BUNDLED_SKILLS,
    ExternalSkillFetchError,
    KernelWikiError,
    available_skills,
    check_environment,
    check_installed_skills,
    external_skills,
    install_for_scope,
    install_skills,
    materialize_external_skill,
)

try:
    __version__ = version("tilelang-cuda-skills")
except PackageNotFoundError:
    __version__ = "0.1.0.dev0"

__all__ = [
    "BUNDLED_SKILLS",
    "ExternalSkillFetchError",
    "KernelWikiError",
    "__version__",
    "available_skills",
    "check_environment",
    "check_installed_skills",
    "external_skills",
    "install_for_scope",
    "install_skills",
    "materialize_external_skill",
]
