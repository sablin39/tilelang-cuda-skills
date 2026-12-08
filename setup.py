"""Bundle flattened, link-verified agent skills and external.json into wheels."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
SKILLS = ROOT / "skills"
EXTERNAL_MANIFEST = SKILLS / "external.json"
LAYOUT_PATH = ROOT / "src" / "tilelang_cuda_skills" / "layout.py"
GITHUB_BLOB_BASE = "https://github.com/sablin39/tilelang-cuda-skills/blob/main/"


def _pypi_long_description() -> str:
    layout = _load_layout()
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return layout.links(
        text,
        lambda rel, suffix: f"{GITHUB_BLOB_BASE}{rel.lstrip('./')}{suffix}",
    )


def _load_layout():
    spec = importlib.util.spec_from_file_location("_tilelang_cuda_skills_layout", LAYOUT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load skill layout helper from {LAYOUT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tracked_skill_files(skills_dir: Path) -> list[Path]:
    if (skills_dir.parent / ".git").exists():
        res = subprocess.run(
            ["git", "ls-files", "-z", "--", "skills"],
            cwd=skills_dir.parent,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            return [
                path
                for rel in res.stdout.split("\0")
                if rel and (path := skills_dir.parent / rel).is_file()
            ]
    return [
        path
        for path in sorted(skills_dir.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo")
    ]


class SkillsBuildPy(build_py):
    def run(self) -> None:
        super().run()
        if self.editable_mode:
            return
        layout = _load_layout()
        skill_roots = layout.roots(SKILLS)
        destination = Path(self.build_lib) / "tilelang_cuda_skills" / "_skills"
        shutil.rmtree(destination, ignore_errors=True)
        destination.mkdir(parents=True, exist_ok=True)
        if EXTERNAL_MANIFEST.is_file():
            shutil.copy2(EXTERNAL_MANIFEST, destination / "external.json")
        for source in _tracked_skill_files(SKILLS):
            owner = next((r for r in skill_roots if source.is_relative_to(r)), None)
            if owner is None:
                continue
            target = destination / owner.name / source.relative_to(owner)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        layout.relocate(SKILLS, destination)
        errors = layout.check(SKILLS, destination)
        if errors:
            raise RuntimeError("skill bundle verification failed:\n" + "\n".join(errors))


setup(
    long_description=_pypi_long_description(),
    long_description_content_type="text/markdown",
    cmdclass={"build_py": SkillsBuildPy},
)
