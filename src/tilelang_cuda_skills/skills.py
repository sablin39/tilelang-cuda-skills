"""Discover, install, and verify bundled TileLang/CUDA/TileFoundry agent skills."""

from __future__ import annotations

import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Mapping, Sequence

from . import layout

BUNDLED_SKILLS = Path(__file__).resolve().parent / "_skills"
REPO_SKILLS = Path(__file__).resolve().parents[2] / "skills"
EXTERNAL_FILENAME = "external.json"
REVISION_FILENAME = "REVISION"
HEX_SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
CLI_TARGETS = ("agents", "kimi", "claude", "codex", "agy", "cursor", "dsh")
DEFAULT_ALL_TARGETS = ("kimi", "claude", "codex")
EXPECTED_PACKAGES = (
    ("tilefoundry", "0.0.4"),
    ("tilefoundry-nvidia", "0.0.4"),
    ("tilelang", "0.1.16"),
)


class ExternalSkillFetchError(RuntimeError):
    """Local skills were installed, but fetching a pinned external skill failed."""


# Keep alias for callers catching KernelWikiError.
KernelWikiError = ExternalSkillFetchError


def _skills_source() -> tuple[Path, bool]:
    """Return ``(skills_root, is_flat)`` from wheel data or an editable repo checkout."""
    if BUNDLED_SKILLS.is_dir():
        return BUNDLED_SKILLS, True
    if REPO_SKILLS.is_dir():
        return REPO_SKILLS, False
    raise FileNotFoundError(
        f"no bundled skills at {BUNDLED_SKILLS} or source checkout at {REPO_SKILLS}"
    )


def available_skills() -> dict[str, Path]:
    """Map each bundled local skill directory name to its source path."""
    source_root, _ = _skills_source()
    return {path.name: path for path in sorted(layout.roots(source_root), key=lambda p: p.name)}


def external_skills() -> dict[str, dict[str, str]]:
    """Read pinned external skill declarations from ``external.json``."""
    source_root, _ = _skills_source()
    manifest = source_root / EXTERNAL_FILENAME
    if not manifest.is_file():
        return {}
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{manifest}: expected top-level JSON object")
    parsed: dict[str, dict[str, str]] = {}
    for name, entry in raw.items():
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            raise ValueError(f"{manifest}: invalid external skill name {name!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"{manifest}: {name!r} entry must be an object")
        url = entry.get("url")
        revision = entry.get("revision")
        if not isinstance(url, str) or not url.strip():
            raise ValueError(f"{manifest}: {name!r} must declare a non-empty 'url'")
        if not isinstance(revision, str) or not HEX_SHA_RE.fullmatch(revision.strip()):
            raise ValueError(f"{manifest}: {name!r} must declare a 40-char hex 'revision'")
        parsed[name] = {"url": url.strip(), "revision": revision.strip()}
    return parsed


def _external_structure_ok(name: str, skill_dir: Path, expected_revision: str | None = None) -> bool:
    if not (skill_dir / "SKILL.md").is_file():
        return False
    if name == "KernelWiki" and (
        not (skill_dir / "scripts" / "query.py").is_file() or not (skill_dir / "wiki").is_dir()
    ):
        return False
    if expected_revision is not None:
        rev_file = skill_dir / REVISION_FILENAME
        if rev_file.is_file():
            if rev_file.read_text(encoding="utf-8").strip() != expected_revision:
                return False
        elif (skill_dir / ".git").exists():
            res = subprocess.run(
                ["git", "-C", str(skill_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 or res.stdout.strip() != expected_revision:
                return False
    return True


def _smoke_external_skill(name: str, skill_dir: Path) -> bool:
    if not _external_structure_ok(name, skill_dir):
        return False
    if name != "KernelWiki":
        return True
    python = sys.executable or "python3"
    query = str(skill_dir / "scripts" / "query.py")
    smoke = subprocess.run(
        [python, query, "--tag", "nvfp4", "--type", "kernel", "--compact"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if smoke.returncode == 0:
        return True
    fallback = subprocess.run(
        [python, query, "--help"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return fallback.returncode == 0


def _checkout_pinned_revision(url: str, revision: str, checkout_dir: Path) -> str | None:
    """Checkout ``revision`` from ``url`` into ``checkout_dir``; return error string on failure."""
    checkout_dir.mkdir(parents=True, exist_ok=True)
    init = subprocess.run(
        ["git", "init", "-q", str(checkout_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if init.returncode != 0:
        return (init.stderr or init.stdout or "git init failed").strip()

    fetch = subprocess.run(
        ["git", "-C", str(checkout_dir), "fetch", "-q", "--depth", "1", url, revision],
        capture_output=True,
        text=True,
        check=False,
    )
    if fetch.returncode == 0:
        co = subprocess.run(
            ["git", "-C", str(checkout_dir), "checkout", "-q", "--detach", "FETCH_HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if co.returncode == 0:
            head = subprocess.run(
                ["git", "-C", str(checkout_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if head.returncode == 0 and head.stdout.strip() == revision:
                return None

    # Fallback for servers that disallow depth-1 fetch by raw commit SHA (TIRx-harness pattern).
    shutil.rmtree(checkout_dir, ignore_errors=True)
    clone = subprocess.run(
        ["git", "clone", "-q", "--no-checkout", url, str(checkout_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if clone.returncode != 0:
        return (clone.stderr or clone.stdout or fetch.stderr or "git clone failed").strip()
    co2 = subprocess.run(
        ["git", "-C", str(checkout_dir), "checkout", "-q", "--detach", revision],
        capture_output=True,
        text=True,
        check=False,
    )
    if co2.returncode != 0:
        return (co2.stderr or co2.stdout or f"git checkout {revision} failed").strip()
    head2 = subprocess.run(
        ["git", "-C", str(checkout_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head2.returncode != 0 or head2.stdout.strip() != revision:
        return f"checked out HEAD does not match pinned revision {revision}"
    return None


def materialize_external_skill(
    name: str,
    entry: Mapping[str, str],
    target: Path,
) -> Path:
    """Materialize one pinned external skill directly into ``target`` without ``.git``."""
    url = entry["url"]
    revision = entry["revision"]
    target = target.absolute()
    if (
        target.is_dir()
        and not target.is_symlink()
        and _external_structure_ok(name, target, revision)
        and (target / REVISION_FILENAME).is_file()
        and _smoke_external_skill(name, target)
    ):
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=target.parent) as tmp_str:
        tmp_root = Path(tmp_str)
        raw_checkout = tmp_root / "checkout"
        err = _checkout_pinned_revision(url, revision, raw_checkout)
        if err is not None:
            raise ExternalSkillFetchError(
                f"skills were installed, but fetching {name} ({url} @ {revision[:12]}) failed: {err}"
            )
        clean_copy = tmp_root / "clean"
        shutil.copytree(
            raw_checkout,
            clean_copy,
            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "*.pyc", "*.pyo"),
        )
        (clean_copy / REVISION_FILENAME).write_text(f"{revision}\n", encoding="utf-8")
        if not _smoke_external_skill(name, clean_copy):
            raise ExternalSkillFetchError(
                f"skills were installed, but {name} ({url} @ {revision[:12]}) failed validation"
            )
        _remove_entry(target)
        clean_copy.replace(target)
    return target


def _remove_entry(target: Path) -> None:
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)


def _install_entry(source: Path, target: Path, *, symlink: bool) -> None:
    if symlink and target.is_symlink() and target.exists() and target.resolve() == source.resolve():
        return
    if not symlink and not target.is_symlink() and target.exists() and target.resolve() == source.resolve():
        return
    _remove_entry(target)
    if symlink:
        target.symlink_to(source)
    else:
        shutil.copytree(
            source,
            target,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )


def install_skills(
    dest: Path,
    *,
    fetch: bool = True,
    force: bool = False,
    symlink: bool = False,
    external_overrides: Mapping[str, Mapping[str, str]] | None = None,
) -> list[Path]:
    """Copy bundled skills (and pinned external skills when ``fetch=True``) into ``dest``."""
    source_root, is_flat = _skills_source()
    skills = {path.name: path for path in sorted(layout.roots(source_root), key=lambda p: p.name)}
    if skills.keys() & set(external_skills()):
        raise ValueError("local skills and external.json entries must have disjoint names")
    externals: Mapping[str, Mapping[str, str]] = (
        (external_overrides if external_overrides is not None else external_skills())
        if fetch
        else {}
    )

    dest = Path(dest).expanduser().absolute()
    all_names = (*skills.keys(), *externals.keys())
    existing = [dest / name for name in all_names if (dest / name).exists() or (dest / name).is_symlink()]
    if existing and not force:
        raise FileExistsError(
            f"{', '.join(map(str, existing))} already exist; use --force to replace them"
        )

    dest.mkdir(parents=True, exist_ok=True)
    for name, src_dir in skills.items():
        _install_entry(src_dir, dest / name, symlink=symlink)

    if not symlink and not is_flat:
        layout.relocate(source_root, dest)

    errors = layout.check(source_root, dest)
    if errors:
        raise RuntimeError("installed skill verification failed:\n" + "\n".join(errors))

    installed = [dest / name for name in skills]
    for ext_name, ext_entry in externals.items():
        installed.append(materialize_external_skill(ext_name, ext_entry, dest / ext_name))
    return installed


def _resolve_cli_targets(target: str) -> tuple[str, ...]:
    if target == "all":
        return DEFAULT_ALL_TARGETS
    if target in CLI_TARGETS:
        return (target,)
    raise ValueError(f"--target must be one of {', '.join((*CLI_TARGETS, 'all'))}")


def scope_destinations(
    scope: str,
    target: str = "all",
    *,
    project_root: Path | None = None,
    home: Path | None = None,
) -> list[tuple[str, Path]]:
    clis = _resolve_cli_targets(target)
    base = ((home or Path.home()) if scope == "global" else (project_root or Path.cwd())).expanduser().absolute()
    if scope == "global":
        mapping = {
            "agents": base / ".agents" / "skills",
            "kimi": base / ".agents" / "skills",
            "claude": base / ".claude" / "skills",
            "codex": base / ".codex" / "skills",
            "agy": base / ".gemini" / "antigravity-cli" / "skills",
            "cursor": base / ".cursor" / "skills",
            "dsh": base / ".dsh" / "skills",
        }
    elif scope == "project":
        mapping = {
            "agents": base / ".agents" / "skills",
            "kimi": base / ".agents" / "skills",
            "claude": base / ".claude" / "skills",
            "codex": base / ".codex" / "skills",
            "agy": base / ".agents" / "skills",
            "cursor": base / ".cursor" / "skills",
            "dsh": base / ".dsh" / "skills",
        }
    else:
        raise ValueError("--scope must be project or global")
    seen: set[Path] = set()
    unique: list[tuple[str, Path]] = []
    for cli in clis:
        dest = mapping[cli]
        if dest not in seen:
            seen.add(dest)
            unique.append((cli, dest))
    return unique


def _link_relative_entries(
    primary: Path,
    mirror: Path,
    names: Sequence[str],
    *,
    relative: bool,
) -> list[Path]:
    mirror.mkdir(parents=True, exist_ok=True)
    linked: list[Path] = []
    for name in names:
        entry = primary / name
        if not entry.exists() and not entry.is_symlink():
            continue
        link = mirror / name
        target_arg = Path(os.path.relpath(entry, mirror)) if relative else entry
        if link.is_symlink() and link.exists() and link.resolve() == entry.resolve():
            linked.append(link)
            continue
        _remove_entry(link)
        link.symlink_to(target_arg, target_is_directory=True)
        linked.append(link)
    return linked


def install_for_scope(
    scope: str,
    target: str = "all",
    *,
    fetch: bool = True,
    force: bool = False,
    symlink: bool = False,
    project_root: Path | None = None,
    home: Path | None = None,
    external_overrides: Mapping[str, Mapping[str, str]] | None = None,
) -> list[Path]:
    """Install skills across agent CLI directories for ``project`` or ``global`` scope."""
    resolved_home = (home or Path.home()).expanduser().absolute()
    destinations = [
        dest for _, dest in scope_destinations(scope, target, project_root=project_root, home=resolved_home)
    ]
    skills = available_skills()
    externals: Mapping[str, Mapping[str, str]] = (
        (external_overrides if external_overrides is not None else external_skills())
        if fetch
        else {}
    )
    managed_names = (*skills.keys(), *externals.keys())

    if not force:
        conflicts = [
            dest / name
            for dest in destinations
            for name in managed_names
            if (dest / name).exists() or (dest / name).is_symlink()
        ]
        if conflicts:
            raise FileExistsError(
                f"{', '.join(map(str, conflicts))} already exist; use --force to replace them"
            )

    primary = destinations[0]
    installed = install_skills(
        primary,
        fetch=fetch,
        force=True,
        symlink=symlink,
        external_overrides=external_overrides,
    )
    # Mirror remaining CLI directories in the same scope (using workspace-relative symlinks
    # in project scope, matching TIRx-harness's .agents/skills <-> .claude/skills layout).
    use_relative = scope == "project"
    for mirror in destinations[1:]:
        installed.extend(
            _link_relative_entries(primary, mirror, managed_names, relative=use_relative)
        )
    return installed


def check_installed_skills(
    dest: Path,
    *,
    require_kernelwiki: bool = True,
    external_overrides: Mapping[str, Mapping[str, str]] | None = None,
) -> list[str]:
    """Offline read-only verification of one installed skills directory."""
    source_root, _ = _skills_source()
    dest = Path(dest).expanduser().absolute()
    errors = layout.check(source_root, dest)
    if require_kernelwiki:
        externals = external_overrides if external_overrides is not None else external_skills()
        for ext_name, ext_entry in externals.items():
            if not _external_structure_ok(ext_name, dest / ext_name, ext_entry["revision"]):
                errors.append(
                    f"{ext_name} missing, incomplete, or not at pinned revision "
                    f"{ext_entry['revision'][:12]} at {dest / ext_name}"
                )
    return errors


def check_environment() -> list[str]:
    """Offline read-only verification of expected Python distributions and build tools."""
    errors: list[str] = []
    for pkg_name, min_prefix in EXPECTED_PACKAGES:
        try:
            dist = metadata.distribution(pkg_name)
        except metadata.PackageNotFoundError:
            errors.append(f"missing Python package: {pkg_name} (expected {min_prefix})")
            continue
        if not dist.version.startswith(min_prefix):
            errors.append(
                f"unexpected {pkg_name} version: {dist.version} (expected {min_prefix})"
            )
    env_bin = Path(sys.executable).resolve().parent if sys.executable else None
    search_path = (
        f"{env_bin}{os.pathsep}{os.environ.get('PATH', '')}"
        if env_bin is not None
        else os.environ.get("PATH", "")
    )
    for tool in ("tilefoundry", "cmake", "ninja"):
        in_venv = env_bin is not None and os.access(env_bin / tool, os.X_OK)
        if not in_venv and shutil.which(tool, path=search_path) is None:
            errors.append(f"missing executable on PATH / venv bin: {tool}")
    return errors
