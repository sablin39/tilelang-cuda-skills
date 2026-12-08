"""The ``tilelang-cuda-skills`` command-line interface."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from . import __version__, skills


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tilelang-cuda-skills",
        description="Manage bundled TileFoundry, TileLang, and CUDA/CuTe C++ agent skills.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"tilelang-cuda-skills {__version__}",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    skill_parser = commands.add_parser("skills", help="list, install, or check bundled agent skills")
    skill_commands = skill_parser.add_subparsers(dest="skills_command", required=True)

    skill_commands.add_parser("list", help="list the bundled skills")

    install = skill_commands.add_parser(
        "install",
        help="install all skills into an agent skills directory or CLI scope",
    )
    install_where = install.add_mutually_exclusive_group(required=True)
    install_where.add_argument(
        "--dest",
        type=Path,
        help="explicit skills directory, such as .agents/skills or .claude/skills",
    )
    install_where.add_argument(
        "--scope",
        choices=("project", "global"),
        help="install across agent CLIs in project (./.*) or global (~/.agents, ~/.claude, ~/.codex) scope",
    )
    install.add_argument(
        "--target",
        choices=(*skills.CLI_TARGETS, "all"),
        default="all",
        help="target CLI when using --scope (default: all -> .agents/kimi, claude, codex; also accepts agy, cursor, dsh)",
    )
    install.add_argument(
        "--no-fetch",
        "--no-kernelwiki",
        dest="no_fetch",
        action="store_true",
        help="skip cloning/linking the standalone KernelWiki skill",
    )
    install.add_argument(
        "--force",
        action="store_true",
        help="replace skill directories that already exist",
    )
    install.add_argument(
        "--symlink",
        action="store_true",
        help="symlink skill directories instead of copying files",
    )

    check = skill_commands.add_parser(
        "check",
        help="verify installed skill files, links, and Python packages offline",
    )
    check_where = check.add_mutually_exclusive_group(required=True)
    check_where.add_argument(
        "--dest",
        type=Path,
        help="explicit skills directory to verify",
    )
    check_where.add_argument(
        "--scope",
        choices=("project", "global"),
        help="verify agent CLI directories in project or global scope",
    )
    check.add_argument(
        "--target",
        choices=(*skills.CLI_TARGETS, "all"),
        default="all",
        help="target CLI when using --scope (default: all)",
    )
    check.add_argument(
        "--no-fetch",
        "--no-kernelwiki",
        dest="no_fetch",
        action="store_true",
        help="skip checking for KernelWiki in the target directory",
    )
    check.add_argument(
        "--no-env",
        action="store_true",
        help="skip checking installed Python distributions (tilefoundry, tilelang, cmake, ninja)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.skills_command == "list":
            print("\n".join(skills.available_skills()))
            return 0

        if args.skills_command == "install":
            if args.dest is not None:
                installed = skills.install_skills(
                    args.dest,
                    fetch=not args.no_fetch,
                    force=args.force,
                    symlink=args.symlink,
                )
            else:
                installed = skills.install_for_scope(
                    args.scope,
                    args.target,
                    fetch=not args.no_fetch,
                    force=args.force,
                    symlink=args.symlink,
                )
            for path in installed:
                print(f"installed {path}")
            return 0

        if args.skills_command == "check":
            errors: list[str] = []
            if args.dest is not None:
                destinations = [args.dest]
            else:
                destinations = [dest for _, dest in skills.scope_destinations(args.scope, args.target)]
            for dest in destinations:
                errors.extend(
                    skills.check_installed_skills(
                        dest,
                        require_kernelwiki=not args.no_fetch,
                    )
                )
            if not args.no_env:
                errors.extend(skills.check_environment())
            for err in errors:
                print(f"tilelang-cuda-skills: error: {err}", file=sys.stderr)
            if errors:
                return 1
            print("Skill installation and environment: PASS")
            return 0
    except (
        FileExistsError,
        FileNotFoundError,
        RuntimeError,
        ValueError,
        skills.KernelWikiError,
    ) as error:
        print(f"tilelang-cuda-skills: error: {error}", file=sys.stderr)
        return 1
    return 0
