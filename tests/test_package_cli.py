from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tilelang_cuda_skills import cli, layout, skills  # noqa: E402


class PackageCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo_skills = self.root / "repo_skills"
        self.bundled = self.root / "bundled_skills"
        self.home = self.root / "home"
        self.project = self.root / "project"
        self.home.mkdir()
        self.project.mkdir()

        # Create a local fixture with two cross-linked skills + external.json
        loop_dir = self.repo_skills / "tilelang-optimization-loop"
        sub_dir = self.repo_skills / "writing-tilelang-kernels"
        loop_dir.mkdir(parents=True)
        sub_dir.mkdir(parents=True)
        (loop_dir / "SKILL.md").write_text(
            "---\nname: tilelang-optimization-loop\ndescription: Loop.\n---\n"
            "See [writer](../writing-tilelang-kernels/SKILL.md).\n",
            encoding="utf-8",
        )
        (sub_dir / "SKILL.md").write_text(
            "---\nname: writing-tilelang-kernels\ndescription: Writer.\n---\n"
            "Back to [loop](../tilelang-optimization-loop/SKILL.md).\n",
            encoding="utf-8",
        )

        # Create a local KernelWiki git fixture with two commits; pin the FIRST commit
        # to prove external.json checks out the exact pinned revision rather than HEAD!
        self.kw_origin = self.root / "kernelwiki-origin"
        self.kw_origin.mkdir()
        (self.kw_origin / "SKILL.md").write_text("---\nname: kernel-wiki\ndescription: KW.\n---\n")
        (self.kw_origin / "scripts").mkdir()
        (self.kw_origin / "scripts" / "query.py").write_text(
            "import sys\nsys.exit(0)\n", encoding="utf-8"
        )
        (self.kw_origin / "wiki").mkdir()
        (self.kw_origin / "wiki" / "page.md").write_text("# Pinned v1\n", encoding="utf-8")
        git_env = dict(os.environ, GIT_ALLOW_PROTOCOL="file")
        for cmd in (
            ["init", "-q"],
            ["config", "user.name", "Test"],
            ["config", "user.email", "test@example.invalid"],
            ["add", "."],
            ["commit", "-qm", "v1"],
        ):
            subprocess.run(["git", "-C", str(self.kw_origin), *cmd], env=git_env, check=True)
        self.pinned_kw_sha = subprocess.check_output(
            ["git", "-C", str(self.kw_origin), "rev-parse", "HEAD"], text=True
        ).strip()

        # Advance HEAD to v2 so we verify pinned checkout selects v1, not v2
        (self.kw_origin / "wiki" / "page.md").write_text("# Unpinned v2\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.kw_origin), "commit", "-qam", "v2"], env=git_env, check=True)

        (self.repo_skills / "external.json").write_text(
            json.dumps(
                {"KernelWiki": {"url": str(self.kw_origin), "revision": self.pinned_kw_sha}},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        self.patchers = [
            patch.object(skills, "BUNDLED_SKILLS", self.bundled),
            patch.object(skills, "REPO_SKILLS", self.repo_skills),
            patch.dict(
                os.environ,
                {
                    "GIT_ALLOW_PROTOCOL": "file",
                    "HOME": str(self.home),
                },
            ),
        ]
        for p in self.patchers:
            p.start()
            self.addCleanup(p.stop)

    def _run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_real_suite_skills_are_flat_kebab_and_match_frontmatter_names(self):
        with patch.object(skills, "BUNDLED_SKILLS", ROOT / "nonexistent"), patch.object(
            skills, "REPO_SKILLS", ROOT / "skills"
        ):
            found = skills.available_skills()
            self.assertEqual(len(found), 10)
            self.assertIn("cuda", found)
            self.assertNotIn("cuda_skill", found)
            self.assertIn("designing-with-tilefoundry", found)
            self.assertIn("tilelang-optimization-loop", found)
            self.assertIn("writing-tilelang-kernels", found)
            for dir_name, path in found.items():
                self.assertEqual(path.parent, ROOT / "skills")
                text = (path / "SKILL.md").read_text(encoding="utf-8")
                front = text.split("---", 2)[1]
                declared = next(
                    line.split(":", 1)[1].strip()
                    for line in front.splitlines()
                    if line.startswith("name:")
                )
                self.assertEqual(dir_name, declared)
            ext = skills.external_skills()
            self.assertIn("KernelWiki", ext)
            self.assertEqual(len(ext["KernelWiki"]["revision"]), 40)
            self.assertEqual(layout.check(ROOT / "skills"), [])

    def test_install_dest_materializes_pinned_kernelwiki_without_git_or_home_side_effects(self):
        dest = self.project / ".agents" / "skills"
        installed = skills.install_skills(dest, fetch=True, force=False)
        self.assertEqual(len(installed), 3)
        # Must NOT touch $HOME/.agents/skills when installing to an explicit --dest!
        self.assertFalse((self.home / ".agents").exists())
        # Must checkout pinned v1 commit, strip .git, and write REVISION
        self.assertFalse((dest / "KernelWiki" / ".git").exists())
        self.assertEqual(
            (dest / "KernelWiki" / "REVISION").read_text(encoding="utf-8").strip(),
            self.pinned_kw_sha,
        )
        self.assertEqual(
            (dest / "KernelWiki" / "wiki" / "page.md").read_text(encoding="utf-8"),
            "# Pinned v1\n",
        )
        self.assertEqual(skills.check_installed_skills(dest, require_kernelwiki=True), [])

        # Tampering with REVISION is caught by offline check_installed_skills
        (dest / "KernelWiki" / "REVISION").write_text("0" * 40 + "\n", encoding="utf-8")
        self.assertTrue(skills.check_installed_skills(dest, require_kernelwiki=True))

        # Without --force, reinstalling refuses to clobber existing skills (tirx-harness contract)
        with self.assertRaisesRegex(FileExistsError, "use --force"):
            skills.install_skills(dest, fetch=False, force=False)

        # With --force, reinstalling repairs the tampered REVISION
        skills.install_skills(dest, fetch=True, force=True)
        self.assertEqual(skills.check_installed_skills(dest, require_kernelwiki=True), [])

    def test_project_scope_uses_workspace_relative_symlinks_like_tirx_harness(self):
        skills.install_for_scope(
            "project",
            "all",
            fetch=True,
            force=False,
            project_root=self.project,
        )
        self.assertFalse((self.home / ".agents").exists())
        claude_kw = self.project / ".claude" / "skills" / "KernelWiki"
        self.assertTrue(claude_kw.is_symlink())
        self.assertFalse(os.readlink(claude_kw).startswith("/"))
        for sub in (".agents/skills", ".claude/skills", ".codex/skills"):
            self.assertEqual(
                skills.check_installed_skills(self.project / sub, require_kernelwiki=True),
                [],
            )

    def test_global_scope_populates_canonical_and_mirrors_only_managed_skills(self):
        foreign = self.home / ".agents" / "skills" / "unrelated-skill"
        foreign.mkdir(parents=True)
        (foreign / "SKILL.md").write_text("---\nname: unrelated\ndescription: Foreign.\n---\n")
        installed = skills.install_for_scope(
            "global",
            "all",
            fetch=True,
            force=False,
            home=self.home,
        )
        self.assertTrue(installed)
        self.assertFalse((self.home / ".claude/skills/unrelated-skill").exists())
        self.assertFalse((self.home / ".codex/skills/unrelated-skill").exists())
        for sub in (".agents/skills", ".claude/skills", ".codex/skills"):
            target_dir = self.home / sub
            self.assertEqual(
                skills.check_installed_skills(target_dir, require_kernelwiki=True), []
            )
        self.assertTrue((self.home / ".claude/skills/KernelWiki").is_symlink())

        # Single-target global install (agy) writes directly to agy's folder
        skills.install_for_scope(
            "global",
            "agy",
            fetch=True,
            force=True,
            home=self.home,
        )
        self.assertEqual(
            skills.check_installed_skills(
                self.home / ".gemini/antigravity-cli/skills", require_kernelwiki=True
            ),
            [],
        )

    def test_bundled_wheel_layout_with_external_json_works_via_cli(self):
        for root in layout.roots(self.repo_skills):
            target = self.bundled / root.name
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-R", str(root), str(target)], check=True)
        subprocess.run(
            ["cp", str(self.repo_skills / "external.json"), str(self.bundled / "external.json")],
            check=True,
        )
        self.assertEqual(layout.check(self.repo_skills, self.bundled), [])

        dest = self.project / "wheel-dest"
        rc, out, err = self._run_cli("skills", "install", "--dest", str(dest))
        self.assertEqual(rc, 0, err)
        self.assertIn("KernelWiki", out)
        rc_chk, _, err_chk = self._run_cli(
            "skills", "check", "--dest", str(dest), "--no-env"
        )
        self.assertEqual(rc_chk, 0, err_chk)

    def test_external_fetch_failure_raises_actionable_error(self):
        dest = self.project / "bad-kw"
        with self.assertRaises(skills.ExternalSkillFetchError):
            skills.install_skills(
                dest,
                fetch=True,
                force=False,
                external_overrides={
                    "KernelWiki": {
                        "url": str(self.root / "nonexistent.git"),
                        "revision": "f" * 40,
                    }
                },
            )

    def test_check_environment_validates_versions_and_tools(self):
        dists = {
            "tilefoundry": SimpleNamespace(version="0.0.4"),
            "tilefoundry-nvidia": SimpleNamespace(version="0.0.4"),
            "tilelang": SimpleNamespace(version="0.1.16"),
        }

        def fake_dist(name: str):
            if name not in dists:
                raise skills.metadata.PackageNotFoundError(name)
            return dists[name]

        with patch.object(skills.metadata, "distribution", side_effect=fake_dist), patch.object(
            skills.shutil, "which", return_value="/usr/bin/tool"
        ), patch.object(skills.os, "access", return_value=True):
            self.assertEqual(skills.check_environment(), [])

            dists["tilefoundry"] = SimpleNamespace(version="0.0.3")
            errs = skills.check_environment()
            self.assertTrue(any("tilefoundry" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
