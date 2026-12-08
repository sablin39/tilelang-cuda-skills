import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    from bs4 import BeautifulSoup
    import html2text  # noqa: F401
    import requests  # noqa: F401

    HAS_SCRAPER_DEPS = True
except ImportError:
    HAS_SCRAPER_DEPS = False


def load_scraper_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "scrape_cuda_docs.py"
    spec = importlib.util.spec_from_file_location("scrape_cuda_docs", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_SCRAPER_DEPS, "beautifulsoup4, html2text, and requests required")
class ScrapeCudaDocsTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_scraper_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_rejects_overlapping_unowned_and_bad_cli_combinations(self):
        out_dir = self.root / "out"
        nested_cache = out_dir / "cache"
        with self.assertRaises(ValueError):
            self.mod.validate_output_and_cache_paths(out_dir, "runtime", nested_cache)

        sym_out = self.root / "sym-out"
        real_target = self.root / "real-out"
        real_target.mkdir()
        sym_out.symlink_to(real_target, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.mod.validate_output_and_cache_paths(sym_out, "runtime", self.root / "cache")

        unowned = self.root / "unowned"
        unowned.mkdir()
        (unowned / "INDEX.md").write_text("# My Personal Notes Index\n")
        with self.assertRaises(RuntimeError):
            self.mod.validate_output_and_cache_paths(unowned, "runtime", self.root / "cache")

        # Reject `all --skip-download` upfront
        bad_all_skip = argparse.Namespace(
            api_type="all",
            output_dir=None,
            cache_dir=self.root / "cache",
            skip_download=True,
            force=False,
            workers=2,
        )
        with self.assertRaises(ValueError):
            self.mod.build_execution_plan(bad_all_skip)

        # Reject cross-target cache overlapping default PTX output dir
        bad_overlap_cache = argparse.Namespace(
            api_type="all",
            output_dir=None,
            cache_dir=self.mod.default_output_dir("ptx") / "9-instruction-set",
            skip_download=False,
            force=False,
            workers=2,
        )
        with self.assertRaises(ValueError):
            self.mod.build_execution_plan(bad_overlap_cache)

    def test_skip_download_with_empty_or_escaped_manifest_preserves_existing_snapshot(self):
        out_dir = self.root / "runtime-docs"
        cache_dir = self.root / "cache"
        out_dir.mkdir()
        (out_dir / "INDEX.md").write_text(
            "# CUDA Runtime API 13.5 Documentation Index\n\n"
            "- [Device](modules/group__cudart__device.md)\n"
        )
        (out_dir / "modules").mkdir()
        (out_dir / "modules" / "group__cudart__device.md").write_text("existing body\n")

        scraper = self.mod.APIScraper(
            "runtime", out_dir, cache_dir=cache_dir, skip_download=True
        )
        with self.assertRaises(RuntimeError):
            scraper.run()
        self.assertTrue((out_dir / "modules" / "group__cudart__device.md").is_file())

        # Malformed manifest with path traversal stem must fail closed before writing
        cache_dir.mkdir()
        vdir = cache_dir / "runtime-13.5"
        (vdir / "modules").mkdir(parents=True)
        (vdir / "data-structures").mkdir(parents=True)
        bad_manifest = {
            "api_type": "runtime",
            "version": "13.5",
            "cache_subdir": "runtime-13.5",
            "modules": [{"stem": "../evil", "filename": "group__CUDART.html"}],
            "structures": [{"stem": "structfoo", "filename": "structfoo.html"}],
        }
        (cache_dir / "runtime-latest-manifest.json").write_text(json.dumps(bad_manifest))
        with self.assertRaises(RuntimeError):
            scraper.run()
        self.assertFalse((self.root / "evil.md").exists())

    def test_api_staged_cache_transitive_discovery_and_partial_force_rollback(self):
        out_dir = self.root / "runtime-docs"
        cache_dir = self.root / "cache"
        out_dir.mkdir()
        (out_dir / "INDEX.md").write_text("# CUDA Runtime API 13.4 Documentation Index\n")
        (out_dir / "modules").mkdir()
        (out_dir / "modules" / "user_custom.md").write_text("do not delete user file\n")
        cache_dir.mkdir()
        (cache_dir / "unrelated_cache_file.txt").write_text("keep cache note\n")

        pages_v1 = {
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/apis.html": """
                <html><head><title>CUDA Runtime API 13.5</title></head><body>
                <a href="group__CUDART__EXECUTION.html">6.5. Execution Control</a>
                </body></html>
            """,
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structs.html": """
                <html><head><title>CUDA Runtime API 13.5</title></head><body>
                <a href="structs.html#structs">Data Structures</a>
                <a href="structcudaLaunchAttribute.html">7.43. cudaLaunchAttribute</a>
                </body></html>
            """,
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/unions.html": """
                <html><head><title>CUDA Runtime API 13.5</title></head><body>
                <a href="unions.html#unions">Unions</a>
                </body></html>
            """,
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html": """
                <html><head><title>CUDA Runtime API 13.5</title></head><body>
                <div role="main"><h1>6.5. Execution Control</h1>
                <p>Note that this function may also return error codes from previous, asynchronous launches.</p>
                <p>See <a href="https://developer.nvidia.com/cuda">CUDA Zone</a> and
                   <a href="unioncudaLaunchAttributeValue.html">cudaLaunchAttributeValue</a>.</p>
                <p><strong>See also:</strong> <a href="https://docs.nvidia.com/ext-guide">External Guide</a></p>
                <pre>typedef enum test_enum {
                    ITEM_A = 0,
                    ITEM_B = 1,
                } test_enum_t;</pre>
                </div></body></html>
            """,
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaLaunchAttribute.html": """
                <html><head><title>CUDA Runtime API 13.5</title></head><body>
                <div role="main"><h1>7.43. cudaLaunchAttribute</h1>
                <p>char pad[8 - sizeof(<a href="group__CUDART__TYPES.html#id">cudaLaunchAttributeID</a>)]</p>
                </div></body></html>
            """,
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/unioncudaLaunchAttributeValue.html": """
                <html><head><title>CUDA Runtime API 13.5</title></head><body>
                <div role="main"><h1>cudaLaunchAttributeValue</h1>
                <p>Nested <a href="structcudaAccessPolicyWindow.html">cudaAccessPolicyWindow</a></p>
                </div></body></html>
            """,
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaAccessPolicyWindow.html": """
                <html><head><title>CUDA Runtime API 13.5</title></head><body>
                <div role="main"><h1>cudaAccessPolicyWindow</h1><p>size_t num_bytes</p></div></body></html>
            """,
        }

        def attach_mocks(inst, table):
            def fake_fetch_index(rel):
                full = f"https://docs.nvidia.com/cuda/cuda-runtime-api/{rel}"
                if full not in table:
                    return 404, full, None
                soup = BeautifulSoup(table[full], "html.parser")
                inst._record_or_verify_version(soup, full)
                return 200, full, soup

            inst._fetch_index_url = fake_fetch_index
            inst.fetch_page = lambda url, session=None: (
                BeautifulSoup(table[url], "html.parser") if table.get(url) else None
            )

        # 1. Cold scrape: discovers transitive module -> union -> nested struct, excludes structs.html
        scraper = self.mod.APIScraper(
            "runtime", out_dir, cache_dir=cache_dir, force=True, workers=2
        )
        attach_mocks(scraper, pages_v1)
        scraper.run()

        self.assertEqual((cache_dir / "unrelated_cache_file.txt").read_text(), "keep cache note\n")
        self.assertEqual((out_dir / "modules" / "user_custom.md").read_text(), "do not delete user file\n")
        self.assertFalse((out_dir / "data-structures" / "structs.md").exists())
        self.assertTrue((out_dir / "data-structures" / "unioncudalaunchattributevalue.md").is_file())
        self.assertTrue((out_dir / "data-structures" / "structcudaaccesspolicywindow.md").is_file())

        struct_md = (out_dir / "data-structures" / "structcudalaunchattribute.md").read_text()
        self.assertIn("char pad[8 - sizeof(cudaLaunchAttributeID)]", struct_md)
        mod_md = (out_dir / "modules" / "group__cudart__execution.md").read_text()
        self.assertIn("ITEM_A = 0,", mod_md)
        self.assertIn("[CUDA Zone](https://developer.nvidia.com/cuda)", mod_md)
        self.assertIn("[External Guide](https://docs.nvidia.com/ext-guide)", mod_md)
        self.assertIn("return error codes from previous, asynchronous launches", mod_md)

        # 2. Warm non-force scrape: must retain identical transitive union + nested struct set!
        warm = self.mod.APIScraper(
            "runtime", out_dir, cache_dir=cache_dir, force=False, workers=2
        )
        attach_mocks(warm, pages_v1)
        warm.run()
        self.assertTrue((out_dir / "data-structures" / "structcudaaccesspolicywindow.md").is_file())

        # 3. Partial `--force` failure where module succeeds with NEW content and struct fails:
        # must NOT contaminate the cache used by subsequent `--skip-download`!
        pages_partial_fail = dict(pages_v1)
        pages_partial_fail[
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html"
        ] = """
            <html><head><title>CUDA Runtime API 13.5</title></head><body>
            <div role="main"><h1>6.5. Execution Control</h1><p>CONTAMINATED_NEW_BODY</p></div>
            </body></html>
        """
        pages_partial_fail[
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaLaunchAttribute.html"
        ] = None

        failing_force = self.mod.APIScraper(
            "runtime", out_dir, cache_dir=cache_dir, force=True, workers=1
        )
        attach_mocks(failing_force, pages_partial_fail)
        with self.assertRaises(RuntimeError):
            failing_force.run()

        offline = self.mod.APIScraper(
            "runtime", out_dir, cache_dir=cache_dir, skip_download=True
        )
        offline.run()
        self.assertNotIn(
            "CONTAMINATED_NEW_BODY",
            (out_dir / "modules" / "group__cudart__execution.md").read_text(),
        )

        # Unversioned HTTP 200 maintenance page must be rejected!
        pages_unversioned = dict(pages_v1)
        pages_unversioned[
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html"
        ] = "<html><head><title>Service Maintenance</title></head><body><div role='main'>Down</div></body></html>"
        unver_scraper = self.mod.APIScraper(
            "runtime", out_dir, cache_dir=cache_dir, force=True, workers=1
        )
        attach_mocks(unver_scraper, pages_unversioned)
        with self.assertRaises(RuntimeError):
            unver_scraper.run()

        # Non-CUDA status page that happens to include "13.5" in <title> must ALSO be rejected!
        pages_unversioned[
            "https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html"
        ] = "<html><head><title>Service status 13.5</title></head><body><div role='main'>Down</div></body></html>"
        spoof_ver_scraper = self.mod.APIScraper(
            "runtime", out_dir, cache_dir=cache_dir, force=True, workers=1
        )
        attach_mocks(spoof_ver_scraper, pages_unversioned)
        with self.assertRaises(RuntimeError):
            spoof_ver_scraper.run()

        # Directory symlink inside output_dir pointing elsewhere in output_dir must be refused!
        (out_dir / "elsewhere").mkdir()
        (out_dir / "modules").rename(out_dir / "modules_real")
        (out_dir / "modules").symlink_to(out_dir / "elsewhere", target_is_directory=True)
        with self.assertRaises(RuntimeError):
            sym_inside = self.mod.APIScraper(
                "runtime", out_dir, cache_dir=cache_dir, skip_download=True
            )
            sym_inside.run()
        (out_dir / "modules").unlink()
        (out_dir / "modules_real").rename(out_dir / "modules")

        # Interrupting _commit_staged_cache right after mkdtemp (before first os.replace)
        # must NOT mistake the empty temp holder for a backup or delete the active cache!
        stage_probe = cache_dir / ".stage-interrupt-probe"
        stage_probe.mkdir()
        real_os_replace = self.mod.os.replace

        def interrupt_before_first_rename(src, dst):
            raise KeyboardInterrupt("simulated Ctrl-C before first rename")

        with mock.patch.object(self.mod.os, "replace", side_effect=interrupt_before_first_rename):
            with self.assertRaises(KeyboardInterrupt):
                offline._commit_staged_cache(
                    stage_probe, cache_dir / "runtime-13.5", "{}\n"
                )
        self.assertTrue(
            (cache_dir / "runtime-13.5" / "modules" / "group__cudart__execution.md").is_file()
        )
        # Also verify interrupting on the SECOND rename restores backup_cache cleanly!
        stage_probe2 = cache_dir / ".stage-interrupt-probe2"
        stage_probe2.mkdir()
        call_count = {"n": 0}

        def interrupt_on_second_rename(src, dst):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise KeyboardInterrupt("simulated Ctrl-C after moving old cache to backup")
            return real_os_replace(src, dst)

        with mock.patch.object(self.mod.os, "replace", side_effect=interrupt_on_second_rename):
            with self.assertRaises(KeyboardInterrupt):
                offline._commit_staged_cache(
                    stage_probe2, cache_dir / "runtime-13.5", "{}\n"
                )
        self.assertTrue(
            (cache_dir / "runtime-13.5" / "modules" / "group__cudart__execution.md").is_file()
        )

        # Symlinked cache directory must be rejected by --skip-download!
        sym_cache = self.root / "sym-cache"
        sym_cache.mkdir()
        (sym_cache / "runtime-latest-manifest.json").write_text(
            (cache_dir / "runtime-latest-manifest.json").read_text()
        )
        (sym_cache / "runtime-13.5").symlink_to(cache_dir / "runtime-13.5", target_is_directory=True)
        sym_offline = self.mod.APIScraper(
            "runtime", out_dir, cache_dir=sym_cache, skip_download=True
        )
        with self.assertRaises(RuntimeError):
            sym_offline.run()
    def test_ptx_multiline_pre_tables_id_preservation_completeness_and_unrelated_dirs(self):
        html = """
        <html><head><title>PTX ISA 9.5</title></head><body>
        <div role="main" id="doc-root-anchor">
          <div id="first-chapter-wrapper">
          <section id="instruction-set">
            <h1>9. Instruction Set</h1>
            <section id="issue-gran">
              <h2>9.7. Issue Granularity</h2>
              <p>See <a href="index.html#arch-families">Table 70</a> and <a href="#sel-table">Table 46</a>.</p>
              <table id="sel-table">
                <caption id="sel-caption">Table 46 Selector components</caption>
                <thead>
                  <tr id="head-row-0"><th rowspan="2">vec</th><th colspan="2">Components</th></tr>
                  <tr><th>byte-id</th><th>thread-id</th></tr>
                </thead>
                <tbody>
                  <tr><td>1X</td><td>[0,1,2,3]</td><td rowspan="2">[0,1]</td></tr>
                  <tr><td>2X</td><td>[0,2]</td></tr>
                </tbody>
              </table>
              <table id="two-thread-sync">
                <thead><tr><th>Thread 0</th><th>Thread 1</th></tr></thead>
                <tbody>
                  <tr>
                    <td><pre>tcgen05.cp.cta_group::N [a], ...\nbar.warp.sync 0xffffffff</pre></td>
                    <td></td>
                  </tr>
                  <tr>
                    <td></td>
                    <td><pre>mbarrier.try_wait.relaxed.cluster\ntcgen05.fence::after_thread_sync</pre></td>
                  </tr>
                </tbody>
              </table>
            </section>
          </section>
          <section id="directives">
            <h1>11. Directives</h1>
            <section id="target-dir">
              <h2>11.1. .target</h2>
              <table id="arch-families">
                <thead><tr><th>Op</th><th>Expr</th></tr></thead>
                <tbody><tr><td>equ</td><td><code>!(a &lt; b || a &gt;= b)</code></td></tr></tbody>
              </table>
            </section>
            <p id="trailing-parent-note">Parent paragraph after nested child section.</p>
          </section>
          <section id="notices">
            <h1>14. Notices</h1>
            <section id="notice-item">
              <h2>14.1. Notice</h2>
              <p>Legal text.</p>
            </section>
          </section>
          </div>
        </div></body></html>
        """
        out_dir = self.root / "ptx-docs"
        out_dir.mkdir()
        (out_dir / "INDEX.md").write_text("# PTX ISA 9.4 Local Reference Index\n")
        (out_dir / "2026-notes").mkdir()
        (out_dir / "2026-notes" / "keep.md").write_text("unrelated user directory\n")

        # Full-spec completeness check rejects a 3-chapter partial response by default
        strict_ptx = self.mod.PTXScraper(out_dir, require_complete_spec=True)
        with self.assertRaises(RuntimeError):
            strict_ptx._build_and_publish_from_soup(BeautifulSoup(html, "html.parser"))

        ptx = self.mod.PTXScraper(out_dir, require_complete_spec=False)
        ptx._build_and_publish_from_soup(BeautifulSoup(html, "html.parser"))

        # Unrelated numbered user directory must survive untouched!
        self.assertTrue((out_dir / "2026-notes" / "keep.md").is_file())

        sec97 = (out_dir / "9-instruction-set" / "9.7-issue-granularity.md").read_text()
        self.assertIn("../11-directives/11.1-target.md#arch-families", sec97)
        self.assertIn("(#sel-table)", sec97)
        # Table caption & row IDs preserved!
        self.assertIn('<a id="sel-caption"></a>', sec97)
        self.assertIn('<a id="head-row-0"></a>', sec97)
        # Two-thread <pre> cells stay on single GFM table rows in their respective columns!
        self.assertIn(
            "| `tcgen05.cp.cta_group::N [a], ...`<br>`bar.warp.sync 0xffffffff` |  |",
            sec97,
        )
        self.assertIn(
            "|  | `mbarrier.try_wait.relaxed.cluster`<br>`tcgen05.fence::after_thread_sync` |",
            sec97,
        )
        self.assertTrue((out_dir / "14-notices" / "14.1-notice.md").is_file())
        self.assertIn("## 14. Notices", (out_dir / "INDEX.md").read_text())
        sec9 = (out_dir / "9-instruction-set" / "9-instruction-set.md").read_text()
        self.assertIn('<a id="doc-root-anchor"></a>', sec9)
        self.assertIn('<a id="first-chapter-wrapper"></a>', sec9)
        sec11 = (out_dir / "11-directives" / "11-directives.md").read_text()
        self.assertIn('<a id="trailing-parent-note"></a>', sec11)
        self.assertIn("Parent paragraph after nested child section.", sec11)
        sec111 = (out_dir / "11-directives" / "11.1-target.md").read_text()
        self.assertIn(r"| equ | `!(a < b \|\| a >= b)` |", sec111)


if __name__ == "__main__":
    unittest.main()
