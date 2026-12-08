#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "beautifulsoup4>=4.12",
#   "html2text>=2024.2.26",
#   "requests>=2.31",
# ]
# ///
"""Unified NVIDIA CUDA & PTX documentation scraper.

Adapted from `scrape_cuda_docs.py` in `technillogue/ptx-isa-markdown`:
  https://github.com/technillogue/ptx-isa-markdown (commit 64cfba5f)
Original author/credit: technillogue (https://github.com/technillogue).

Enhancements for `tilelang-cuda-skills`:
- Defaults output paths to `skills/cuda_skill/references/{ptx-docs,cuda-runtime-docs,cuda-driver-docs}`
  and stages version-keyed raw HTML->Markdown caches + manifests under `$TMPDIR/cuda-docs-scrape-cache`
  (or `--cache-dir`) so failed refreshes never contaminate an active cache or published snapshot.
- Supports `all` (`ptx`, `runtime`, `driver`) and parallel page downloads (`--workers`).
- Cleans navigation, TOC summary tables, headerlinks, and internal API links in the HTML DOM
  (preserving external hyperlinks, async-error notes, C array declarators, and enum commas),
  renders HTML tables (including `rowspan`/`colspan` and multi-line `<pre>` cells) directly to
  single-row GFM pipe tables without losing element IDs, discovers all Driver/Runtime `struct` and
  `union` pages transitively while excluding index filenames, preserves all 14 PTX chapters and all
  source HTML IDs, rewrites and validates internal/cross-file PTX `#anchor` links, and publishes
  owned snapshot files atomically with `BaseException` rollback while preserving unrelated files.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.parse import unquote, urljoin, urlsplit

from bs4 import BeautifulSoup, Tag
import html2text
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCES_DIR = REPO_ROOT / "skills" / "cuda_skill" / "references"
DEFAULT_CACHE_ROOT = Path(tempfile.gettempdir()) / "cuda-docs-scrape-cache"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

MD_LINK_RE = re.compile(r"(!?\[[^\]\n]*\]\()(<[^>\n]+>|[^\s)]+)(\))")
ANCHOR_DEF_RE = re.compile(r'<a\s+id="([^"]+)"\s*>\s*</a>')
SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
VERSION_RE = re.compile(r"^\d+\.\d+$")
PTX_SELF_URL_RE = re.compile(
    r"^(?:https?://docs\.nvidia\.com/cuda/parallel-thread-execution/)?(?:index\.html)?#(.+)$",
    re.IGNORECASE,
)

SNAPSHOT_INDEX_HEADERS = {
    "ptx": re.compile(r"^# PTX ISA(?: \d+\.\d+)? Local Reference Index$"),
    "runtime": re.compile(r"^# CUDA Runtime API(?: \d+\.\d+)? Documentation Index$"),
    "driver": re.compile(r"^# CUDA Driver API(?: \d+\.\d+)? Documentation Index$"),
}
EXCLUDED_STRUCT_INDEX_FILES = {"structs.html", "unions.html", "annotated.html"}

BLOCK_ANCHOR_TAGS = {
    "section",
    "table",
    "figure",
    "div",
    "p",
    "dl",
    "aside",
    "ul",
    "ol",
    "blockquote",
    "pre",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
}


def make_html2text() -> html2text.HTML2Text:
    """Create a configured HTML2Text converter (one per thread/worker)."""
    h2t = html2text.HTML2Text()
    h2t.body_width = 0
    h2t.ignore_links = False
    h2t.ignore_images = False
    h2t.ignore_emphasis = False
    h2t.skip_internal_links = False
    h2t.unicode_snob = True
    h2t.decode_errors = "ignore"
    return h2t


def normalize_markdown_whitespace(text: str) -> str:
    """Strip trailing whitespace on every line and bound consecutive blank lines."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{4,}", "\n\n\n", joined)
    return joined.strip() + "\n"


def validate_safe_token(value: str, label: str) -> str:
    """Require a simple filename/directory token with no path separators or traversal."""
    if not isinstance(value, str) or not SAFE_STEM_RE.fullmatch(value) or ".." in value:
        raise RuntimeError(f"Unsafe {label} in manifest or page metadata: {value!r}")
    return value


def ensure_contained_path(
    base_dir: Path, candidate: Path, label: str, *, reject_symlinks: bool = False
) -> Path:
    """Verify candidate stays strictly underneath base_dir (and optionally traverses zero symlinks)."""
    base_abs = Path(os.path.abspath(base_dir))
    cand_abs = Path(os.path.abspath(candidate))
    if reject_symlinks:
        if base_dir.is_symlink() or base_abs.is_symlink():
            raise RuntimeError(f"Symlinked root directory refused for {label}: {base_dir}")
        try:
            rel_parts = cand_abs.relative_to(base_abs).parts
        except ValueError as exc:
            raise RuntimeError(
                f"Path escape refused for {label}: {cand_abs} is outside {base_abs}"
            ) from exc
        if not rel_parts:
            raise RuntimeError(f"Path escape refused for {label}: {cand_abs} equals {base_abs}")
        cur = base_abs
        for part in rel_parts:
            if part in ("", ".", ".."):
                raise RuntimeError(f"Unsafe relative component {part!r} for {label}")
            cur = cur / part
            if cur.is_symlink():
                raise RuntimeError(f"Symlink path refused for {label}: {cur}")
    base_res = base_abs.resolve(strict=False)
    cand_res = cand_abs.resolve(strict=False)
    if cand_res == base_res or not cand_res.is_relative_to(base_res):
        raise RuntimeError(
            f"Path escape refused for {label}: {cand_res} is outside {base_res}"
        )
    return cand_abs if reject_symlinks else cand_res


def _protected_roots() -> set[Path]:
    roots = {
        Path("/").resolve(),
        REPO_ROOT.resolve(),
        (REPO_ROOT / "skills").resolve(),
        (REPO_ROOT / "skills" / "cuda_skill").resolve(),
        DEFAULT_REFERENCES_DIR.resolve(),
    }
    try:
        roots.add(Path.home().resolve())
    except Exception:
        pass
    return roots


def paths_overlap(a: Path, b: Path) -> bool:
    a_res = a.resolve(strict=False)
    b_res = b.resolve(strict=False)
    return a_res == b_res or a_res.is_relative_to(b_res) or b_res.is_relative_to(a_res)


def iter_markdown_links(text: str):
    """Yield (is_image, raw_target) for Markdown inline links outside fenced code blocks."""
    fence: str | None = None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            continue
        if fence is not None:
            continue
        for match in MD_LINK_RE.finditer(line):
            is_img = match.group(1).startswith("!")
            raw = match.group(2).strip("<>")
            yield is_img, raw


def parse_owned_snapshot_files(output_dir: Path, target_kind: str) -> set[str]:
    """Validate an existing snapshot INDEX.md header and return exact owned relative paths."""
    out_abs = Path(os.path.abspath(output_dir))
    if out_abs.is_symlink():
        raise ValueError(f"Refusing symlinked output_dir: {out_abs}")
    if not out_abs.exists():
        return set()
    if not out_abs.is_dir():
        raise ValueError(f"output_dir exists and is not a real directory: {out_abs}")

    entries = list(out_abs.iterdir())
    if not entries:
        return set()

    index_path = out_abs / "INDEX.md"
    if not index_path.is_file() or index_path.is_symlink():
        raise RuntimeError(
            f"Refusing to modify non-empty directory without snapshot INDEX.md: {out_abs}"
        )

    index_text = index_path.read_text(encoding="utf-8")
    first_nonempty = next((ln.strip() for ln in index_text.splitlines() if ln.strip()), "")
    header_re = SNAPSHOT_INDEX_HEADERS[target_kind]
    if not header_re.fullmatch(first_nonempty):
        raise RuntimeError(
            f"Refusing to modify {out_abs}: INDEX.md header {first_nonempty!r} "
            f"is not a {target_kind} scraper snapshot"
        )

    owned: set[str] = {"INDEX.md"}
    for is_img, raw in iter_markdown_links(index_text):
        if is_img:
            continue
        parsed = urlsplit(raw)
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        raw_rel = unquote(parsed.path)
        if raw_rel.startswith("/"):
            raise RuntimeError(f"Absolute path in snapshot INDEX.md refused: {raw_rel!r}")
        pure = PurePosixPath(raw_rel)
        if not pure.parts or any(part in ("", ".", "..") for part in pure.parts):
            raise RuntimeError(f"Unsafe relative path in snapshot INDEX.md: {raw_rel!r}")
        rel_norm = pure.as_posix()
        ensure_contained_path(
            out_abs,
            out_abs.joinpath(*pure.parts),
            "INDEX owned link",
            reject_symlinks=True,
        )
        owned.add(rel_norm)
    return owned


def validate_output_and_cache_paths(
    output_dir: Path,
    target_kind: str,
    cache_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Validate output/cache paths against dangerous overlaps, symlinks, and non-snapshot targets."""
    out_abs = Path(os.path.abspath(output_dir))
    if out_abs.is_symlink():
        raise ValueError(f"Refusing symlinked output_dir: {out_abs}")
    out_resolved = out_abs.resolve(strict=False)
    protected = _protected_roots()
    if out_resolved in protected:
        raise ValueError(f"Refusing to use protected directory as output_dir: {out_resolved}")
    if (out_abs / "SKILL.md").exists() or (out_abs / ".git").exists():
        raise ValueError(f"Refusing to overwrite repository or skill root: {out_abs}")

    cache_abs: Path | None = None
    if cache_dir is not None:
        cache_abs = Path(os.path.abspath(cache_dir))
        if cache_abs.is_symlink():
            raise ValueError(f"Refusing symlinked cache_dir: {cache_abs}")
        cache_resolved = cache_abs.resolve(strict=False)
        if cache_resolved in protected:
            raise ValueError(f"Refusing to use protected directory as cache_dir: {cache_resolved}")
        if paths_overlap(out_abs, cache_abs) or paths_overlap(out_resolved, cache_resolved):
            raise ValueError(
                f"output_dir ({out_abs}) and cache_dir ({cache_abs}) must not overlap"
            )

    parse_owned_snapshot_files(out_abs, target_kind)
    return out_abs, cache_abs


def _format_inline_code(code_str: str) -> str:
    ticks = "`"
    while ticks in code_str:
        ticks += "`"
    pad = " " if (code_str.startswith("`") or code_str.endswith("`")) else ""
    return f"{ticks}{pad}{code_str}{pad}{ticks}"


def _escape_gfm_table_pipes(text: str) -> str:
    """Escape every unescaped pipe for GFM table cells (GFM requires \\| inside code spans too)."""
    return re.sub(r"(?<!\\)\|", r"\\|", text)


def _render_cell_markdown(
    cell: Tag, soup: BeautifulSoup, cell_h2t: html2text.HTML2Text
) -> str:
    cell_copy = copy.deepcopy(cell)
    cell_copy.name = "div"
    cell_copy.attrs.clear()

    code_tokens: list[str] = []
    for pre in list(cell_copy.find_all("pre")):
        raw_lines = [ln.strip() for ln in pre.get_text().splitlines() if ln.strip()]
        rendered = "<br>".join(_format_inline_code(ln) for ln in raw_lines)
        idx = len(code_tokens)
        code_tokens.append(rendered)
        p = soup.new_tag("p")
        p.string = f"@@CELLPRE{idx}@@"
        pre.replace_with(p)

    raw_md = cell_h2t.handle(str(cell_copy)).replace("\uf0c1", "")
    for idx, val in enumerate(code_tokens):
        raw_md = raw_md.replace(f"@@CELLPRE{idx}@@", val)
    lines = [ln.strip() for ln in raw_md.splitlines() if ln.strip()]
    joined = "<br>".join(lines)
    joined = re.sub(r"(?:<br>\s*){2,}", "<br>", joined)
    return _escape_gfm_table_pipes(joined).strip()


def render_table_to_gfm(table: Tag, soup: BeautifulSoup) -> tuple[list[str], str]:
    """Render an HTML table (with spans & multiline <pre> cells) to GFM while collecting all IDs."""
    collected_ids: list[str] = []
    if table.get("id"):
        collected_ids.append(table["id"])
    for el in table.find_all(id=True):
        eid = el.get("id", "")
        if eid and eid not in collected_ids:
            collected_ids.append(eid)

    cap_text = ""
    caption = table.find("caption", recursive=False)
    if caption:
        for hl in caption.find_all(class_="headerlink"):
            hl.decompose()
        cap_text = caption.get_text(" ", strip=True).replace("\uf0c1", "").strip()

    def expand_rows(trs: list[Tag]) -> tuple[list[list[Tag]], int]:
        grid: dict[tuple[int, int], Tag] = {}
        max_cols = 0
        for r_idx, tr in enumerate(trs):
            c_idx = 0
            for cell in tr.find_all(["th", "td"], recursive=False):
                while (r_idx, c_idx) in grid:
                    c_idx += 1
                try:
                    rs = max(1, int(cell.get("rowspan", 1) or 1))
                except ValueError:
                    rs = 1
                try:
                    cs = max(1, int(cell.get("colspan", 1) or 1))
                except ValueError:
                    cs = 1
                for dr in range(rs):
                    for dc in range(cs):
                        grid[(r_idx + dr, c_idx + dc)] = cell
                c_idx += cs
                max_cols = max(max_cols, c_idx)
        nrows = (max((r for r, _ in grid), default=-1) + 1) if grid else 0
        empty_td = soup.new_tag("td")
        rows = [
            [grid.get((r, c), empty_td) for c in range(max_cols)]
            for r in range(nrows)
        ]
        return rows, max_cols

    thead = table.find("thead", recursive=False)
    tbodies = table.find_all("tbody", recursive=False)
    tfoot = table.find("tfoot", recursive=False)
    head_trs = thead.find_all("tr", recursive=False) if thead else []
    body_trs: list[Tag] = []
    if tbodies:
        for tb in tbodies:
            body_trs.extend(tb.find_all("tr", recursive=False))
    elif not thead:
        body_trs = table.find_all("tr", recursive=False)
    if tfoot:
        body_trs.extend(tfoot.find_all("tr", recursive=False))

    cell_h2t = make_html2text()
    head_grid, head_cols = expand_rows(head_trs)
    body_grid, body_cols = expand_rows(body_trs)
    ncols = max(head_cols, body_cols)
    if ncols == 0:
        return collected_ids, f"**{cap_text}**" if cap_text else ""

    empty_td = soup.new_tag("td")
    for r in head_grid:
        while len(r) < ncols:
            r.append(empty_td)
    for r in body_grid:
        while len(r) < ncols:
            r.append(empty_td)

    if head_grid:
        header_cells: list[str] = []
        for c in range(ncols):
            parts: list[str] = []
            for r in range(len(head_grid)):
                txt = _render_cell_markdown(head_grid[r][c], soup, cell_h2t)
                if txt and (not parts or parts[-1] != txt):
                    parts.append(txt)
            header_cells.append(" / ".join(parts))
    elif body_grid:
        header_cells = [_render_cell_markdown(c, soup, cell_h2t) for c in body_grid[0]]
        body_grid = body_grid[1:]
    else:
        header_cells = [""] * ncols

    md_lines: list[str] = []
    if cap_text:
        md_lines.append(f"**{cap_text}**")
        md_lines.append("")
    md_lines.append("| " + " | ".join(header_cells) + " |")
    md_lines.append("| " + " | ".join("---" for _ in range(ncols)) + " |")
    for row in body_grid:
        rendered_row = [_render_cell_markdown(c, soup, cell_h2t) for c in row]
        md_lines.append("| " + " | ".join(rendered_row) + " |")
    return collected_ids, "\n".join(md_lines)


def replace_tables_with_tokens(
    root: Tag,
    soup: BeautifulSoup,
    table_blocks: list[str],
    emitted_ids: set[str] | None = None,
    token_to_id: list[str] | None = None,
) -> None:
    """Replace all HTML tables inside root with @@GFMTABLE{i}@@ sentinels and preserve all IDs."""
    for table in reversed(root.find_all("table")):
        t_ids, gfm_md = render_table_to_gfm(table, soup)
        if emitted_ids is not None and token_to_id is not None:
            for tid in t_ids:
                if tid and tid not in emitted_ids:
                    emitted_ids.add(tid)
                    a_idx = len(token_to_id)
                    token_to_id.append(tid)
                    p_anchor = soup.new_tag("p")
                    p_anchor.string = f"@@PTXANCHOR{a_idx}@@"
                    table.insert_before(p_anchor)
        t_idx = len(table_blocks)
        table_blocks.append(gfm_md)
        p_tbl = soup.new_tag("p")
        p_tbl.string = f"@@GFMTABLE{t_idx}@@"
        table.replace_with(p_tbl)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def atomic_publish_snapshot(
    staging_dir: Path,
    output_dir: Path,
    target_kind: str,
) -> None:
    """Publish staged snapshot files atomically with BaseException rollback and exact ownership."""
    output_dir = Path(os.path.abspath(output_dir))
    if output_dir.is_symlink():
        raise RuntimeError(f"Refusing to publish to symlinked output_dir: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    if not output_dir.exists():
        os.replace(staging_dir, output_dir)
        return

    old_owned = parse_owned_snapshot_files(output_dir, target_kind)
    new_owned = {
        p.relative_to(staging_dir).as_posix()
        for p in staging_dir.rglob("*")
        if p.is_file()
    }
    if "INDEX.md" not in new_owned:
        raise RuntimeError(f"Staging directory missing INDEX.md: {staging_dir}")

    # Refuse before modifying anything if any staged path traverses a symlink or collides with an unowned file/dir.
    for rel in sorted(new_owned):
        dst = ensure_contained_path(
            output_dir,
            output_dir.joinpath(*PurePosixPath(rel).parts),
            "staged publish target",
            reject_symlinks=True,
        )
        cur = dst
        while cur != output_dir:
            if cur.is_symlink():
                raise RuntimeError(f"Refusing to publish through symlink inside output_dir: {cur}")
            if cur != dst and cur.exists() and not cur.is_dir():
                raise RuntimeError(f"Refusing to overwrite non-directory parent path: {cur}")
            cur = cur.parent
        if (dst.exists() or dst.is_symlink()) and rel not in old_owned:
            raise RuntimeError(
                f"Refusing to overwrite unowned file in output_dir: {dst}"
            )
        if dst.is_dir():
            raise RuntimeError(f"Refusing to overwrite directory with file: {dst}")

    # Retain a complete backup generation via hardlinks before mutating output_dir.
    backup_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.prev-", dir=output_dir.parent)
    )
    existing_old_files: set[str] = set()
    for rel in sorted(old_owned):
        src = output_dir / rel
        if src.is_file() and not src.is_symlink():
            _link_or_copy(src, backup_dir / rel)
            existing_old_files.add(rel)

    placed_new: set[str] = set()
    created_dirs: list[Path] = []
    commit_succeeded = False
    rollback_succeeded = False
    try:
        for rel in sorted(new_owned - {"INDEX.md"}):
            dst = output_dir / rel
            parent = dst.parent
            missing_parents: list[Path] = []
            p_cur = parent
            while p_cur != output_dir and not p_cur.exists():
                missing_parents.append(p_cur)
                p_cur = p_cur.parent
            for mp in reversed(missing_parents):
                mp.mkdir(exist_ok=True)
                created_dirs.append(mp)
            placed_new.add(rel)
            os.replace(staging_dir / rel, dst)

        # Commit INDEX.md last so the ownership manifest always reflects live files.
        placed_new.add("INDEX.md")
        os.replace(staging_dir / "INDEX.md", output_dir / "INDEX.md")

        # Prune only obsolete files that were explicitly owned by the previous INDEX.md.
        obsolete = existing_old_files - new_owned
        candidate_empty_dirs: set[Path] = set()
        for rel in sorted(obsolete):
            obs_path = output_dir / rel
            if obs_path.is_file() and not obs_path.is_symlink():
                obs_path.unlink(missing_ok=True)
                p_cur = obs_path.parent
                while p_cur != output_dir:
                    candidate_empty_dirs.add(p_cur)
                    p_cur = p_cur.parent

        for d in sorted(candidate_empty_dirs, key=lambda p: len(p.parts), reverse=True):
            try:
                if d.is_dir() and not d.is_symlink() and not any(d.iterdir()):
                    d.rmdir()
            except OSError:
                pass

        commit_succeeded = True
    except BaseException:
        try:
            for rel in sorted(placed_new - existing_old_files):
                dst = output_dir / rel
                if dst.is_file() or dst.is_symlink():
                    dst.unlink(missing_ok=True)
            for rel in sorted(existing_old_files):
                bkp = backup_dir / rel
                dst = output_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if bkp.is_file():
                    os.replace(bkp, dst)
            for d in reversed(created_dirs):
                try:
                    if d.is_dir() and not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass
            rollback_succeeded = True
        except BaseException as rb_exc:
            print(
                f"CRITICAL: Rollback encountered an error ({rb_exc}); "
                f"previous snapshot preserved at {backup_dir}"
            )
        raise
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if commit_succeeded or rollback_succeeded:
            shutil.rmtree(backup_dir, ignore_errors=True)


class DocumentationScraper:
    """Base class for NVIDIA CUDA documentation scrapers."""

    def __init__(
        self,
        target_kind: str,
        base_url: str,
        output_dir: Path,
        cache_dir: Path | None = None,
        skip_download: bool = False,
        force: bool = False,
        workers: int = 12,
    ):
        self.target_kind = target_kind
        if target_kind == "ptx":
            out_resolved, _ = validate_output_and_cache_paths(output_dir, target_kind)
            cache_resolved = None
        else:
            raw_cache = (
                cache_dir
                if cache_dir is not None
                else (DEFAULT_CACHE_ROOT / f"{output_dir.name}-raw")
            )
            out_resolved, cache_resolved = validate_output_and_cache_paths(
                output_dir, target_kind, raw_cache
            )
        self.base_url = base_url
        self.output_dir = out_resolved
        self.cache_dir = cache_resolved or (DEFAULT_CACHE_ROOT / f"{output_dir.name}-raw").resolve(
            strict=False
        )
        self.skip_download = skip_download
        self.force = force
        self.workers = max(1, workers)
        self.h2t = make_html2text()

    def _new_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        return session

    def fetch_page(
        self, url: str, session: requests.Session | None = None
    ) -> BeautifulSoup | None:
        """Fetch and parse a webpage."""
        own_session = session is None
        sess = session or self._new_session()
        try:
            response = sess.get(url, timeout=45)
            response.raise_for_status()
            return BeautifulSoup(response.content, "html.parser")
        except Exception as exc:
            print(f"Error fetching {url}: {exc}")
            return None
        finally:
            if own_session:
                sess.close()

    def sanitize_filename(self, name: str, section_num: str = "") -> str:
        """Convert title to a safe, deterministic filename stem."""
        name = re.sub(r"^\d+(\.\d+)*\.?\s*", "", name)
        name = re.sub(r"#.*$", "", name)
        name = re.sub(r"\.html?$", "", name)
        name = re.sub(r"[^\w\s\-_.]", "", name)
        name = re.sub(r"\s+", "-", name)
        name = name.lower().strip("-.")
        if section_num:
            name = f"{section_num}-{name}" if name else section_num
        stem = name if name else "index"
        return validate_safe_token(stem, "filename stem")

    def extract_main_content(self, soup: BeautifulSoup) -> Tag:
        """Extract main documentation content from a Doxygen/Sphinx page."""
        content = soup.find("div", class_="contents")
        if not content:
            content = (
                soup.find("div", attrs={"role": "main"})
                or soup.find("section", attrs={"role": "main"})
                or soup.find("div", id="doc-content")
                or soup.find("body")
            )
        if not isinstance(content, Tag):
            raise ValueError("Could not find main content")

        for nav in content.find_all(
            ["div", "ul", "nav", "footer"],
            class_=["header", "headertitle", "navigate", "breadcrumb", "footer"],
        ):
            nav.decompose()

        for footer_tag in content.find_all("footer"):
            footer_tag.decompose()

        for unwanted in content.find_all(
            class_=["headerlink", "viewcode-link", "navigation", "related"]
        ):
            unwanted.decompose()

        for elem in content.find_all(
            ["div"],
            id=["top", "titlearea", "projectlogo", "projectname", "projectbrief"],
        ):
            elem.decompose()

        for textblock in content.find_all("div", class_="textblock"):
            links = textblock.find_all("a", href=True)
            if len(links) > 10:
                html_links = [
                    link for link in links if link.get("href", "").endswith(".html")
                ]
                if len(html_links) > 10:
                    textblock.decompose()

        return content


class APIScraper(DocumentationScraper):
    """Scraper for CUDA Runtime and Driver API documentation."""

    STRUCT_UNION_HREF_RE = re.compile(
        r"(?:^|/)((?:struct|union)[A-Za-z0-9_]+\.html)(?:#.*)?$", re.IGNORECASE
    )

    def __init__(
        self,
        api_type: str,
        output_dir: Path,
        cache_dir: Path | None = None,
        skip_download: bool = False,
        force: bool = False,
        workers: int = 12,
    ):
        base_urls = {
            "runtime": "https://docs.nvidia.com/cuda/cuda-runtime-api/",
            "driver": "https://docs.nvidia.com/cuda/cuda-driver-api/",
        }
        self.api_type = api_type
        self.detected_version = ""
        super().__init__(
            api_type,
            base_urls[api_type],
            output_dir,
            cache_dir=cache_dir,
            skip_download=skip_download,
            force=force,
            workers=workers,
        )

    def _extract_page_version(self, soup: BeautifulSoup | None) -> str:
        if not soup:
            return ""
        title_tag = soup.find("title")
        if title_tag:
            title_text = title_tag.get_text(" ", strip=True)
            api_label = "Runtime" if self.api_type == "runtime" else "Driver"
            m = re.search(
                rf"CUDA\s+(?:{api_label}\s+API|Toolkit(?:\s+Documentation)?)\s+(?:[-—]\s*)?v?(\d+\.\d+)",
                title_text,
                re.IGNORECASE,
            )
            if m:
                return m.group(1)
        return ""

    def _record_or_verify_version(self, soup: BeautifulSoup | None, url: str) -> None:
        page_ver = self._extract_page_version(soup)
        if not page_ver:
            raise RuntimeError(
                f"Missing CUDA Toolkit version in page title while scraping {url}"
            )
        if not self.detected_version:
            self.detected_version = page_ver
        elif page_ver != self.detected_version:
            raise RuntimeError(
                f"CUDA version mismatch while scraping {url}: "
                f"page reports {page_ver}, expected {self.detected_version}"
            )

    def _version_cache_dir(self, version: str) -> Path:
        if not VERSION_RE.fullmatch(version or ""):
            raise RuntimeError(f"Invalid CUDA Toolkit version token: {version!r}")
        subdir = validate_safe_token(f"{self.api_type}-{version}", "cache_subdir")
        return ensure_contained_path(
            self.cache_dir,
            self.cache_dir / subdir,
            "version_cache_dir",
            reject_symlinks=True,
        )

    def _latest_manifest_path(self) -> Path:
        return ensure_contained_path(
            self.cache_dir,
            self.cache_dir / f"{self.api_type}-latest-manifest.json",
            "latest_manifest",
        )

    def _validate_manifest_dict(
        self, manifest: dict, version_cache_dir: Path, source_desc: str
    ) -> None:
        if manifest.get("api_type") != self.api_type:
            raise RuntimeError(
                f"Manifest api_type mismatch in {source_desc}: "
                f"expected {self.api_type!r}, got {manifest.get('api_type')!r}"
            )
        ver = manifest.get("version", "")
        if not VERSION_RE.fullmatch(str(ver)):
            raise RuntimeError(f"Invalid manifest version in {source_desc}: {ver!r}")

        expected_subdir = f"{self.api_type}-{ver}"
        cache_subdir = validate_safe_token(
            manifest.get("cache_subdir", ""), "cache_subdir"
        )
        if cache_subdir != expected_subdir:
            raise RuntimeError(
                f"Manifest cache_subdir {cache_subdir!r} does not match expected {expected_subdir!r}"
            )

        modules = manifest.get("modules") or []
        structures = manifest.get("structures") or []
        if not modules or not structures:
            raise RuntimeError(
                f"Manifest in {source_desc} is incomplete "
                f"(modules={len(modules)}, structures={len(structures)})"
            )

        if version_cache_dir.is_symlink():
            raise RuntimeError(f"Symlinked cache directory refused: {version_cache_dir}")
        for kind, entries in (("modules", modules), ("data-structures", structures)):
            kind_dir = ensure_contained_path(
                version_cache_dir,
                version_cache_dir / kind,
                "cache kind directory",
                reject_symlinks=True,
            )
            for entry in entries:
                stem = validate_safe_token(entry.get("stem", ""), "manifest stem")
                fname = entry.get("filename", "")
                if fname.lower() in EXCLUDED_STRUCT_INDEX_FILES:
                    raise RuntimeError(
                        f"Manifest in {source_desc} erroneously contains index page {fname!r}"
                    )
                cached_md = ensure_contained_path(
                    kind_dir,
                    kind_dir / f"{stem}.md",
                    "cached markdown file",
                    reject_symlinks=True,
                )
                if not cached_md.is_file() or cached_md.stat().st_size == 0:
                    raise RuntimeError(
                        f"Missing or empty cached file for manifest entry: {cached_md}"
                    )

    def _load_validated_manifest(self) -> tuple[Path, dict]:
        latest_path = self._latest_manifest_path()
        direct_path = self.cache_dir / "manifest.json"
        if latest_path.is_file():
            manifest_path = latest_path
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            version_cache_dir = self._version_cache_dir(str(manifest.get("version", "")))
        elif direct_path.is_file():
            manifest_path = direct_path
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ver = str(manifest.get("version", ""))
            if not VERSION_RE.fullmatch(ver) or self.cache_dir.name != f"{self.api_type}-{ver}":
                raise RuntimeError(
                    f"Direct cache directory {self.cache_dir} does not match manifest version {ver!r}"
                )
            version_cache_dir = self.cache_dir
        else:
            raise RuntimeError(
                f"Cannot run --skip-download: no cache manifest found in {self.cache_dir}"
            )

        self._validate_manifest_dict(manifest, version_cache_dir, str(manifest_path))
        return version_cache_dir, manifest

    def _fetch_index_url(self, rel_or_abs: str) -> tuple[int, str, BeautifulSoup | None]:
        """Fetch an index page, distinguishing 404 (absent optional index) from network/server errors."""
        target_url = urljoin(self.base_url, rel_or_abs)
        session = self._new_session()
        try:
            resp = session.get(target_url, timeout=30)
            if resp.status_code == 404:
                return 404, target_url, None
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "html.parser")
            self._record_or_verify_version(soup, target_url)
            return 200, target_url, soup
        except Exception as exc:
            raise RuntimeError(f"Failed fetching index {target_url}: {exc}") from exc
        finally:
            session.close()

    def _collect_struct_union_links(
        self,
        soup: BeautifulSoup,
        page_url: str,
        seen: set[str],
        structures: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        newly_found: list[dict[str, str]] = []
        for link in soup.find_all("a", href=True):
            raw_href = link.get("href", "")
            if raw_href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            href_no_frag = raw_href.split("#")[0]
            m = self.STRUCT_UNION_HREF_RE.search(href_no_frag)
            if not m:
                continue
            fname = m.group(1)
            if fname.lower() in EXCLUDED_STRUCT_INDEX_FILES or fname in seen:
                continue
            title = link.get_text(" ", strip=True).replace("\uf0c1", "").strip()
            if not title:
                title = Path(fname).stem
            seen.add(fname)
            entry = {
                "url": urljoin(page_url, href_no_frag),
                "filename": fname,
                "stem": self.sanitize_filename(fname),
                "title": title,
            }
            structures.append(entry)
            newly_found.append(entry)
        return newly_found

    def discover_pages(self) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Discover all module, struct, and union pages without counting index pages as types."""
        subdir = f"cuda_{self.api_type}_api"
        status, mod_index_url, mod_soup = self._fetch_index_url(f"{subdir}/apis.html")
        using_sphinx_subdir = status == 200 and mod_soup is not None
        if not using_sphinx_subdir:
            status, mod_index_url, mod_soup = self._fetch_index_url("modules.html")
        if not mod_soup:
            return [], []

        pattern = (
            r"(?:^|/)group__CUDA__.*\.html$"
            if self.api_type == "driver"
            else r"(?:^|/)group__CUDART.*\.html$"
        )
        modules: list[dict[str, str]] = []
        seen_modules: set[str] = set()
        for link in mod_soup.find_all("a", href=re.compile(pattern, re.IGNORECASE)):
            href = link.get("href", "").split("#")[0]
            fname = Path(href).name
            title = link.get_text(" ", strip=True).replace("\uf0c1", "").strip()
            if href and title and fname not in seen_modules:
                seen_modules.add(fname)
                modules.append(
                    {
                        "url": urljoin(mod_index_url, href),
                        "filename": fname,
                        "stem": self.sanitize_filename(fname),
                        "title": title,
                    }
                )
        print(f"Discovered {len(modules)} module pages from {mod_index_url}")

        structures: list[dict[str, str]] = []
        seen_structures: set[str] = set()
        discovered_from: list[str] = []

        if using_sphinx_subdir:
            # In Sphinx layout, both structs.html and unions.html are required indices.
            for required_rel in (f"{subdir}/structs.html", f"{subdir}/unions.html"):
                st_code, idx_url, idx_soup = self._fetch_index_url(required_rel)
                if st_code != 200 or idx_soup is None:
                    raise RuntimeError(
                        f"Missing required {self.api_type} structure/union index: {idx_url}"
                    )
                discovered_from.append(idx_url)
                self._collect_struct_union_links(
                    idx_soup, idx_url, seen_structures, structures
                )
        else:
            st_code, idx_url, idx_soup = self._fetch_index_url("annotated.html")
            if st_code == 200 and idx_soup is not None:
                discovered_from.append(idx_url)
                self._collect_struct_union_links(
                    idx_soup, idx_url, seen_structures, structures
                )

        self._collect_struct_union_links(
            mod_soup, mod_index_url, seen_structures, structures
        )

        print(
            f"Discovered {len(structures)} data structure/union pages from "
            f"{', '.join(discovered_from) or 'index'}"
        )
        return modules, structures

    def convert_api_soup_to_markdown(
        self,
        soup: BeautifulSoup,
        page_url: str,
        converter: html2text.HTML2Text | None = None,
    ) -> tuple[str, str]:
        """Clean API DOM safely (preserving external links, notes, C arrays, and enum commas)."""
        content = self.extract_main_content(soup)

        first_h1 = content.find("h1")
        extracted_title = ""
        if first_h1 is not None:
            for hl in first_h1.find_all(class_="headerlink"):
                hl.decompose()
            extracted_title = first_h1.get_text(" ", strip=True).replace("\uf0c1", "").strip()
            first_h1.decompose()

        for toc in list(content.find_all("div", class_="dl-as-table")):
            prev = toc.find_previous_sibling()
            if (
                isinstance(prev, Tag)
                and prev.name == "p"
                and "rubric-h2" in (prev.get("class") or [])
            ):
                prev.decompose()
            toc.decompose()

        for strong in list(content.find_all(["strong", "b", "p"])):
            if strong.get_text(" ", strip=True) == "See also:":
                parent = strong if strong.name == "p" else strong.parent
                if isinstance(parent, Tag) and parent.name == "p":
                    parent_has_ext = any(
                        a.get("href", "").startswith(("http://", "https://"))
                        for a in parent.find_all("a")
                    )
                    if parent_has_ext:
                        continue
                    nxt = parent.find_next_sibling()
                    nxt_has_ext = isinstance(nxt, Tag) and any(
                        a.get("href", "").startswith(("http://", "https://"))
                        for a in nxt.find_all("a")
                    )
                    if nxt_has_ext:
                        continue
                    if isinstance(nxt, Tag) and nxt.name == "p" and len(nxt.find_all("a")) >= 1:
                        nxt.decompose()
                    parent.decompose()

        for img in list(content.find_all("img")):
            src = img.get("src")
            if src and src.endswith("NVIDIA-LogoBlack.svg"):
                img.decompose()
                continue
            if src and not src.startswith(("http://", "https://")):
                img["src"] = urljoin(page_url, src)

        # Unwrap internal relative/fragment Doxygen/Sphinx type links (so C array declarators like
        # `char pad[8 - sizeof(cudaLaunchAttributeID)]` remain valid C), while preserving genuine
        # external http(s):// reference links.
        for link in list(content.find_all("a")):
            href = link.get("href", "")
            if href.startswith(("http://", "https://")):
                continue
            link.unwrap()

        table_blocks: list[str] = []
        replace_tables_with_tokens(content, soup, table_blocks)

        h2t = converter or self.h2t
        markdown = h2t.handle(str(content))
        markdown = re.sub(
            r"@@GFMTABLE(\d+)@@",
            lambda m: table_blocks[int(m.group(1))],
            markdown,
        )
        markdown = self._clean_api_markdown_text(markdown)
        return extracted_title, markdown

    def _clean_api_markdown_text(self, markdown: str) -> str:
        """Non-destructive cleanup of rendered API Markdown."""
        lines = markdown.split("\n")
        cleaned_lines: list[str] = []
        in_nav = False
        found_header = False

        footer_markers = (
            "NVIDIA-LogoBlack.svg",
            "Privacy Policy",
            "Copyright ©",
        )

        for line in lines:
            if any(marker in line for marker in footer_markers):
                break
            if (
                "NVIDIA" in line
                and "Toolkit Documentation" in line
                and not found_header
            ):
                in_nav = True
                continue
            if line.startswith("#") or "Public Members" in line:
                in_nav = False
                found_header = True
            if not in_nav:
                cleaned_lines.append(line)

        content = "\n".join(cleaned_lines)
        content = content.replace("\u200b", "").replace("\uf0c1", "")
        content = re.sub(r" \[inherited\]", "", content)
        return normalize_markdown_whitespace(content).rstrip("\n")

    def scrape_page(
        self,
        page_info: dict[str, str],
        staged_md_path: Path,
        existing_md_path: Path | None,
    ) -> tuple[bool, list[tuple[str, str, str]]]:
        """Scrape or reuse a validated cached API page into cache_stage_dir."""
        staged_meta_path = staged_md_path.with_suffix(".meta.json")
        if (
            not self.force
            and existing_md_path is not None
            and existing_md_path.is_file()
            and existing_md_path.stat().st_size > 0
        ):
            existing_meta_path = existing_md_path.with_suffix(".meta.json")
            if existing_meta_path.is_file():
                try:
                    meta = json.loads(existing_meta_path.read_text(encoding="utf-8"))
                    if (
                        meta.get("version") == self.detected_version
                        and meta.get("url") == page_info["url"]
                        and isinstance(meta.get("extra_refs"), list)
                    ):
                        staged_md_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(existing_md_path, staged_md_path)
                        shutil.copy2(existing_meta_path, staged_meta_path)
                        refs = [
                            (str(r[0]), str(r[1]), str(r[2]))
                            for r in meta["extra_refs"]
                            if isinstance(r, list) and len(r) == 3
                        ]
                        return True, refs
                except Exception:
                    staged_md_path.unlink(missing_ok=True)
                    staged_meta_path.unlink(missing_ok=True)

        session = self._new_session()
        converter = make_html2text()
        try:
            soup = self.fetch_page(page_info["url"], session=session)
            if not soup:
                return False, []
            self._record_or_verify_version(soup, page_info["url"])

            extra_refs: list[tuple[str, str, str]] = []
            for link in soup.find_all("a", href=True):
                raw_href = link.get("href", "")
                if raw_href.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                href_no_frag = raw_href.split("#")[0]
                m = self.STRUCT_UNION_HREF_RE.search(href_no_frag)
                if m:
                    fname = m.group(1)
                    if fname.lower() in EXCLUDED_STRUCT_INDEX_FILES:
                        continue
                    lbl = link.get_text(" ", strip=True).replace("\uf0c1", "").strip()
                    extra_refs.append((fname, urljoin(page_info["url"], href_no_frag), lbl))

            extracted_title, markdown = self.convert_api_soup_to_markdown(
                soup, page_info["url"], converter=converter
            )
            display_title = extracted_title or page_info["title"]
            header = (
                f"# {display_title}\n\n"
                f"**Source:** [{page_info['filename']}]({page_info['url']})\n\n"
                "---\n\n"
            )

            staged_md_path.parent.mkdir(parents=True, exist_ok=True)
            full_md = normalize_markdown_whitespace(header + markdown)
            staged_md_path.write_text(full_md, encoding="utf-8")
            meta_payload = {
                "version": self.detected_version,
                "url": page_info["url"],
                "filename": page_info["filename"],
                "stem": page_info["stem"],
                "extra_refs": [list(r) for r in extra_refs],
            }
            staged_meta_path.write_text(
                json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8"
            )
            return True, extra_refs
        except Exception as exc:
            print(f"  Error scraping {page_info['url']}: {exc}")
            return False, []
        finally:
            session.close()

    def clean_markdown_file(self, file_path: Path) -> tuple[str, int, int]:
        """Normalize a cached Markdown file while preserving its Source header and C code."""
        raw = file_path.read_text(encoding="utf-8")
        original_size = len(raw)

        parts = raw.split("\n---\n", 1)
        if len(parts) == 2:
            header_part, body_part = parts
            cleaned_body = self._clean_api_markdown_text(body_part)
            final = normalize_markdown_whitespace(
                header_part.strip() + "\n\n" + cleaned_body
            )
        else:
            final = normalize_markdown_whitespace(self._clean_api_markdown_text(raw))

        return final, original_size, len(final)

    def _download_batch(
        self,
        items: list[dict[str, str]],
        staged_kind_dir: Path,
        existing_kind_dir: Path | None,
        label: str,
    ) -> list[tuple[str, str, str]]:
        staged_kind_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        for item in items:
            stem = validate_safe_token(item["stem"], "page stem")
            staged_md = ensure_contained_path(
                staged_kind_dir, staged_kind_dir / f"{stem}.md", "staged cache file"
            )
            existing_md = (
                ensure_contained_path(
                    existing_kind_dir, existing_kind_dir / f"{stem}.md", "existing cache file"
                )
                if existing_kind_dir is not None
                else None
            )
            tasks.append((item, staged_md, existing_md))

        failed: list[str] = []
        extra_refs: list[tuple[str, str, str]] = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            submitted = [
                (item, pool.submit(self.scrape_page, item, staged_md, existing_md))
                for item, staged_md, existing_md in tasks
            ]
            # Collect in deterministic input order so manifests are worker-schedule invariant.
            for item, future in submitted:
                ok, refs = future.result()
                if ok:
                    extra_refs.extend(refs)
                else:
                    failed.append(item["url"])
        ok_count = len(tasks) - len(failed)
        print(f"  Downloaded {ok_count}/{len(tasks)} {label} pages")
        if failed:
            sample = ", ".join(failed[:5])
            raise RuntimeError(
                f"Aborting {self.api_type} publish: {len(failed)} {label} page(s) failed ({sample})"
            )
        return extra_refs

    def _commit_staged_cache(
        self, cache_stage_dir: Path, version_cache_dir: Path, manifest_json: str
    ) -> None:
        """Atomically swap staged cache generation into version_cache_dir without losing prior cache."""
        (cache_stage_dir / "manifest.json").write_text(manifest_json, encoding="utf-8")
        backup_holder: Path | None = None
        backup_cache: Path | None = None
        commit_ok = False
        rollback_ok = False
        try:
            if version_cache_dir.exists():
                backup_holder = Path(
                    tempfile.mkdtemp(
                        prefix=f".{version_cache_dir.name}.prev-", dir=self.cache_dir
                    )
                )
                # Use an initially absent child path so backup_cache.exists() is True if and only if
                # os.replace(version_cache_dir, backup_cache) actually completed.
                backup_cache = backup_holder / "snapshot"
                os.replace(version_cache_dir, backup_cache)
            os.replace(cache_stage_dir, version_cache_dir)

            latest_tmp = self._latest_manifest_path().with_suffix(".json.tmp")
            latest_tmp.write_text(manifest_json, encoding="utf-8")
            os.replace(latest_tmp, self._latest_manifest_path())
            commit_ok = True
        except BaseException:
            try:
                if backup_cache is not None and backup_cache.exists():
                    if version_cache_dir.exists() or version_cache_dir.is_symlink():
                        if version_cache_dir.is_dir() and not version_cache_dir.is_symlink():
                            shutil.rmtree(version_cache_dir)
                        else:
                            version_cache_dir.unlink(missing_ok=True)
                    os.replace(backup_cache, version_cache_dir)
                rollback_ok = True
            except BaseException as rb_exc:
                print(
                    f"CRITICAL: Cache rollback failed ({rb_exc}); "
                    f"previous cache preserved at {backup_cache}"
                )
            raise
        finally:
            shutil.rmtree(cache_stage_dir, ignore_errors=True)
            if (commit_ok or rollback_ok) and backup_holder is not None:
                shutil.rmtree(backup_holder, ignore_errors=True)

    def run(self) -> None:
        print("=" * 70)
        print(f"CUDA {self.api_type.title()} API Documentation Scraper")
        print("=" * 70)

        if self.skip_download:
            version_cache_dir, manifest = self._load_validated_manifest()
            self.detected_version = manifest.get("version", "")
            modules = manifest["modules"]
            structures = manifest["structures"]
        else:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            modules, structures = self.discover_pages()
            if not modules or not structures:
                raise RuntimeError(
                    f"Failed to discover complete {self.api_type} API index "
                    f"(modules={len(modules)}, structures={len(structures)})"
                )
            if not VERSION_RE.fullmatch(self.detected_version):
                raise RuntimeError(
                    f"Failed to detect valid CUDA Toolkit version for {self.api_type} API"
                )

            version_cache_dir = self._version_cache_dir(self.detected_version)
            existing_cache_dir = version_cache_dir if version_cache_dir.is_dir() else None
            cache_stage_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{version_cache_dir.name}.stage-", dir=self.cache_dir
                )
            )
            try:
                print(
                    f"Total discovered pages (CUDA {self.detected_version}): "
                    f"{len(modules) + len(structures)} "
                    f"(modules: {len(modules)}, structures/unions: {len(structures)})"
                )
                mod_refs = self._download_batch(
                    modules,
                    cache_stage_dir / "modules",
                    existing_cache_dir / "modules" if existing_cache_dir else None,
                    "module",
                )
                struct_refs = self._download_batch(
                    structures,
                    cache_stage_dir / "data-structures",
                    existing_cache_dir / "data-structures" if existing_cache_dir else None,
                    "data-structure",
                )

                # Transitively follow struct/union chains (module -> union -> nested struct/union)
                # across both cold and warm runs until no undiscovered types remain.
                seen_struct_fnames = {entry["filename"] for entry in structures}
                pending_refs = list(mod_refs + struct_refs)
                while pending_refs:
                    frontier: list[dict[str, str]] = []
                    for fname, full_url, lbl in pending_refs:
                        if (
                            fname.lower() in EXCLUDED_STRUCT_INDEX_FILES
                            or fname in seen_struct_fnames
                        ):
                            continue
                        seen_struct_fnames.add(fname)
                        frontier.append(
                            {
                                "url": full_url,
                                "filename": fname,
                                "stem": self.sanitize_filename(fname),
                                "title": lbl or Path(fname).stem,
                            }
                        )
                    if not frontier:
                        break
                    frontier.sort(key=lambda e: e["filename"].lower())
                    print(
                        f"  Discovered {len(frontier)} cross-referenced struct/union page(s)"
                    )
                    pending_refs = self._download_batch(
                        frontier,
                        cache_stage_dir / "data-structures",
                        existing_cache_dir / "data-structures" if existing_cache_dir else None,
                        "cross-referenced data-structure",
                    )
                    structures.extend(frontier)

                manifest = {
                    "api_type": self.api_type,
                    "version": self.detected_version,
                    "base_url": self.base_url,
                    "cache_subdir": version_cache_dir.name,
                    "modules": modules,
                    "structures": structures,
                }
                self._validate_manifest_dict(
                    manifest, cache_stage_dir, "staged cache manifest"
                )
                # Publish output from cache_stage_dir BEFORE promoting the cache generation so a
                # publication failure (e.g. unowned-file collision) leaves the active cache aligned
                # with the published snapshot.
                self._publish_api_snapshot(cache_stage_dir, modules, structures)
                manifest_json = json.dumps(manifest, indent=2) + "\n"
                self._commit_staged_cache(
                    cache_stage_dir, version_cache_dir, manifest_json
                )
                self._load_validated_manifest()
                return
            except BaseException:
                shutil.rmtree(cache_stage_dir, ignore_errors=True)
                raise

        self._publish_api_snapshot(version_cache_dir, modules, structures)

    def _publish_api_snapshot(
        self,
        version_cache_dir: Path,
        modules: list[dict[str, str]],
        structures: list[dict[str, str]],
    ) -> None:
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{self.output_dir.name}.staging-",
                dir=self.output_dir.parent,
            )
        )
        try:
            out_modules_dir = staging_dir / "modules"
            out_structures_dir = staging_dir / "data-structures"
            out_modules_dir.mkdir(parents=True, exist_ok=True)
            out_structures_dir.mkdir(parents=True, exist_ok=True)

            total_original = 0
            total_new = 0
            files_cleaned = 0

            seen_mod_stems: set[str] = set()
            for entry in modules:
                stem = validate_safe_token(entry["stem"], "module stem")
                if stem in seen_mod_stems:
                    continue
                seen_mod_stems.add(stem)
                md_file = ensure_contained_path(
                    version_cache_dir / "modules",
                    version_cache_dir / "modules" / f"{stem}.md",
                    "cached module file",
                )
                out_md = ensure_contained_path(
                    out_modules_dir, out_modules_dir / f"{stem}.md", "staged module file"
                )
                content, orig_size, new_size = self.clean_markdown_file(md_file)
                out_md.write_text(content, encoding="utf-8")
                total_original += orig_size
                total_new += new_size
                files_cleaned += 1

            seen_struct_stems: set[str] = set()
            for entry in structures:
                stem = validate_safe_token(entry["stem"], "structure stem")
                if stem in seen_struct_stems:
                    continue
                seen_struct_stems.add(stem)
                md_file = ensure_contained_path(
                    version_cache_dir / "data-structures",
                    version_cache_dir / "data-structures" / f"{stem}.md",
                    "cached structure file",
                )
                out_md = ensure_contained_path(
                    out_structures_dir,
                    out_structures_dir / f"{stem}.md",
                    "staged structure file",
                )
                content, orig_size, new_size = self.clean_markdown_file(md_file)
                out_md.write_text(content, encoding="utf-8")
                total_original += orig_size
                total_new += new_size
                files_cleaned += 1

            index_path = self._create_index(
                staging_dir, out_modules_dir, out_structures_dir
            )
            self._validate_api_staging(
                staging_dir, index_path, len(seen_mod_stems), len(seen_struct_stems)
            )

            reduction = (
                (total_original - total_new) / total_original * 100
                if total_original > 0
                else 0
            )
            print(
                f"  Prepared {files_cleaned} files: "
                f"{total_original:,} -> {total_new:,} bytes ({reduction:.1f}% reduction)"
            )
            atomic_publish_snapshot(staging_dir, self.output_dir, self.api_type)
            print(f"Output: {self.output_dir} ({total_new / 1024 / 1024:.2f} MB)")
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def _validate_api_staging(
        self,
        staging_dir: Path,
        index_path: Path,
        expected_modules: int,
        expected_structures: int,
    ) -> None:
        mod_files = list((staging_dir / "modules").glob("*.md"))
        struct_files = list((staging_dir / "data-structures").glob("*.md"))
        if len(mod_files) != expected_modules or len(struct_files) != expected_structures:
            raise RuntimeError(
                f"Staged file count mismatch: modules {len(mod_files)}/{expected_modules}, "
                f"structures {len(struct_files)}/{expected_structures}"
            )
        for f in [index_path, *mod_files, *struct_files]:
            if not f.is_file() or f.stat().st_size == 0:
                raise RuntimeError(f"Empty or missing staged output file: {f}")
        for _, raw in iter_markdown_links(index_path.read_text(encoding="utf-8")):
            parsed = urlsplit(raw)
            if not parsed.scheme and not parsed.netloc and parsed.path:
                target = ensure_contained_path(
                    staging_dir, index_path.parent / unquote(parsed.path), "INDEX link"
                )
                if not target.is_file():
                    raise RuntimeError(f"Broken staged INDEX link: {raw}")

    def _create_index(
        self, root_dir: Path, modules_dir: Path, structures_dir: Path
    ) -> Path:
        modules = sorted(
            [
                {"title": f.stem.replace("-", " ").title(), "filename": f.name}
                for f in modules_dir.glob("*.md")
            ],
            key=lambda x: x["title"],
        )
        structures = sorted(
            [
                {"title": f.stem.replace("-", " ").title(), "filename": f.name}
                for f in structures_dir.glob("*.md")
            ],
            key=lambda x: x["title"],
        )

        ver = f" {self.detected_version}" if self.detected_version else ""
        lines = [
            f"# CUDA {self.api_type.title()} API{ver} Documentation Index",
            "",
            f"**Modules:** {len(modules)}",
            f"**Data structures:** {len(structures)}",
            "",
            "## Modules",
            "",
            *[f"- [{m['title']}](modules/{m['filename']})" for m in modules],
            "",
            "## Data Structures",
            "",
            *[f"- [{s['title']}](data-structures/{s['filename']})" for s in structures],
        ]
        index_path = root_dir / "INDEX.md"
        index_path.write_text(
            normalize_markdown_whitespace("\n".join(lines)), encoding="utf-8"
        )
        return index_path


class PTXScraper(DocumentationScraper):
    """Scraper for PTX ISA single-page documentation."""

    REQUIRED_TOP_CHAPTERS = {str(i) for i in range(1, 15)}
    MIN_FULL_SECTION_COUNT = 400

    def __init__(self, output_dir: Path, *, require_complete_spec: bool = True):
        self.detected_version = ""
        self.require_complete_spec = require_complete_spec
        super().__init__(
            "ptx",
            "https://docs.nvidia.com/cuda/parallel-thread-execution/",
            output_dir,
        )

    def run(self) -> None:
        print("=" * 70)
        print("PTX ISA Documentation Scraper")
        print("=" * 70)

        print(f"Fetching: {self.base_url}index.html")
        soup = self.fetch_page(f"{self.base_url}index.html")
        if not soup:
            raise RuntimeError("Failed to fetch PTX ISA documentation")

        self._build_and_publish_from_soup(soup)

    def _verify_ptx_completeness(self, sections: list[dict]) -> None:
        if not VERSION_RE.fullmatch(self.detected_version):
            raise RuntimeError(
                f"Refusing to publish PTX snapshot with unrecognized version: {self.detected_version!r}"
            )
        if not self.require_complete_spec:
            return
        top_chapters = {
            s["section_num"] for s in sections if s["level"] == 0 and s["section_num"]
        }
        missing_chapters = sorted(
            self.REQUIRED_TOP_CHAPTERS - top_chapters, key=int
        )
        if missing_chapters:
            raise RuntimeError(
                f"Incomplete PTX ISA document: missing top-level chapter(s) {', '.join(missing_chapters)}"
            )
        has_notices = any(
            s["level"] == 0 and "notice" in s["title"].lower() for s in sections
        )
        if not has_notices or len(sections) < self.MIN_FULL_SECTION_COUNT:
            raise RuntimeError(
                f"Incomplete PTX ISA document: {len(sections)} sections (has_notices={has_notices})"
            )

    def _build_and_publish_from_soup(self, soup: BeautifulSoup) -> None:
        title_tag = soup.find("title")
        if title_tag:
            m = re.search(r"PTX ISA\s+(\d+\.\d+)", title_tag.get_text(" ", strip=True))
            if m:
                self.detected_version = m.group(1)

        sections, all_article_ids = self._extract_sections(soup)
        if not sections:
            raise RuntimeError("Extracted 0 sections from PTX ISA page")
        self._verify_ptx_completeness(sections)
        print(
            f"Found {len(sections)} sections (PTX ISA {self.detected_version})"
        )

        # Pass 1: assign deterministic relative output paths and collect every source HTML ID per section.
        current_chapter_rel = Path(".")
        chapters_index: list[tuple[str, list[tuple[str, str]]]] = []
        current_entries: list[tuple[str, str]] | None = None
        used_rel_paths: set[str] = set()
        id_to_rel_path: dict[str, str] = {}
        expected_ids_by_rel: dict[str, set[str]] = {}

        for section in sections:
            if section["level"] == 0:
                chapter_name = self.sanitize_filename(
                    section["title"], section["section_num"]
                )
                current_chapter_rel = Path(chapter_name)
                heading_label = (
                    f"{section['section_num']}. {section['title']}"
                    if section["section_num"]
                    else section["title"]
                )
                current_entries = []
                chapters_index.append((heading_label, current_entries))

            stem = self.sanitize_filename(section["title"], section["section_num"])
            candidate_rel = (current_chapter_rel / f"{stem}.md").as_posix()
            suffix = 2
            while candidate_rel in used_rel_paths:
                candidate_rel = (current_chapter_rel / f"{stem}-{suffix}.md").as_posix()
                suffix += 1
            used_rel_paths.add(candidate_rel)
            section["rel_path"] = candidate_rel

            section_source_ids: set[str] = set()
            for anchor_id in section["anchors"]:
                if anchor_id:
                    section_source_ids.add(anchor_id)
                    id_to_rel_path.setdefault(anchor_id, candidate_rel)

            for element in section["content"]:
                # Ignore IDs only on headerlink anchors that are decomposed before conversion.
                elem_id = element.get("id", "")
                if elem_id and "headerlink" not in (element.get("class") or []):
                    section_source_ids.add(elem_id)
                    id_to_rel_path.setdefault(elem_id, candidate_rel)
                for desc in element.find_all(id=True):
                    if any(
                        cls in (desc.get("class") or [])
                        for cls in ("headerlink", "viewcode-link", "navigation", "related")
                    ):
                        continue
                    did = desc.get("id", "")
                    if did:
                        section_source_ids.add(did)
                        id_to_rel_path.setdefault(did, candidate_rel)

            expected_ids_by_rel[candidate_rel] = section_source_ids

            display_title = (
                f"{section['section_num']}. {section['title']}"
                if section["section_num"]
                else section["title"]
            )
            if current_entries is None:
                current_entries = []
                chapters_index.append(("Overview", current_entries))
            current_entries.append((display_title, candidate_rel))

        # Pass 2: stage sections, validate every source ID + local/cross-file fragment, then publish.
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{self.output_dir.name}.staging-",
                dir=self.output_dir.parent,
            )
        )
        try:
            expected_files: list[Path] = []
            for section in sections:
                saved = self._save_section(
                    section, staging_dir, soup, id_to_rel_path
                )
                expected_files.append(saved)

            index_path = self._create_index(staging_dir, chapters_index)
            expected_files.append(index_path)

            self._validate_ptx_staging(
                staging_dir, expected_files, expected_ids_by_rel, all_article_ids
            )
            atomic_publish_snapshot(staging_dir, self.output_dir, "ptx")
            print(f"Complete! PTX ISA saved to: {self.output_dir}")
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def _extract_sections(self, soup: BeautifulSoup) -> tuple[list[dict], set[str]]:
        content = None
        for selector in (
            {"role": "main"},
            {"class": "document"},
            {"class": "body"},
            {"itemprop": "articleBody"},
        ):
            content = soup.find("div", selector) or soup.find("section", selector)
            if content:
                break

        if not isinstance(content, Tag):
            return [], set()

        # Collect ALL non-navigation HTML element IDs directly from the article root BEFORE
        # splitting into sections (zero discards!) so any omitted ID fails validation.
        all_article_ids: set[str] = set()
        if content.get("id"):
            all_article_ids.add(content["id"])
        for el in content.find_all(id=True):
            if any(
                cls in (el.get("class") or [])
                for cls in ("headerlink", "viewcode-link", "navigation", "related")
            ):
                continue
            eid = el.get("id", "")
            if eid:
                all_article_ids.add(eid)

        sections: list[dict] = []
        headings = content.find_all(["h1", "h2", "h3", "h4"])

        for heading in headings:
            for link in heading.find_all("a", class_="headerlink"):
                link.decompose()
            heading_text = (
                heading.get_text(" ", strip=True)
                .replace("\uf0c1", "")
                .rstrip("¶#")
                .strip()
            )
            if not heading_text:
                continue

            section_match = re.match(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$", heading_text)
            section_num = section_match.group(1) if section_match else ""
            title = section_match.group(2).strip() if section_match else heading_text

            anchors: list[str] = []
            if heading.get("id"):
                anchors.append(heading["id"])
            # Attach IDs from any enclosing wrapper (<section>, <div id="...">, etc.) up to content
            # for which this heading is the container's first section heading, plus preceding siblings.
            anc = heading.parent
            while isinstance(anc, Tag):
                if anc.find(["h1", "h2", "h3", "h4"]) is heading:
                    anc_id = anc.get("id", "")
                    if anc_id and anc_id not in anchors:
                        anchors.append(anc_id)
                if anc is heading.parent and anc.name in {"section", "div"}:
                    for prev in heading.previous_siblings:
                        if isinstance(prev, Tag):
                            if prev.get("id") and prev["id"] not in anchors:
                                anchors.append(prev["id"])
                            for prev_desc in prev.find_all(id=True):
                                pid = prev_desc.get("id", "")
                                if pid and pid not in anchors:
                                    anchors.append(pid)
                if anc is content:
                    break
                anc = anc.parent

            level = int(heading.name[1]) - 1

            content_elements: list[Tag] = []
            current = heading.next_sibling
            while current:
                if isinstance(current, Tag) and current.name in {"h1", "h2", "h3", "h4"}:
                    if int(current.name[1]) - 1 <= level:
                        break
                    # Deeper direct sibling heading starts a child section; skip to next sibling
                    # only after that child section's own elements, or break if flat headings.
                    break
                if isinstance(current, Tag):
                    nested_headings = current.find_all(["h1", "h2", "h3", "h4"])
                    if current.name in {"section", "div"} and nested_headings:
                        min_nested_level = min(int(nh.name[1]) - 1 for nh in nested_headings)
                        if min_nested_level <= level:
                            break
                        # Skip child <section> container while continuing to capture any trailing
                        # parent paragraphs/tables/notes that follow the child <section>!
                        current = current.next_sibling
                        continue
                    content_elements.append(current)
                current = current.next_sibling

            sections.append(
                {
                    "title": title,
                    "section_num": section_num,
                    "level": level,
                    "anchors": anchors,
                    "content": content_elements,
                }
            )

        return sections, all_article_ids

    def _inject_anchor_tokens(
        self,
        element: Tag,
        soup: BeautifulSoup,
        token_to_id: list[str],
        emitted_ids: set[str],
    ) -> list[str]:
        """Inject ASCII-only tokens for remaining HTML IDs inside element (after table conversion)."""
        prepend_ids: list[str] = []
        elem_id = element.get("id", "")
        if elem_id and elem_id not in emitted_ids:
            emitted_ids.add(elem_id)
            prepend_ids.append(elem_id)

        for desc in list(element.find_all(id=True)):
            did = desc.get("id", "")
            if not did or did in emitted_ids:
                continue
            emitted_ids.add(did)
            idx = len(token_to_id)
            token_to_id.append(did)
            token_str = f"@@PTXANCHOR{idx}@@"

            if desc.name in BLOCK_ANCHOR_TAGS:
                p = soup.new_tag("p")
                p.string = token_str
                desc.insert_before(p)
            else:
                desc.insert(0, f"{token_str} ")

        return prepend_ids

    def _rewrite_section_links(
        self,
        element: Tag,
        current_rel_path: str,
        staging_dir: Path,
        id_to_rel_path: dict[str, str],
    ) -> None:
        current_dir = (staging_dir / current_rel_path).parent
        for link in list(element.find_all("a", href=True)):
            href = link.get("href", "").strip()
            self_match = PTX_SELF_URL_RE.match(href)
            if self_match:
                frag = unquote(self_match.group(1))
                target_rel = id_to_rel_path.get(frag)
                if target_rel is None:
                    # Keep broken fragment intact so _validate_ptx_staging fails closed rather than
                    # silently unwrapping a link to omitted content.
                    link["href"] = f"#{frag}"
                elif target_rel == current_rel_path:
                    link["href"] = f"#{frag}"
                else:
                    rel_file = Path(
                        os.path.relpath(staging_dir / target_rel, current_dir)
                    ).as_posix()
                    link["href"] = f"{rel_file}#{frag}"
            elif href and not href.startswith(("http://", "https://", "mailto:", "#")):
                link["href"] = urljoin(f"{self.base_url}index.html", href)

        for img in element.find_all("img"):
            src = img.get("src", "")
            if src and not src.startswith(("http://", "https://")):
                img["src"] = urljoin(f"{self.base_url}index.html", src)

    def _save_section(
        self,
        section: dict,
        staging_dir: Path,
        soup: BeautifulSoup,
        id_to_rel_path: dict[str, str],
    ) -> Path:
        rel_path = section["rel_path"]
        output_file = ensure_contained_path(
            staging_dir, staging_dir / rel_path, "staged PTX file"
        )
        output_file.parent.mkdir(parents=True, exist_ok=True)

        emitted_ids: set[str] = set()
        top_anchors: list[str] = []
        for aid in section["anchors"]:
            if aid and aid not in emitted_ids:
                emitted_ids.add(aid)
                top_anchors.append(f'<a id="{aid}"></a>')

        level_prefix = "#" * (section["level"] + 1)
        title_with_num = (
            f"{section['section_num']}. {section['title']}"
            if section["section_num"]
            else section["title"]
        )

        markdown_parts: list[str] = []
        if top_anchors:
            markdown_parts.append("\n".join(top_anchors))
        markdown_parts.append(f"{level_prefix} {title_with_num}")

        token_to_id: list[str] = []
        table_blocks: list[str] = []
        for raw_element in section["content"]:
            element = copy.deepcopy(raw_element)
            for class_name in ("headerlink", "viewcode-link", "navigation", "related"):
                for unwanted in element.find_all(class_=class_name):
                    unwanted.decompose()

            self._rewrite_section_links(
                element, rel_path, staging_dir, id_to_rel_path
            )
            wrapper = soup.new_tag("div")
            wrapper.append(element)
            replace_tables_with_tokens(
                wrapper,
                soup,
                table_blocks,
                emitted_ids=emitted_ids,
                token_to_id=token_to_id,
            )
            prepended = self._inject_anchor_tokens(
                wrapper, soup, token_to_id, emitted_ids
            )
            if prepended:
                markdown_parts.append(
                    "\n".join(f'<a id="{aid}"></a>' for aid in prepended)
                )

            md = self.h2t.handle(str(wrapper))
            md = re.sub(
                r"@@GFMTABLE(\d+)@@",
                lambda m: table_blocks[int(m.group(1))],
                md,
            )
            md = re.sub(
                r"@@PTXANCHOR(\d+)@@",
                lambda m: f'<a id="{token_to_id[int(m.group(1))]}"></a>',
                md,
            )
            md = re.sub(
                r"!\[(.*?)\]\(_images/(.*?)\)",
                r"![\1](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/\2)",
                md,
            )
            if md.strip():
                markdown_parts.append(md)

        markdown = normalize_markdown_whitespace(
            "\n\n".join(markdown_parts).replace("\uf0c1", "")
        )
        output_file.write_text(markdown, encoding="utf-8")
        return output_file

    def _create_index(
        self,
        root_dir: Path,
        chapters_index: list[tuple[str, list[tuple[str, str]]]],
    ) -> Path:
        ver = f" {self.detected_version}" if self.detected_version else ""
        lines = [
            f"# PTX ISA{ver} Local Reference Index",
            "",
            f"Offline Markdown snapshot of the NVIDIA PTX ISA{ver} specification.",
            "",
        ]
        for chapter_title, entries in chapters_index:
            lines.append(f"## {chapter_title}")
            lines.append("")
            for title, rel_path in entries:
                lines.append(f"- [{title}]({rel_path})")
            lines.append("")
        index_path = root_dir / "INDEX.md"
        index_path.write_text(
            normalize_markdown_whitespace("\n".join(lines)), encoding="utf-8"
        )
        return index_path

    def _validate_ptx_staging(
        self,
        staging_dir: Path,
        expected_files: list[Path],
        expected_ids_by_rel: dict[str, set[str]],
        all_article_ids: set[str],
    ) -> None:
        staging_res = staging_dir.resolve()
        anchors_by_file: dict[Path, set[str]] = {}
        all_emitted_ids: set[str] = set()
        errors: list[str] = []

        for path in expected_files:
            resolved = path.resolve()
            if not resolved.is_file() or resolved.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty staged PTX file: {resolved}")
            text = resolved.read_text(encoding="utf-8")
            emitted = set(ANCHOR_DEF_RE.findall(text))
            anchors_by_file[resolved] = emitted
            all_emitted_ids.update(emitted)

            rel_key = resolved.relative_to(staging_res).as_posix()
            if rel_key in expected_ids_by_rel:
                lost_ids = expected_ids_by_rel[rel_key] - emitted
                if lost_ids:
                    sample = ", ".join(sorted(lost_ids)[:5])
                    errors.append(
                        f"{rel_key}: lost {len(lost_ids)} source HTML id(s) during conversion ({sample})"
                    )

        omitted_article_ids = all_article_ids - all_emitted_ids
        if omitted_article_ids:
            sample = ", ".join(sorted(omitted_article_ids)[:5])
            errors.append(
                f"article DOM: omitted {len(omitted_article_ids)} source HTML id(s) across section split ({sample})"
            )

        for path in expected_files:
            resolved = path.resolve()
            text = resolved.read_text(encoding="utf-8")
            for is_img, raw in iter_markdown_links(text):
                if is_img:
                    continue
                if not raw.startswith("#") and PTX_SELF_URL_RE.match(raw):
                    errors.append(
                        f"{resolved.relative_to(staging_res)}: unrewritten self-document link {raw}"
                    )
                    continue
                parsed = urlsplit(raw)
                if parsed.scheme or parsed.netloc:
                    continue
                frag = unquote(parsed.fragment)
                if not parsed.path:
                    if frag and frag not in anchors_by_file[resolved]:
                        errors.append(
                            f"{resolved.relative_to(staging_res)}: missing local fragment #{frag}"
                        )
                    continue
                target_file = (resolved.parent / unquote(parsed.path)).resolve()
                if target_file not in anchors_by_file:
                    errors.append(
                        f"{resolved.relative_to(staging_res)}: broken relative link {raw}"
                    )
                elif frag and frag not in anchors_by_file[target_file]:
                    errors.append(
                        f"{resolved.relative_to(staging_res)}: missing cross-file fragment {raw}"
                    )

        if errors:
            preview = "\n  ".join(errors[:10])
            raise RuntimeError(
                f"PTX snapshot validation failed ({len(errors)} error(s)):\n  {preview}"
            )


def default_output_dir(api_type: str) -> Path:
    api_name = "ptx" if api_type == "ptx" else f"cuda-{api_type}"
    return DEFAULT_REFERENCES_DIR / f"{api_name}-docs"


def build_execution_plan(args: argparse.Namespace) -> list[tuple[str, Path, Path | None]]:
    """Validate CLI flag combinations and cross-target output/cache overlaps upfront."""
    if args.api_type == "all" and args.output_dir is not None:
        raise ValueError("--output-dir cannot be combined with api_type='all'")
    if args.skip_download and args.api_type in ("ptx", "all"):
        raise ValueError(
            "--skip-download is only supported for 'runtime' or 'driver' (not 'ptx' or 'all')"
        )

    targets = ["ptx", "runtime", "driver"] if args.api_type == "all" else [args.api_type]
    plan: list[tuple[str, Path, Path | None]] = []
    for target in targets:
        raw_out = args.output_dir or default_output_dir(target)
        if target == "ptx":
            out_res, _ = validate_output_and_cache_paths(raw_out, "ptx")
            plan.append((target, out_res, None))
        else:
            raw_cache = (
                (args.cache_dir / f"{raw_out.name}-raw")
                if args.cache_dir is not None and args.api_type == "all"
                else (
                    args.cache_dir
                    if args.cache_dir is not None
                    else (DEFAULT_CACHE_ROOT / f"{raw_out.name}-raw")
                )
            )
            out_res, cache_res = validate_output_and_cache_paths(
                raw_out, target, raw_cache
            )
            plan.append((target, out_res, cache_res))

    # Cross-check every target output_dir and cache_dir pair so one target's cache or output
    # never sits inside another target's output or cache directory.
    labeled_paths: list[tuple[str, Path]] = []
    for target, out_res, cache_res in plan:
        labeled_paths.append((f"{target} output_dir", out_res))
        if cache_res is not None:
            labeled_paths.append((f"{target} cache_dir", cache_res))

    for i in range(len(labeled_paths)):
        lbl_a, path_a = labeled_paths[i]
        for j in range(i + 1, len(labeled_paths)):
            lbl_b, path_b = labeled_paths[j]
            if paths_overlap(path_a, path_b):
                raise ValueError(
                    f"Conflicting paths across targets: {lbl_a} ({path_a}) overlaps {lbl_b} ({path_b})"
                )

    return plan


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape NVIDIA PTX ISA, CUDA Runtime API, and CUDA Driver API docs to Markdown."
    )
    parser.add_argument(
        "api_type",
        choices=["ptx", "runtime", "driver", "all"],
        help="Documentation target to scrape ('all' runs ptx, runtime, and driver).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (only valid when scraping a single api_type).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Optional directory for raw intermediate Runtime/Driver Markdown cache.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download and re-clean existing validated cached files ('runtime' or 'driver' only).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download of target pages into a new staged cache generation.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Concurrent download workers for Runtime/Driver API pages (default: 12).",
    )

    args = parser.parse_args()
    try:
        plan = build_execution_plan(args)
    except ValueError as exc:
        parser.error(str(exc))
        return

    for target, out_dir, cache_dir in plan:
        if target == "ptx":
            PTXScraper(out_dir).run()
        else:
            APIScraper(
                target,
                out_dir,
                cache_dir=cache_dir,
                skip_download=args.skip_download,
                force=args.force,
                workers=args.workers,
            ).run()


if __name__ == "__main__":
    main()
