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
  and keeps raw HTML->Markdown intermediate caches under `$TMPDIR/cuda-docs-scrape-cache`
  (or `--cache-dir`) so raw cache folders do not pollute `skills/`.
- Supports `all` (`ptx`, `runtime`, `driver`) and parallel page downloads (`--workers`).
- Strips Sphinx `headerlink` markers before title/filename extraction, discovers all
  Driver/Runtime `struct` and `union` pages, prunes stale files on clean scrapes,
  detects live PTX ISA / CUDA Toolkit versions from page titles, and generates a
  link-verified `ptx-docs/INDEX.md` compatible with `scripts/skill_layout.py check skills`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import urljoin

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


class DocumentationScraper:
    """Base class for NVIDIA CUDA documentation scrapers."""

    def __init__(
        self,
        base_url: str,
        output_dir: Path,
        cache_dir: Path | None = None,
        skip_download: bool = False,
        force: bool = False,
        workers: int = 12,
    ):
        self.base_url = base_url
        self.output_dir = output_dir
        self.cache_dir = cache_dir or (DEFAULT_CACHE_ROOT / f"{output_dir.name}-raw")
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
        return name if name else "index"

    def extract_main_content(self, soup: BeautifulSoup) -> BeautifulSoup:
        """Extract main documentation content from a Doxygen/Sphinx page."""
        content = soup.find("div", class_="contents")
        if not content:
            content = (
                soup.find("div", attrs={"role": "main"})
                or soup.find("section", attrs={"role": "main"})
                or soup.find("div", id="doc-content")
                or soup.find("body")
            )
        if not content:
            raise ValueError("Could not find main content")

        for nav in content.find_all(
            ["div", "ul", "nav"],
            class_=["header", "headertitle", "navigate", "breadcrumb"],
        ):
            nav.decompose()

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

    def convert_to_markdown(
        self,
        soup: BeautifulSoup,
        page_url: str,
        converter: html2text.HTML2Text | None = None,
    ) -> str:
        """Convert HTML soup to cleaned Markdown."""
        content = self.extract_main_content(soup)

        for img in content.find_all("img"):
            src = img.get("src")
            if src and not src.startswith(("http://", "https://")):
                img["src"] = urljoin(page_url, src)

        for link in content.find_all("a"):
            href = link.get("href")
            if href and not href.startswith(("http://", "https://", "#", "mailto:")):
                link["href"] = urljoin(page_url, href)

        h2t = converter or self.h2t
        markdown = h2t.handle(str(content))
        markdown = self._clean_navigation_markdown(markdown)
        markdown = re.sub(r"\n{4,}", "\n\n\n", markdown)
        return markdown.strip()

    def _clean_navigation_markdown(self, markdown: str) -> str:
        """Remove Doxygen navigation cruft from Markdown."""
        lines = markdown.split("\n")
        cleaned_lines = []
        in_nav = False
        found_header = False

        for line in lines:
            if (
                "NVIDIA" in line
                and "Toolkit Documentation" in line
                and not found_header
            ):
                in_nav = True
                continue

            if line.startswith("###") or (
                line.startswith("##") and "Public Members" in line
            ):
                in_nav = False
                found_header = True

            if not in_nav:
                cleaned_lines.append(line)

        return "\n".join(cleaned_lines)


class APIScraper(DocumentationScraper):
    """Scraper for CUDA Runtime and Driver API documentation."""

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
            base_urls[api_type],
            output_dir,
            cache_dir=cache_dir,
            skip_download=skip_download,
            force=force,
            workers=workers,
        )

    def _detect_version(self, soup: BeautifulSoup | None) -> None:
        if not soup or self.detected_version:
            return
        title_tag = soup.find("title")
        if title_tag:
            m = re.search(r"(\d+\.\d+)", title_tag.get_text(" ", strip=True))
            if m:
                self.detected_version = m.group(1)

    def discover_pages(self) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Discover module and data structure pages."""
        if self.skip_download:
            modules_dir = self.cache_dir / "modules"
            structures_dir = self.cache_dir / "data-structures"
            modules = (
                [{"filename": f.stem} for f in sorted(modules_dir.glob("*.md"))]
                if modules_dir.exists()
                else []
            )
            structures = (
                [{"filename": f.stem} for f in sorted(structures_dir.glob("*.md"))]
                if structures_dir.exists()
                else []
            )
            return modules, structures

        return self._discover_modules(), self._discover_structures()

    def _fetch_first_available(
        self, candidates: list[str]
    ) -> tuple[str, BeautifulSoup | None]:
        for rel in candidates:
            target_url = urljoin(self.base_url, rel)
            session = self._new_session()
            try:
                resp = session.get(target_url, timeout=30)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.content, "html.parser")
                    self._detect_version(soup)
                    return target_url, soup
            except Exception:
                pass
            finally:
                session.close()
        return "", None

    def _discover_modules(self) -> list[dict[str, str]]:
        subdir = f"cuda_{self.api_type}_api"
        index_url, soup = self._fetch_first_available(
            [f"{subdir}/apis.html", "modules.html"]
        )
        if not soup:
            return []

        pattern = (
            r"(?:^|/)group__CUDA__.*\.html$"
            if self.api_type == "driver"
            else r"(?:^|/)group__CUDART.*\.html$"
        )
        modules = []
        seen = set()
        for link in soup.find_all("a", href=re.compile(pattern, re.IGNORECASE)):
            href = link.get("href", "").split("#")[0]
            fname = Path(href).name
            title = link.get_text(" ", strip=True).replace("\uf0c1", "").strip()
            if href and title and fname not in seen:
                seen.add(fname)
                modules.append(
                    {
                        "url": urljoin(index_url, href),
                        "filename": fname,
                        "title": title,
                    }
                )
        print(f"Discovered {len(modules)} module pages from {index_url}")
        return modules

    def _discover_structures(self) -> list[dict[str, str]]:
        subdir = f"cuda_{self.api_type}_api"
        index_url, soup = self._fetch_first_available(
            [f"{subdir}/structs.html", "annotated.html"]
        )
        if not soup:
            return []

        pattern = r"(?:^|/)(struct|union).*\.html$"
        structures = []
        seen = set()
        for link in soup.find_all("a", href=re.compile(pattern, re.IGNORECASE)):
            href = link.get("href", "").split("#")[0]
            fname = Path(href).name
            title = link.get_text(" ", strip=True).replace("\uf0c1", "").strip()
            if href and title and fname not in seen:
                seen.add(fname)
                structures.append(
                    {
                        "url": urljoin(index_url, href),
                        "filename": fname,
                        "title": title,
                    }
                )
        print(f"Discovered {len(structures)} data structure pages from {index_url}")
        return structures

    def scrape_page(self, page_info: dict[str, str], output_path: Path) -> bool:
        """Scrape and save a single page."""
        if output_path.exists() and not self.force:
            return True

        session = self._new_session()
        converter = make_html2text()
        try:
            soup = self.fetch_page(page_info["url"], session=session)
            if not soup:
                return False

            markdown = self.convert_to_markdown(
                soup, page_info["url"], converter=converter
            )
            header = f"# {page_info['title']}\n\n"
            header += f"**Source:** [{page_info['filename']}]({page_info['url']})\n\n"
            header += "---\n\n"

            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(header + markdown, encoding="utf-8")
            return True
        except Exception as exc:
            print(f"  Error scraping {page_info['url']}: {exc}")
            return False
        finally:
            session.close()

    def clean_markdown_file(self, file_path: Path) -> tuple[str, int, int]:
        """Clean a cached Markdown file, returning (content, original_size, new_size)."""
        content = file_path.read_text(encoding="utf-8")
        original_size = len(content)

        content = self._remove_toc(content)
        content = re.sub(r"(### Functions\s*\n){2,}", "### Functions\n\n", content)

        footer_markers = [
            "![](https://docs.nvidia.com/cuda/common/formatting/NVIDIA-LogoBlack.svg)",
            "[Privacy Policy]",
            "Copyright ©",
        ]
        lines = content.split("\n")
        for i, line in enumerate(lines):
            if any(marker in line for marker in footer_markers):
                content = "\n".join(lines[:i])
                break

        content = content.replace("\n---\n", "\n")
        content = content.replace("\u200b", "").replace("\uf0c1", "")
        content = re.sub(r" \[inherited\]", "", content)
        content = re.sub(r"\[([^\]]+)\]\(#[^\)]+\)", r"\1", content)
        content = self._remove_see_also(content)

        boilerplate = [
            "Note that this function may also return error codes from previous, asynchronous launches.\n\n",
            "Note that this function may also return error codes from previous, asynchronous launches.",
        ]
        for text in boilerplate:
            content = content.replace(text, "")

        content = re.sub(r"\[([^\]]+)\]\(https://[^)]+\)", r"\1", content)
        content = re.sub(r"\[\]\(https://[^)]+\)", "", content)
        content = re.sub(r"\nNote:\n\n", "\n", content)
        content = re.sub(r",(\s*)$", r"\1", content, flags=re.MULTILINE)
        content = re.sub(r"\n{4,}", "\n\n\n", content)
        content = "\n".join(line.rstrip() for line in content.split("\n")).strip() + "\n"

        return content, original_size, len(content)

    def _remove_toc(self, content: str) -> str:
        lines = content.split("\n")
        cleaned_lines = []
        in_toc = False
        seen_functions_header = False

        for line in lines:
            if (
                ") [" in line
                and "](#" in line
                and any(x in line for x in ["](https://", "CUresult", "CUdeviceptr"])
            ):
                in_toc = True
                continue

            if line.strip() == "### Functions":
                if seen_functions_header:
                    in_toc = False
                else:
                    seen_functions_header = True

            if not in_toc:
                cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    def _remove_see_also(self, content: str) -> str:
        lines = content.split("\n")
        cleaned_lines = []
        in_see_also = False

        for line in lines:
            if line.strip() == "**See also:**":
                in_see_also = True
                continue

            if in_see_also:
                if (
                    line.startswith("#")
                    or line.startswith("[CUresult]")
                    or line.startswith("[void]")
                ):
                    in_see_also = False
                    cleaned_lines.append(line)
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    def _download_batch(self, items: list[dict[str, str]], target_dir: Path, label: str) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        tasks = [
            (item, target_dir / (self.sanitize_filename(item["filename"]) + ".md"))
            for item in items
        ]
        ok_count = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self.scrape_page, item, path): item for item, path in tasks}
            for future in as_completed(futures):
                if future.result():
                    ok_count += 1
        print(f"  Downloaded {ok_count}/{len(tasks)} {label} pages")

    def run(self) -> None:
        print("=" * 70)
        print(f"CUDA {self.api_type.title()} API Documentation Scraper")
        print("=" * 70)

        if self.force and self.cache_dir.exists() and not self.skip_download:
            shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        modules, structures = self.discover_pages()
        if not self.skip_download and not modules and not structures:
            raise RuntimeError(f"Failed to discover any {self.api_type} API pages")

        if not self.skip_download:
            print(
                f"Total pages: {len(modules) + len(structures)} "
                f"(modules: {len(modules)}, structures: {len(structures)})"
            )
            self._download_batch(modules, self.cache_dir / "modules", "module")
            self._download_batch(
                structures, self.cache_dir / "data-structures", "data-structure"
            )

        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        out_modules_dir = self.output_dir / "modules"
        out_structures_dir = self.output_dir / "data-structures"
        out_modules_dir.mkdir(parents=True, exist_ok=True)
        out_structures_dir.mkdir(parents=True, exist_ok=True)

        total_original = 0
        total_new = 0
        files_cleaned = 0

        for md_file in sorted((self.cache_dir / "modules").glob("*.md")):
            content, orig_size, new_size = self.clean_markdown_file(md_file)
            (out_modules_dir / md_file.name).write_text(content, encoding="utf-8")
            total_original += orig_size
            total_new += new_size
            files_cleaned += 1

        for md_file in sorted((self.cache_dir / "data-structures").glob("*.md")):
            content, orig_size, new_size = self.clean_markdown_file(md_file)
            (out_structures_dir / md_file.name).write_text(content, encoding="utf-8")
            total_original += orig_size
            total_new += new_size
            files_cleaned += 1

        reduction = (
            (total_original - total_new) / total_original * 100
            if total_original > 0
            else 0
        )
        print(
            f"  Cleaned {files_cleaned} files: "
            f"{total_original:,} -> {total_new:,} bytes ({reduction:.1f}% reduction)"
        )

        self._create_index(out_modules_dir, out_structures_dir)
        print(f"Output: {self.output_dir} ({total_new / 1024 / 1024:.2f} MB)")

    def _create_index(self, modules_dir: Path, structures_dir: Path) -> None:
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
        content = f"# CUDA {self.api_type.title()} API{ver} Documentation Index\n\n"
        content += f"**Modules:** {len(modules)}  \n"
        content += f"**Data structures:** {len(structures)}  \n\n"

        content += "## Modules\n\n"
        for module in modules:
            content += f"- [{module['title']}](modules/{module['filename']})\n"

        content += "\n## Data Structures\n\n"
        for struct in structures:
            content += f"- [{struct['title']}](data-structures/{struct['filename']})\n"

        index_path = self.output_dir / "INDEX.md"
        index_path.write_text(content, encoding="utf-8")
        print(f"  Created: {index_path}")


class PTXScraper(DocumentationScraper):
    """Scraper for PTX ISA single-page documentation."""

    def __init__(self, output_dir: Path):
        self.detected_version = ""
        super().__init__(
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

        title_tag = soup.find("title")
        if title_tag:
            m = re.search(r"PTX ISA\s+(\d+\.\d+)", title_tag.get_text(" ", strip=True))
            if m:
                self.detected_version = m.group(1)

        sections = self._extract_sections(soup)
        if not sections:
            raise RuntimeError("Extracted 0 sections from PTX ISA page")
        print(f"Found {len(sections)} sections (PTX ISA {self.detected_version or 'latest'})")

        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        current_chapter_dir = self.output_dir
        chapters_index: list[tuple[str, list[tuple[str, str]]]] = []
        current_entries: list[tuple[str, str]] | None = None
        used_paths: set[Path] = set()

        for section in sections:
            if "notice" in section["title"].lower() and section["level"] == 0:
                continue

            if section["level"] == 0:
                chapter_name = self.sanitize_filename(
                    section["title"], section["section_num"]
                )
                current_chapter_dir = self.output_dir / chapter_name
                current_chapter_dir.mkdir(parents=True, exist_ok=True)
                heading_label = (
                    f"{section['section_num']}. {section['title']}"
                    if section["section_num"]
                    else section["title"]
                )
                current_entries = []
                chapters_index.append((heading_label, current_entries))

            saved_path = self._save_section(section, current_chapter_dir, used_paths)
            rel_path = saved_path.relative_to(self.output_dir).as_posix()
            display_title = (
                f"{section['section_num']}. {section['title']}"
                if section["section_num"]
                else section["title"]
            )
            if current_entries is None:
                current_entries = []
                chapters_index.append(("Overview", current_entries))
            current_entries.append((display_title, rel_path))

        self._create_index(chapters_index)
        print(f"Complete! PTX ISA saved to: {self.output_dir}")

    def _extract_sections(self, soup: BeautifulSoup) -> list[dict]:
        content = None
        for selector in [
            {"role": "main"},
            {"class": "document"},
            {"class": "body"},
            {"itemprop": "articleBody"},
        ]:
            content = soup.find("div", selector) or soup.find("section", selector)
            if content:
                break

        if not content:
            return []

        sections = []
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

            anchor_id = heading.get("id", "") or (
                heading.parent.get("id", "")
                if isinstance(heading.parent, Tag) and heading.parent.name == "section"
                else ""
            )
            level = int(heading.name[1]) - 1

            content_elements = []
            current = heading.next_sibling
            while current:
                if isinstance(current, Tag) and current.name in {"h1", "h2", "h3", "h4"}:
                    if int(current.name[1]) - 1 <= level:
                        break
                if isinstance(current, Tag):
                    if current.name in {"section", "div"} and current.find(
                        ["h1", "h2", "h3", "h4"]
                    ):
                        break
                    content_elements.append(current)
                current = current.next_sibling

            sections.append(
                {
                    "title": title,
                    "section_num": section_num,
                    "level": level,
                    "anchor": anchor_id,
                    "content": content_elements,
                }
            )

        return sections

    def _save_section(
        self, section: dict, parent_dir: Path, used_paths: set[Path]
    ) -> Path:
        stem = self.sanitize_filename(section["title"], section["section_num"])
        output_file = parent_dir / f"{stem}.md"
        suffix = 2
        while output_file in used_paths:
            output_file = parent_dir / f"{stem}-{suffix}.md"
            suffix += 1
        used_paths.add(output_file)

        level_prefix = "#" * (section["level"] + 1)
        title_with_num = (
            f"{section['section_num']}. {section['title']}"
            if section["section_num"]
            else section["title"]
        )
        markdown_parts = [f"{level_prefix} {title_with_num}\n"]

        for element in section["content"]:
            for class_name in ["headerlink", "viewcode-link", "navigation", "related"]:
                for unwanted in element.find_all(class_=class_name):
                    unwanted.decompose()

            md = self.h2t.handle(str(element))
            md = re.sub(
                r"!\[(.*?)\]\(_images/(.*?)\)",
                r"![\1](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/\2)",
                md,
            )
            if md:
                markdown_parts.append(md)

        markdown = "\n\n".join(markdown_parts).replace("\uf0c1", "")
        markdown = re.sub(r"\n{4,}", "\n\n\n", markdown).strip() + "\n"
        output_file.write_text(markdown, encoding="utf-8")
        return output_file

    def _create_index(
        self, chapters_index: list[tuple[str, list[tuple[str, str]]]]
    ) -> None:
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
        index_path = self.output_dir / "INDEX.md"
        index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        print(f"  Created: {index_path}")


def default_output_dir(api_type: str) -> Path:
    api_name = "ptx" if api_type == "ptx" else f"cuda-{api_type}"
    return DEFAULT_REFERENCES_DIR / f"{api_name}-docs"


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
        help="Skip download and re-clean existing cached files (runtime/driver only).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if cached raw files exist.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Concurrent download workers for Runtime/Driver API pages (default: 12).",
    )

    args = parser.parse_args()
    if args.api_type == "all" and args.output_dir is not None:
        parser.error("--output-dir cannot be combined with api_type='all'")

    targets = ["ptx", "runtime", "driver"] if args.api_type == "all" else [args.api_type]
    for target in targets:
        out_dir = args.output_dir or default_output_dir(target)
        if target == "ptx":
            PTXScraper(out_dir).run()
        else:
            cache_dir = (
                (args.cache_dir / f"{out_dir.name}-raw")
                if args.cache_dir is not None and args.api_type == "all"
                else args.cache_dir
            )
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
