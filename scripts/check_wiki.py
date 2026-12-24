"""Validate the local LLM wiki structure.

Usage: python scripts/check_wiki.py [--vault llm-wiki]
Exit code 0 when clean, 1 when any structural issue is found.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SPECIAL_PAGES = {"index.md", "log.md", "SCHEMA.md"}
REQUIRED_FRONTMATTER = ("title", "type", "updated", "sources")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
LOG_ENTRY_RE = re.compile(r"^## \[(\d{4}-\d{2}-\d{2})\] (ingest|query|lint) \| .+$")


@dataclass
class Page:
    path: Path
    body: str
    meta: dict[str, object] = field(default_factory=dict)
    links: list[Path] = field(default_factory=list)


def split_frontmatter(text: str) -> tuple[dict[str, object], str] | None:
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end == -1:
        return None
    raw = text[4:end]
    body = text[end + 5 :]
    meta: dict[str, object] = {}
    current_list_key: str | None = None
    for line in raw.splitlines():
        if line.startswith("  - ") and current_list_key is not None:
            value = line[4:].strip()
            cast = meta[current_list_key]
            assert isinstance(cast, list)
            cast.append(value)
            continue
        current_list_key = None
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value == "":
            meta[key] = []
            current_list_key = key
        else:
            meta[key] = value.strip("\"'")
    return meta, body


def extract_links(body: str) -> list[str]:
    targets: list[str] = []
    for match in LINK_RE.finditer(body):
        target = match.group(1).strip().split(" ")[0]
        if target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        targets.append(target.split("#", 1)[0])
    return targets


def load_pages(wiki_dir: Path, errors: list[str]) -> list[Page]:
    pages: list[Page] = []
    for path in sorted(wiki_dir.rglob("*.md")):
        rel = path.relative_to(wiki_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        parsed = split_frontmatter(text)
        if rel in SPECIAL_PAGES:
            meta, body = parsed if parsed is not None else ({}, text)
            pages.append(Page(path=path, body=body, meta=meta))
            continue
        if parsed is None:
            errors.append(f"[frontmatter] {rel}: missing YAML frontmatter")
            continue
        meta, body = parsed
        missing = [key for key in REQUIRED_FRONTMATTER if not meta.get(key)]
        if missing:
            errors.append(f"[frontmatter] {rel}: missing fields: {', '.join(missing)}")
            continue
        sources = meta.get("sources")
        if not isinstance(sources, list) or not sources:
            errors.append(f"[frontmatter] {rel}: sources must be a non-empty list")
            continue
        pages.append(Page(path=path, body=body, meta=meta))
    return pages


def check_links_and_sources(pages: list[Page], wiki_dir: Path, vault: Path, errors: list[str]) -> None:
    for page in pages:
        rel = page.path.relative_to(wiki_dir).as_posix()
        for raw_target in extract_links(page.body):
            target = (page.path.parent / raw_target).resolve()
            if not target.exists():
                errors.append(f"[broken-link] {rel} -> {raw_target}")
            else:
                page.links.append(target)
        if rel in SPECIAL_PAGES:
            continue
        sources = page.meta.get("sources")
        assert isinstance(sources, list)
        for source in sources:
            assert isinstance(source, str)
            if not (vault.parent / source).exists():
                errors.append(f"[missing-source] {rel}: {source}")


def check_orphans_and_index(pages: list[Page], wiki_dir: Path, errors: list[str]) -> None:
    by_path = {page.path.resolve(): page for page in pages}
    content = [page for page in pages if page.path.relative_to(wiki_dir).as_posix() not in SPECIAL_PAGES]
    index_page = by_path.get((wiki_dir / "index.md").resolve())
    index_targets = set(index_page.links) if index_page else set()
    inbound: dict[Path, set[Path]] = {page.path.resolve(): set() for page in content}
    for page in content:
        source = page.path.resolve()
        for target in page.links:
            if target in inbound and target != source:
                inbound[target].add(source)
    for page in content:
        rel = page.path.relative_to(wiki_dir).as_posix()
        if not inbound[page.path.resolve()]:
            errors.append(f"[orphan] {rel}: no inbound link from another content page")
        if page.path.resolve() not in index_targets:
            errors.append(f"[index] {rel}: not listed in index.md")


def check_log(wiki_dir: Path, errors: list[str]) -> None:
    log_path = wiki_dir / "log.md"
    entries = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("## "):
            continue
        match = LOG_ENTRY_RE.match(line)
        if match is None:
            errors.append(f"[log] malformed entry: {line}")
            continue
        try:
            date.fromisoformat(match.group(1))
        except ValueError:
            errors.append(f"[log] invalid date: {line}")
            continue
        entries += 1
    if entries == 0:
        errors.append("[log] log.md has no ingest/query/lint entries")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the LLM wiki structure")
    parser.add_argument(
        "--vault",
        type=Path,
        default=REPO_ROOT / "llm-wiki",
        help="Path to the llm-wiki vault directory (default: <repo>/llm-wiki)",
    )
    args = parser.parse_args(argv)
    vault = args.vault.resolve()
    wiki_dir = vault / "wiki"
    if not wiki_dir.is_dir():
        print(f"ERROR: wiki directory not found: {wiki_dir}")
        return 1
    errors: list[str] = []
    for name in ("index.md", "log.md"):
        if not (wiki_dir / name).is_file():
            errors.append(f"[missing-file] wiki/{name}")
    if errors:
        print("\n".join(errors))
        return 1
    pages = load_pages(wiki_dir, errors)
    check_links_and_sources(pages, wiki_dir, vault, errors)
    check_orphans_and_index(pages, wiki_dir, errors)
    check_log(wiki_dir, errors)
    if errors:
        print("\n".join(errors))
        return 1
    print("OK: wiki structure is valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
