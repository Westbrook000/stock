from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_wiki.py"


def _run(vault: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--vault", str(vault)],
        capture_output=True,
        text=True,
        check=False,
    )


def _page(title: str, page_type: str, sources: list[str], body: str) -> str:
    source_lines = "\n".join(f"  - {source}" for source in sources)
    return (
        "---\n"
        f"title: {title}\n"
        f"type: {page_type}\n"
        "updated: 2026-12-24\n"
        f"sources:\n{source_lines}\n"
        "---\n\n"
        f"{body}\n"
    )


def _make_clean_vault(tmp_path: Path) -> Path:
    (tmp_path / "source.md").write_text("raw source\n", encoding="utf-8")
    vault = tmp_path / "llm-wiki"
    wiki = vault / "wiki"
    wiki.mkdir(parents=True)
    (wiki / "overview.md").write_text(
        _page("总览", "overview", ["source.md"], "见 [规则](domain/rule.md)。"),
        encoding="utf-8",
    )
    (wiki / "domain").mkdir()
    (wiki / "domain" / "rule.md").write_text(
        _page("规则", "rule", ["source.md"], "见 [总览](../overview.md)。"),
        encoding="utf-8",
    )
    (wiki / "index.md").write_text(
        "# 索引\n\n- [总览](overview.md)\n- [规则](domain/rule.md)\n",
        encoding="utf-8",
    )
    (wiki / "log.md").write_text(
        "# 日志\n\n## [2026-12-24] ingest | 初始导入\n\n完成。\n",
        encoding="utf-8",
    )
    return vault


def test_clean_vault_passes(tmp_path: Path) -> None:
    vault = _make_clean_vault(tmp_path)

    result = _run(vault)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_broken_internal_link_is_reported(tmp_path: Path) -> None:
    vault = _make_clean_vault(tmp_path)
    overview = vault / "wiki" / "overview.md"
    overview.write_text(
        _page("总览", "overview", ["source.md"], "见 [缺失](domain/missing.md)。"),
        encoding="utf-8",
    )

    result = _run(vault)

    assert result.returncode == 1
    assert "[broken-link]" in result.stdout
    assert "domain/missing.md" in result.stdout


def test_missing_source_path_is_reported(tmp_path: Path) -> None:
    vault = _make_clean_vault(tmp_path)
    overview = vault / "wiki" / "overview.md"
    overview.write_text(
        _page("总览", "overview", ["caisen/nope.py"], "见 [规则](domain/rule.md)。"),
        encoding="utf-8",
    )

    result = _run(vault)

    assert result.returncode == 1
    assert "[missing-source]" in result.stdout
    assert "caisen/nope.py" in result.stdout


def test_missing_frontmatter_field_is_reported(tmp_path: Path) -> None:
    vault = _make_clean_vault(tmp_path)
    overview = vault / "wiki" / "overview.md"
    overview.write_text("---\ntitle: 总览\ntype: overview\n---\n\n见 [规则](domain/rule.md)。\n", encoding="utf-8")

    result = _run(vault)

    assert result.returncode == 1
    assert "[frontmatter]" in result.stdout
    assert "overview.md" in result.stdout


def test_orphan_page_is_reported(tmp_path: Path) -> None:
    vault = _make_clean_vault(tmp_path)
    wiki = vault / "wiki"
    (wiki / "domain" / "orphan.md").write_text(
        _page("孤立页", "rule", ["source.md"], "没有其他页面链接到这里。"),
        encoding="utf-8",
    )
    (wiki / "index.md").write_text(
        "# 索引\n\n- [总览](overview.md)\n- [规则](domain/rule.md)\n- [孤立页](domain/orphan.md)\n",
        encoding="utf-8",
    )

    result = _run(vault)

    assert result.returncode == 1
    assert "[orphan]" in result.stdout
    assert "domain/orphan.md" in result.stdout


def test_page_missing_from_index_is_reported(tmp_path: Path) -> None:
    vault = _make_clean_vault(tmp_path)
    wiki = vault / "wiki"
    (wiki / "domain" / "extra.md").write_text(
        _page("附加页", "rule", ["source.md"], "见 [总览](../overview.md)。"),
        encoding="utf-8",
    )
    overview = wiki / "overview.md"
    overview.write_text(
        _page("总览", "overview", ["source.md"], "见 [规则](domain/rule.md)、[附加页](domain/extra.md)。"),
        encoding="utf-8",
    )

    result = _run(vault)

    assert result.returncode == 1
    assert "[index]" in result.stdout
    assert "domain/extra.md" in result.stdout


def test_malformed_log_entry_is_reported(tmp_path: Path) -> None:
    vault = _make_clean_vault(tmp_path)
    (vault / "wiki" / "log.md").write_text(
        "# 日志\n\n## [2026/12/24] update | 初始导入\n",
        encoding="utf-8",
    )

    result = _run(vault)

    assert result.returncode == 1
    assert "[log]" in result.stdout
