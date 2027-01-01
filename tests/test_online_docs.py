"""Check that every documented example opens and matches the runnable script."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BASE_URL = "https://mhensemble.readthedocs.io/en/latest/"


def test_examples_have_unique_online_targets():
    catalog = (DOCS / "examples.rst").read_text(encoding="utf-8")
    scripts = {path.name for path in (ROOT / "examples").glob("*.py")}
    links = re.findall(r"<(example-[\w-]+)>.*?<\.\./examples/([\w-]+\.py)>", catalog)
    assert len(links) == len(scripts)
    assert {filename for _, filename in links} == scripts
    chapters = "\n".join(path.read_text(encoding="utf-8") for path in DOCS.glob("*.rst"))
    for label, filename in links:
        assert chapters.count(f":name: {label}\n") == 1
        assert f".. literalinclude:: ../examples/{filename}\n   :name: {label}\n" in chapters


def test_rendered_example_links_and_downloads(tmp_path):
    pytest.importorskip("sphinx_rtd_theme")
    subprocess.run(
        [sys.executable, "-m", "sphinx", "-W", "-E", "-q", "-b", "html", "docs", str(tmp_path)],
        cwd=ROOT,
        env={**os.environ, "READTHEDOCS_CANONICAL_URL": BASE_URL},
        check=True,
    )
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'href="examples.html"' in index
    assert 'href="api.html"' in index
    assert f'rel="canonical" href="{BASE_URL}index.html"' in index
    assert (tmp_path / "_static" / "mhensemble.css").is_file()
    catalog = (tmp_path / "examples.html").read_text(encoding="utf-8")
    anchors = re.findall(r'href="(\w+\.html)#(example-[\w-]+)"', catalog)
    downloads = re.findall(r'href="(_downloads/[^"]+\.py)"', catalog)
    scripts = list((ROOT / "examples").glob("*.py"))
    assert len(set(anchors)) == len(set(downloads)) == len(scripts)
    for page, label in anchors:
        assert f'id="{label}"' in (tmp_path / page).read_text(encoding="utf-8")
    for filename in downloads:
        assert (tmp_path / filename).read_bytes() == (
            ROOT / "examples" / Path(filename).name
        ).read_bytes()
