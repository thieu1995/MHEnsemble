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


def test_documentation_badges_and_project_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    sphinx = (DOCS / "index.rst").read_text(encoding="utf-8")
    badges = re.findall(r"\[!\[([^\]]+)\]\((https://[^)]+)\)\]\((https://[^)]+)\)", readme)
    targets = {link for _, _, link in badges}
    assert BASE_URL in targets
    assert "https://pypi.org/project/mhensemble/" in targets
    assert "https://github.com/thieu1995/MHEnsemble/releases" in targets
    assert f'Documentation = "{BASE_URL}"' in metadata
    assert ".zip" not in readme + metadata
    for title, image, link in badges:
        assert f"image:: {image}\n   :alt: {title}\n   :target: {link}\n" in sphinx
    assert len(badges) == sphinx.count("| image::")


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
    for source in ["README.md", "examples/README.md", "pyproject.toml"]:
        text = (ROOT / source).read_text(encoding="utf-8")
        for link in re.findall(re.escape(BASE_URL) + r'([^)"\s]*)', text):
            page, _, anchor = link.partition("#")
            html = (tmp_path / (page or "index.html")).read_text(encoding="utf-8")
            if anchor:
                assert f'id="{anchor}"' in html, link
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
