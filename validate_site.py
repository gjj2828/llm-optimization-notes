"""Validate the build and internal paths using only Python's standard library."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.figures = 0
        self.formulas = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if ident := attrs.get("id"):
            assert ident not in self.ids, f"Duplicate HTML id: {ident}"
            self.ids.add(ident)
        if tag in {"a", "img", "link", "script"}:
            if link := attrs.get("href") or attrs.get("src"):
                self.links.append(link)
        self.figures += tag == "figure"
        self.formulas += tag == "math"


def local_target(parent, link):
    parsed = urlsplit(link)
    if parsed.scheme or parsed.netloc:
        return None, None
    assert not parsed.path.startswith("/"), f"Nonportable absolute path: {link}"
    target = (parent / unquote(parsed.path)).resolve() if parsed.path else None
    if target:
        assert target.is_relative_to(ROOT), f"Path escapes repository: {link}"
        assert target.exists(), f"Missing local target: {target}"
    return target, unquote(parsed.fragment)


def main():
    sources = sorted((ROOT / 'notes').glob('*.md'))
    pages = {}
    for path in DIST.glob("*.html"):
        document = Page()
        document.feed(path.read_text(encoding="utf-8"))
        pages[path.resolve()] = document
    assert (DIST / "index.html").resolve() in pages, "Missing homepage"
    assert len(pages) == len(sources) + 1, "Source/page count mismatch"
    index = pages[(DIST / "index.html").resolve()]
    # Keep the homepage sidebar in the same order as the article cards.
    homepage = (DIST / "index.html").read_text(encoding="utf-8")
    nav = re.search(r'<nav aria-label="目录">(.*?)</nav>', homepage, re.S)
    assert nav, "Missing homepage directory"
    directory = re.findall(r'href="#([^"]+)"', nav.group(1))
    entries = re.findall(r'<article class="entry" id="([^"]+)"', homepage)
    assert directory == ["map", "calculator", "catalog"] + entries, "Homepage directory does not match article order"
    for source in sources:
        page_path = (DIST / f"{source.stem}.html").resolve()
        assert page_path in pages, f"Missing article: {source.name}"
        assert f"{source.stem}.html" in index.links, f"Missing homepage link: {source.name}"
        assert pages[page_path].figures, f"Missing illustration: {source.name}"
        raw = source.read_text(encoding="utf-8")
        if re.search(r"\$\$|\\\[|\\\(", raw):
            assert pages[page_path].formulas, f"Unrendered math: {source.name}"
    for path, page in pages.items():
        for link in page.links:
            target, fragment = local_target(path.parent, link)
            if target is None:
                if urlsplit(link).scheme or urlsplit(link).netloc:
                    continue
                target = path
            if fragment and target in pages:
                assert fragment in pages[target].ids, f"Broken anchor in {path.name}: {link}"
    for source in sources + [ROOT / "README.md"]:
        for link in re.findall(r"\]\(([^)\s]+)\)", source.read_text(encoding="utf-8")):
            local_target(source.parent, link)
    assert (DIST / "favicon.svg").read_bytes() == (ROOT / "favicon.svg").read_bytes(), "Stale favicon"
    ElementTree.parse(DIST / "favicon.svg")
    assert all("favicon.svg" in page.links for page in pages.values()), "Missing favicon link"
    diagrams = list((DIST / "diagrams").glob("*.svg"))
    assert diagrams, "No SVG diagrams"
    for svg in diagrams:
        root = ElementTree.parse(svg).getroot()
        # Diagram text should not rely on combining/superscript glyphs from rare fonts.
        for label in root.iter("{http://www.w3.org/2000/svg}text"):
            content = "".join(label.itertext())
            assert not any(unicodedata.category(ch) in {"Lm", "Mn"} or 0x2070 <= ord(ch) <= 0x209F for ch in content), f"Font-sensitive diagram notation: {svg.name}: {content}"
    print(f"OK: {len(pages)} HTML pages, {len(diagrams)} SVG diagrams, "
          f"{sum(p.formulas for p in pages.values())} MathML formulas; local links valid")


if __name__ == "__main__":
    main()
