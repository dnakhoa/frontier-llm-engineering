#!/usr/bin/env python3
"""Search metadata for the built book. Run after `mdbook build`:

    python3 tools/seo.py [_book]

mdBook gives every page the same description and no canonical URL, social tags,
structured data or sitemap. This adds them, keeps the print, 404 and contents
pages out of search results, and writes sitemap.xml. Standard library only.
"""
import html
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://dnakhoa.github.io/frontier-llm-engineering/"
SITE = "Frontier LLM Engineering"
HOME_TITLE = "Frontier LLM Engineering: How LLMs Are Built (Free Book)"
HOME_DESC = ("A free field guide to how frontier large language models are built: data, "
             "pre-training, post-training and infrastructure, with 19 labs that run on a CPU.")
AUTHOR = {"@type": "Person", "@id": "https://dnakhoa.github.io/#person",
          "name": "Ngoc Anh Khoa Doan", "url": "https://dnakhoa.github.io/"}
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
NOINDEX = {"print.html", "404.html", "toc.html"}
TITLE_MAX, DESC_MAX = 60, 158


def text(fragment):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def clip(s, n=DESC_MAX):
    return s if len(s) <= n else s[:n - 3].rsplit(" ", 1)[0].rstrip(",;:—- ") + "..."


def describe(doc):
    """(heading, first real paragraph) of a page."""
    main = re.search(r"<main>(.*?)</main>", doc, re.S)
    body = main[1] if main else doc
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", body, re.S)
    paras = (text(p) for p in re.findall(r"<p>(.*?)</p>", body, re.S))
    return (text(h1[1]) if h1 else SITE), next((p for p in paras if len(p) > 60), "")


def last_changed(rel):
    """Date of the last commit to the page's Markdown, or None."""
    for src in (ROOT / rel).with_suffix(".md"), (ROOT / rel).with_name("README.md"):
        if src.exists():
            out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%cs", "--", str(src)],
                                 capture_output=True, text=True).stdout.strip()
            return out or None
    return None


def tags(rel, title, desc, changed):
    url = BASE + ("" if rel == "index.html" else rel)
    book = {"@type": "Book", "@id": BASE + "#book", "name": SITE, "url": BASE, "author": AUTHOR,
            "inLanguage": "en", "isAccessibleForFree": True, "license": LICENSE}
    if rel == "index.html":
        node = {**book, "description": desc, "bookFormat": "https://schema.org/EBook"}
    else:
        node = {"@type": "TechArticle", "headline": clip(title, 110), "description": desc, "url": url,
                "author": AUTHOR, "inLanguage": "en", "isAccessibleForFree": True, "license": LICENSE,
                "isPartOf": book, **({"dateModified": changed} if changed else {})}
    data = json.dumps({"@context": "https://schema.org", **node}, ensure_ascii=False).replace("</", "<\\/")
    a = lambda s: html.escape(s, quote=True)
    return "\n        ".join([
        f'<meta name="description" content="{a(desc)}">',
        f'<link rel="canonical" href="{a(url)}">',
        f'<meta name="author" content="{a(AUTHOR["name"])}">',
        f'<meta property="og:type" content="{"book" if rel == "index.html" else "article"}">',
        f'<meta property="og:site_name" content="{SITE}">',
        f'<meta property="og:title" content="{a(title)}">',
        f'<meta property="og:description" content="{a(desc)}">',
        f'<meta property="og:url" content="{a(url)}">',
        '<meta name="twitter:card" content="summary">',
        f'<script type="application/ld+json">{data}</script>'])


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_book"
    rows, titles = [], {}
    for page in sorted(out.rglob("*.html")):
        rel = page.relative_to(out).as_posix()
        doc = page.read_text(encoding="utf-8")
        if 'rel="canonical"' in doc:
            sys.exit(f"{rel}: already processed; run mdbook build first")
        if rel in NOINDEX and 'name="robots"' in doc:
            continue                                # mdBook already hides this one
        if rel in NOINDEX:
            page.write_text(doc.replace("<head>", '<head>\n        <meta name="robots" content="noindex, follow">', 1),
                            encoding="utf-8")
            continue
        h1, para = describe(doc)
        if rel == "index.html":
            title, desc = HOME_TITLE, HOME_DESC
        else:
            title = f"{h1} | {SITE}" if len(f"{h1} | {SITE}") <= TITLE_MAX else h1
            para = re.sub(r"^Reading time: [^.]*\. *", "", para)
            drill = rel.startswith("exercises/")    # these open with a legend or a formula
            desc = clip(para if para and not drill else f"{h1}. From the free book {SITE}.")
        changed = last_changed(rel)
        doc, t = re.subn(r"<title>.*?</title>", lambda _: f"<title>{html.escape(title)}</title>", doc, count=1, flags=re.S)
        doc, d = re.subn(r'<meta name="description" content="[^"]*">', lambda _: tags(rel, title, desc, changed), doc, count=1)
        if (t, d) != (1, 1):
            sys.exit(f"{rel}: title or description tag not found; has the mdBook theme changed?")
        page.write_text(doc, encoding="utf-8")
        titles.setdefault(title, []).append(rel)
        loc = html.escape(BASE + ("" if rel == "index.html" else rel))
        rows.append(f"  <url><loc>{loc}</loc><lastmod>{changed or date.today()}</lastmod></url>")
    same = {t: r for t, r in titles.items() if len(r) > 1}
    if same:
        sys.exit(f"pages share a title: {same}")
    (out / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "\n".join(rows) + "\n</urlset>\n", encoding="utf-8")
    print(f"seo: {len(rows)} pages tagged, sitemap.xml written")


if __name__ == "__main__":
    main()
