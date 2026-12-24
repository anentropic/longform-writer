"""
A Markdown extension for the published Library's MkDocs build: a story can't add markup.

As in the Library's reader (markdown-it with `html` off): a story's text comes from the author
and the models, and its tags shouldn't become the page's. Markdown escapes raw HTML itself, so
code spans, fences and autolinks work as usual. Attributes (as `attr_list` sets them) are kept
only if harmless, and links only to the web, mail or within the site, as markdown-it's
`validateLink` allows.
"""

import html
import re
from typing import TYPE_CHECKING, Any, override
from urllib.parse import urlsplit

from markdown import Extension, Markdown
from markdown.treeprocessors import Treeprocessor
from markdown.util import AMP_SUBSTITUTE

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element

_ATTRIBUTES = {"class", "id", "href", "src", "title", "alt"}
_SCHEMES = {"", "http", "https", "mailto"}
# what browsers ignore in a URL, e.g. "java\tscript:"
_IGNORED = re.compile(r"[\x00-\x20]")


class NoRawHtml(Extension):
    @override
    def extendMarkdown(self, md: Markdown) -> None:  # noqa: N802 (Markdown's name)
        md.preprocessors.deregister("html_block")
        md.inlinePatterns.deregister("html")
        # after attr_list (8) and toc (5), which set ids
        md.treeprocessors.register(_SafeAttributes(md), "safe_attributes", 1)


class _SafeAttributes(Treeprocessor):
    @override
    def run(self, root: Element) -> None:
        for element in root.iter():
            for name in list(element.attrib):
                if name not in _ATTRIBUTES:
                    del element.attrib[name]
                elif name in ("href", "src") and not _safe_url(element.attrib[name]):
                    # a link that goes nowhere, an image not shown: its text (alt) as text
                    alt = element.attrib.get("alt", "") if element.tag == "img" else None
                    element.tag, element.attrib = "span", {}
                    if alt is not None:
                        element.text = alt
                    break


def _safe_url(url: str) -> bool:
    # as the browser reads it: entities decoded (an automail's are written with AMP_SUBSTITUTE)
    url = html.unescape(url.replace(AMP_SUBSTITUTE, "&"))
    try:
        return urlsplit(_IGNORED.sub("", url)).scheme.lower() in _SCHEMES
    except ValueError:
        return False


def makeExtension(**kwargs: Any) -> NoRawHtml:  # noqa: N802 (what Markdown imports)
    return NoRawHtml(**kwargs)
