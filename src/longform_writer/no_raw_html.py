"""
A Markdown extension for the published Library's MkDocs build: raw HTML is shown as text.

As in the Library's reader (markdown-it with `html` off): a story's text comes from the author
and the models, and its tags shouldn't become the page's. Markdown escapes them itself, so
code spans, fences and autolinks work as usual.
"""

from typing import Any

from markdown import Extension, Markdown


class NoRawHtml(Extension):
    def extendMarkdown(self, md: Markdown) -> None:  # noqa: N802 (Markdown's name)
        md.preprocessors.deregister("html_block")
        md.inlinePatterns.deregister("html")


def makeExtension(**kwargs: Any) -> NoRawHtml:  # noqa: N802 (what Markdown imports)
    return NoRawHtml(**kwargs)
