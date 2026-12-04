"""Safe HTML -> PDF rendering for brochures.

Brochure text is written by an LLM from a topic that end users control, so it
must be treated as untrusted. Two defences:

1. Jinja autoescaping. Values are inserted as text, not markup, so generated
   copy cannot add tags such as <link rel="attachment" href="file:///...">.
   Only the template HTML and its CSS (admin-authored, stored in Firestore)
   are trusted as markup.
2. A restricted WeasyPrint URL fetcher: https and data: only, public hosts
   only, no redirects. WeasyPrint's default fetcher also reads file:// URLs,
   which let a brochure embed any server file -- including
   /proc/self/environ and every secret in it -- into the returned PDF.
"""
from typing import Any, Dict

from jinja2 import BaseLoader, Environment
from markupsafe import Markup

from net_safety import UnsafeURL, assert_public_url

MAX_ASSET_BYTES = 15 * 1024 * 1024
_jinja = Environment(loader=BaseLoader(), autoescape=True)


def render_brochure_html(html_template: str, css: str, values: Dict[str, Any]) -> str:
    """Render the admin template with escaped values and trusted CSS.

    `css` is applied last so a generated field called "css" cannot replace it.
    """
    context = dict(values)
    context["css"] = Markup(css or "")
    return _jinja.from_string(html_template or "").render(**context)


try:
    from weasyprint import HTML
    from weasyprint.urls import URLFetcher
except (ImportError, OSError):  # WeasyPrint or its native libs missing
    HTML = None
    URLFetcher = None


if URLFetcher is not None:
    class SafeBrochureFetcher(URLFetcher):
        """Only https (public hosts) and data: URLs; never file://, never redirects."""

        def __init__(self):
            super().__init__(timeout=10, allowed_protocols={"https", "data"}, allow_redirects=False)

        def fetch(self, url, headers=None):
            if url[:6].lower() == "https:":
                assert_public_url(url)
            response = super().fetch(url, headers)
            length = (getattr(response, "headers", None) or {}).get("Content-Length")
            if length and str(length).isdigit() and int(length) > MAX_ASSET_BYTES:
                raise UnsafeURL("Brochure asset is too large")
            return response


def brochure_pdf(html_template: str, css: str, values: Dict[str, Any]) -> bytes:
    if HTML is None or URLFetcher is None:
        raise RuntimeError("WeasyPrint >= 70 is required for PDF generation")
    html = render_brochure_html(html_template, css, values)
    return HTML(string=html, url_fetcher=SafeBrochureFetcher()).write_pdf()
