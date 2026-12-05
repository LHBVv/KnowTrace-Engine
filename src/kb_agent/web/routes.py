"""Serve only named application assets, never an arbitrary workspace path."""

import re
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, RedirectResponse

ROOT = Path(__file__).parent
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; font-src 'self'; base-uri 'none'; form-action 'self'; "
        "frame-ancestors 'none'; object-src 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}
router = APIRouter(include_in_schema=False)


@router.get("/assets/design-tokens.css")
def design_tokens():
    return FileResponse(ROOT / "design-tokens.css", media_type="text/css", headers=HEADERS)


@router.get("/assets/theme.js")
def theme_script():
    return FileResponse(ROOT / "theme.js", media_type="text/javascript", headers=HEADERS)


@router.get("/favicon.ico")
def favicon():
    return FileResponse(ROOT / "knowtrace.ico", media_type="image/x-icon", headers=HEADERS)


@router.get("/assets/knowtrace-icon.svg")
def brand_icon():
    return FileResponse(ROOT / "knowtrace-icon.svg", media_type="image/svg+xml", headers=HEADERS)


@router.get("/assets/knowtrace-mark-light.svg")
def brand_mark_light():
    return FileResponse(
        ROOT / "knowtrace-mark-light.svg", media_type="image/svg+xml", headers=HEADERS
    )


@router.get("/assets/knowtrace-mark-dark.svg")
def brand_mark_dark():
    return FileResponse(
        ROOT / "knowtrace-mark-dark.svg", media_type="image/svg+xml", headers=HEADERS
    )


@router.get("/")
def page():
    return FileResponse(ROOT / "index.html", media_type="text/html", headers=HEADERS)


@router.get("/library")
def library_page():
    return FileResponse(ROOT / "library.html", media_type="text/html", headers=HEADERS)


@router.get("/assets/library.js")
def library_javascript():
    return FileResponse(ROOT / "library.js", media_type="text/javascript", headers=HEADERS)


@router.get("/assets/library-view.js")
def library_view_javascript():
    return FileResponse(ROOT / "library-view.js", media_type="text/javascript", headers=HEADERS)


@router.get("/maintenance")
def maintenance_page(doc: str | None = None):
    if doc is not None and re.fullmatch(r"[0-9a-f]{32}", doc):
        return RedirectResponse(f"/library?doc={doc}", headers=HEADERS)
    return FileResponse(ROOT / "maintenance.html", media_type="text/html", headers=HEADERS)


@router.get("/library/document")
def document_page(doc: str | None = None):
    target = (
        f"/library?doc={doc}"
        if doc is not None and re.fullmatch(r"[0-9a-f]{32}", doc)
        else "/library"
    )
    return RedirectResponse(target, headers=HEADERS)


@router.get("/assets/maintenance.js")
def maintenance_javascript():
    return FileResponse(ROOT / "maintenance.js", media_type="text/javascript", headers=HEADERS)


@router.get("/assets/app.css")
def stylesheet():
    return FileResponse(ROOT / "app.css", media_type="text/css", headers=HEADERS)


@router.get("/network")
def network_page():
    return FileResponse(ROOT / "network.html", media_type="text/html", headers=HEADERS)


@router.get("/assets/network.js")
def network_javascript():
    return FileResponse(ROOT / "network.js", media_type="text/javascript", headers=HEADERS)


@router.get("/assets/app.js")
def javascript():
    return FileResponse(ROOT / "app.js", media_type="text/javascript", headers=HEADERS)
