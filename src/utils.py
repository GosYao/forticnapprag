from __future__ import annotations
import re
from pathlib import Path

_WS_RE = re.compile(r"[ \t]+")
_TRAILING_WS_RE = re.compile(r" +\n")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_FILE_RE = re.compile(r"^latest_(?P<category>[a-z0-9-]+)_(?P<doc_id>\d+)_(?P<slug>.+)\.md$")


def normalize_whitespace(text: str) -> str:
    text = _WS_RE.sub(" ", text)
    text = _TRAILING_WS_RE.sub("\n", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def parse_filename_metadata(path: Path) -> dict:
    m = _FILE_RE.match(path.name)
    if not m:
        return {"category": "unknown", "doc_id": "", "slug": path.stem}
    return m.groupdict()
