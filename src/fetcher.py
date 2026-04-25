"""Refresh the FortiCNAPP markdown corpus.

Currently a stub: discover_doc_urls() raises NotImplementedError. The actual
URL strategy (sitemap.xml, category index pages, or an internal API) needs to
be filled in once we inspect the FortiCNAPP docs site. The contract around it
is locked in:

  - For each discovered doc, build filename `latest_<category>_<doc_id>_<slug>.md`.
  - Fetch HTML, convert via markdownify, run normalize_whitespace.
  - Skip writes when the sha256 matches the previous manifest entry.
  - Detect upstream deletions and remove them locally.
  - Emit manifest.json with per-file {url, sha256, fetched_at}.
"""
from __future__ import annotations
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as html_to_md

from src.config import CFG
from src.utils import normalize_whitespace


def discover_doc_urls() -> list[dict]:
    """Return [{url, category, doc_id, slug}, ...] for every doc to fetch.

    Filled in at implementation time. Must be deterministic so diffs are stable.
    """
    raise NotImplementedError(
        "discover_doc_urls() is not implemented yet. "
        "Inspect the FortiCNAPP docs site and fill in the URL strategy."
    )


def fetch_doc_markdown(client: httpx.Client, url: str) -> str:
    r = client.get(url, timeout=CFG["fetcher"]["request_timeout_s"])
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    body = soup.select_one("main") or soup.select_one("article") or soup.body
    md = html_to_md(str(body), heading_style="ATX")
    return normalize_whitespace(md)


def main() -> None:
    docs_dir = Path(CFG["paths"]["docs_dir"])
    docs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(CFG["paths"]["manifest"])
    prev = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"files": {}}
    )

    targets = discover_doc_urls()
    fetched = unchanged = removed = 0
    seen_files: set[str] = set()
    new_files: dict[str, dict] = {}
    headers = {"User-Agent": CFG["fetcher"]["user_agent"]}
    delay = 1.0 / max(CFG["fetcher"]["rate_limit_qps"], 1)

    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for t in targets:
            fname = f"latest_{t['category']}_{t['doc_id']}_{t['slug']}.md"
            seen_files.add(fname)
            md = fetch_doc_markdown(client, t["url"])
            digest = hashlib.sha256(md.encode("utf-8")).hexdigest()
            prev_entry = prev["files"].get(fname, {})
            if prev_entry.get("sha256") == digest and (docs_dir / fname).exists():
                unchanged += 1
            else:
                (docs_dir / fname).write_text(md, encoding="utf-8")
                fetched += 1
            new_files[fname] = {
                "url": t["url"],
                "sha256": digest,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            time.sleep(delay)

    for old_fname in prev["files"]:
        if old_fname not in seen_files:
            (docs_dir / old_fname).unlink(missing_ok=True)
            removed += 1

    manifest_path.write_text(json.dumps({
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "files": new_files,
    }, indent=2))
    print(f"fetcher: {fetched} fetched, {unchanged} unchanged, {removed} removed")


if __name__ == "__main__":
    main()
