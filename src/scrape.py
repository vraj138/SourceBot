#!/usr/bin/env python3
"""
scrape_irm.py

Lightweight, pragmatic scraper for the IRS IRM site.

What it does:
 - Discover IRM "parts" from the IRM index page.
 - For a chosen part (e.g. part20) gather subpart links and fetch each subpart page.
 - Extract the main article text from each page and save per-subpart JSON files.
 - Optionally upload saved JSON directly to a GCS bucket (use env var GCS_BUCKET_NAME +
   GOOGLE_APPLICATION_CREDENTIALS or ADC).

This version aims to be easy to read and easy to tweak. If you want more robust
HTML parsing/sanitization or multi-threading, we can add that later.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import time
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

from dotenv import load_dotenv
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter, Retry
from tqdm import tqdm

# Optional GCS client
try:
    from google.cloud import storage 
except Exception:
    storage = None

load_dotenv()

# Config
BASE_URL = "https://www.irs.gov/irm"
OUTPUT_DIR = "data"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120 Safari/537.36"
)

# Retry/backoff policy for network requests
RETRY_TOTAL = 3
RETRY_BACKOFF_FACTOR = 0.8
SLEEP_RANGE = (0.5, 1.5)

# CSS selectors we try when locating the "main" content block
CONTENT_SELECTORS = [
    "main",
    "article",
    "div#content",
    "div.article-content",
    "div.article-body",
    "div.content",
    "div#main-content",
    "div.section-body",
    "div#page",
]

# Quick-and-dirty keywords that indicate a node is a sidebar/nav and should be ignored
EXCLUDE_KEYWORDS = ("nav", "sidebar", "menu", "toc", "left", "related", "breadcrumb")

# Basic logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("irm-scraper")



# Small helpers
def ensure_dir(path: str) -> None:
    """Make sure a directory exists (silently succeed if it already does)."""
    if not path:
        return
    os.makedirs(path, exist_ok=True)


def slugify(text: str, max_len: int = 80) -> str:
    """Generate a safe filename-like slug from text."""
    if not text:
        return ""
    s = str(text).strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"-+", "-", s)
    return s[:max_len].strip("-")


def normalize_part_key(key: str | int) -> str:
    """Normalize various user inputs into canonical 'partN' form."""
    if isinstance(key, int):
        return f"part{key}"
    s = str(key).strip().lower()
    s = re.sub(r"^part\s*", "part", s)
    s = s.replace(" ", "")
    if re.match(r"^part\d+$", s):
        return s
    m = re.search(r"\d+", s)
    return f"part{m.group(0)}" if m else s


def polite_sleep() -> None:
    time.sleep(random.uniform(*SLEEP_RANGE))


def requests_session_with_retries() -> requests.Session:
    """Create a requests.Session with a Retry adapter (for transient errors)."""
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    retries = Retry(
        total=RETRY_TOTAL,
        backoff_factor=RETRY_BACKOFF_FACTOR,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST"]),
    )
    adapter = HTTPAdapter(max_retries=retries)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def save_json(path: str, data) -> None:
    """Write nicely formatted JSON to disk, creating parent directory if necessary."""
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# Optional GCS helpers
def get_gcs_client():
    """Return a google.cloud.storage client or raise helpful error if missing."""
    if storage is None:
        raise RuntimeError("google-cloud-storage not installed. run: pip install google-cloud-storage")
    return storage.Client()


def upload_json_to_gcs(client, bucket_name: str, dest_path: str, data: dict) -> None:
    """Upload a Python dict as a JSON blob to GCS."""
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(dest_path)
    blob.upload_from_string(json.dumps(data, ensure_ascii=False, indent=2), content_type="application/json")
    logger.info("Uploaded -> gs://%s/%s", bucket_name, dest_path)


# Scraping: discover parts & subparts
def fetch_parts(session: requests.Session) -> Dict[str, Dict[str, str]]:
    """
    Read the top-level IRM page and collect links that look like /irm/partNN.
    Returns a mapping: { "part20": {"name": "Part 20", "url": "https://..."}, ... }
    """
    logger.info("Fetching IRM index page: %s", BASE_URL)
    r = session.get(BASE_URL, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    parts: Dict[str, Dict[str, str]] = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        full_url = href if href.startswith("http") else urljoin(BASE_URL, href)
        match = re.search(r"/irm/part\d+", full_url, flags=re.IGNORECASE)
        if not match:
            continue
        slug = match.group(0).split("/")[-1].lower()
        title = a.get_text(strip=True) or slug
        if slug not in parts:
            parts[slug] = {"name": title, "url": full_url}
    logger.info("Found %d parts", len(parts))
    return parts


def fetch_subpart_links(session: requests.Session, part_url: str, part_slug: str) -> List[Dict[str, str]]:
    """
    Given a 'part' page, collect candidate subpart links. This is intentionally
    forgiving — some IRM pages have slightly different URL patterns.
    """
    logger.info("Fetching part page: %s", part_url)
    r = session.get(part_url, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    results: List[Dict[str, str]] = []
    seen = set()
    part_num_m = re.search(r"\d+", part_slug)
    part_num = part_num_m.group(0) if part_num_m else ""

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        full_url = href if href.startswith("http") else urljoin(BASE_URL, href)
        path = urlparse(full_url).path.lower()

        # skip obvious non-html (pdf) and outside links
        if full_url.lower().endswith(".pdf"):
            continue
        if "irs.gov/irm" not in full_url and "/irm/" not in path:
            continue

        # heuristics to accept a link
        if (f"/irm/part{part_num}/" in path) or re.search(r"irm_\d", path) or (part_slug in path):
            if full_url in seen:
                continue
            seen.add(full_url)
            title = a.get_text(" ", strip=True) or full_url
            title = re.sub(r"\s+", " ", title).strip()
            results.append({"title": title, "url": full_url})

    logger.info("Collected %d candidate subpart links", len(results))
    return results



# Page content extraction
def node_looks_like_nav(node) -> bool:
    """Quick check: does this node or one of its ancestors contain nav/sidebar hints?"""
    for n in (node,) + tuple(node.parents):
        if not hasattr(n, "get"):
            continue
        classes = " ".join(n.get("class") or []).lower()
        idv = (n.get("id") or "").lower()
        name = (n.name or "").lower()
        combined = f"{classes} {idv} {name}"
        if any(k in combined for k in EXCLUDE_KEYWORDS):
            return True
    return False


def extract_page_text(session: requests.Session, url: str) -> str:
    """
    Try a few selectors to find the "main" content block and return its text.
    Falls back to concatenating <p> tags or returning the entire page text.
    """
    r = session.get(url, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    best_text = ""
    for sel in CONTENT_SELECTORS:
        node = soup.select_one(sel)
        if not node:
            continue
        # skip obvious sidebar-like nodes chosen by a selector accidentally
        if node_looks_like_nav(node):
            continue
        text = node.get_text("\n", strip=True)
        if len(text) > len(best_text):
            best_text = text

    if not best_text:
        # fallback: try all <p> tags
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        paragraphs = [p for p in paragraphs if p]
        if paragraphs:
            best_text = "\n\n".join(paragraphs)

    if not best_text:
        # last fallback: whole page text
        best_text = soup.get_text("\n", strip=True)

    return best_text


# Orchestration: scrape a part and save JSON files
def scrape_part(
    session: requests.Session,
    parts: Dict[str, Dict[str, str]],
    part_key: str,
    output_dir: str = OUTPUT_DIR,
    upload: bool = False,
    gcs_client: Optional["storage.Client"] = None,
    bucket_name: Optional[str] = None,
) -> None:
    """
    Scrape a single part (for example 'part20'). Each discovered subpart becomes
    a JSON file saved under <output_dir>/<part_slug>/.
    """
    part_slug = normalize_part_key(part_key)
    if part_slug not in parts:
        raise KeyError(f"Part '{part_slug}' not found. Available: {sorted(parts.keys())}")

    info = parts[part_slug]
    part_url = info["url"]
    part_name = info.get("name", part_slug)
    dest_dir = os.path.join(output_dir, part_slug)
    ensure_dir(dest_dir)

    logger.info("Scraping %s (%s)", part_slug, part_name)
    subparts = fetch_subpart_links(session, part_url, part_slug)
    save_json(os.path.join(dest_dir, "subparts.json"), subparts)

    if not subparts:
        logger.warning("No subparts for %s", part_slug)
        return

    for sub in tqdm(subparts, desc=f"Scraping {part_slug}", unit="subpart"):
        title = sub.get("title") or "untitled"
        url = sub.get("url")
        file_slug = slugify(title) or slugify(url)
        out_file = os.path.join(dest_dir, f"{file_slug}.json")

        # skip work we've already done
        if os.path.exists(out_file):
            logger.debug("Skipping existing file %s", out_file)
            continue

        polite_sleep()
        try:
            content = extract_page_text(session, url)
        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", url, exc)
            content = ""

        payload = {
            "part": part_slug,
            "part_name": part_name,
            "title": title,
            "url": url,
            "content": content,
        }

        # write locally first
        save_json(out_file, payload)

        # optionally upload to GCS
        if upload:
            if gcs_client is None or not bucket_name:
                logger.warning("Upload requested but GCS client or bucket missing; skipping upload for %s", out_file)
            else:
                remote_path = f"irm/{part_slug}/{file_slug}.json"
                try:
                    upload_json_to_gcs(gcs_client, bucket_name, remote_path, payload)
                except Exception as exc:
                    logger.warning("GCS upload failed for %s: %s", remote_path, exc)



# CLI / entrypoint
def main() -> None:
    parser = argparse.ArgumentParser(description="IRM scraper - fetch parts & scrape a chosen part")
    parser.add_argument("--fetch-parts", action="store_true", help="Fetch and save IRM parts list (data/parts.json)")
    parser.add_argument("--scrape-part", type=str, help="Scrape a single part (examples: 'part10', '10', 'Part 10')")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="Directory to save scraped JSON")
    parser.add_argument("--upload", action="store_true", help="Upload saved JSON files to GCS bucket (set GCS_BUCKET_NAME env var)")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    session = requests_session_with_retries()

    # prepare GCS if requested
    gcs_client = None
    bucket_name = os.getenv("GCS_BUCKET_NAME")
    if args.upload:
        if storage is None:
            raise SystemExit("google-cloud-storage not installed. Run: pip install google-cloud-storage")
        if not bucket_name:
            raise SystemExit("GCS_BUCKET_NAME not set in environment (.env).")
        gcs_client = get_gcs_client()
        logger.info("GCS enabled; bucket=%s", bucket_name)

    parts_file = os.path.join(args.output_dir, "parts.json")
    parts: Optional[Dict[str, Dict[str, str]]] = None

    if args.fetch_parts:
        parts = fetch_parts(session)
        save_json(parts_file, parts)
        logger.info("Saved parts list to %s", parts_file)

    if args.scrape_part:
        # ensure we have the parts list
        if parts is None:
            if os.path.exists(parts_file):
                parts = load_json(parts_file)
            else:
                logger.info("No local parts.json; fetching parts list now.")
                parts = fetch_parts(session)
                save_json(parts_file, parts)

        # run the scrape
        scrape_part(
            session,
            parts,
            args.scrape_part,
            output_dir=args.output_dir,
            upload=args.upload,
            gcs_client=gcs_client,
            bucket_name=bucket_name,
        )
        logger.info("Done scraping %s", normalize_part_key(args.scrape_part))


if __name__ == "__main__":
    main()
