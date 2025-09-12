#!/usr/bin/env python3
"""
prepare_data.py

Clean, chunk, and enrich IRS IRM documents with section-aware chunking.

Goal: Produce only sub-section chunks that continue the document's PART
(e.g. part20 -> sections beginning with "20."), and avoid capturing table rows
or small numeric table cells that look like "1 . Abate".

Usage:
    python src/prepare_data.py
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from dotenv import load_dotenv
from google.cloud import storage
from gcs_loader import load_json_from_gcs  # your helper to list/load JSONs from GCS
import spacy

# Load environment
load_dotenv()
BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")
GCS_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

# Initialize GCS client (use service account if provided)
if GCS_CREDENTIALS:
    gcs_client = storage.Client.from_service_account_json(GCS_CREDENTIALS)
else:
    gcs_client = storage.Client()

# Output configuration
LOCAL_OUT = "data/chunks_sectioned.jsonl"
GCS_OUT = "irm/chunks_sectioned.jsonl"

# NLP
nlp = spacy.load("en_core_web_sm")


# Helpers
def ensure_dir(path: str) -> None:
    if not path:
        return
    os.makedirs(path, exist_ok=True)


# Cleaning
def clean_irs_content(text: str) -> str:
    """
    Remove common site navigation breadcrumbs / header noise and normalize whitespace.
    """
    if not text:
        return ""

    # Remove some obvious navigtion like lines that sometimes appear in scraped text
    navigation_patterns = [
        r'^\s*Home\s*$',               # "Home" alone on a line
        r'^\s*IRM\s*$',                # "IRM" alone
        r'^\s*Part\s*\d+\.\s*.*$',     # "Part 20. ..." lines
    ]
    for pat in navigation_patterns:
        text = re.sub(pat, '', text, flags=re.MULTILINE)

    # Normalize whitespace
    text = re.sub(r'\r\n?', '\n', text)
    text = re.sub(r'\n[ \t]+\n', '\n\n', text)   # remove indentation-only blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)      # limit consecutive newlines
    text = re.sub(r'[ \t]+', ' ', text)         # compress spaces/tabs
    # trim leading/trailing whitespace on each line
    text = "\n".join(line.rstrip() for line in text.splitlines())

    return text.strip()


# Section extraction (STRICT)
def extract_section_hierarchy(text: str, part_prefix: Optional[str] = None) -> List[Dict]:
    """
    Extract hierarchical sections from text.

    Only lines that begin with a dotted numeric hierarchy (e.g. "20.1" or "20.1.1")
    will be treated as section headers. If part_prefix is provided (e.g. "20"),
    headers will be filtered to only those that are the given part's continuation
    (e.g. lines whose section numbers equal '20' or start with '20.').

    This avoids capturing small table rows like "1 . Abate" or numbered list items.
    """
    sections: List[Dict] = []

    # Require at least one dot in the section number (so '1 . Abate' is ignored).
    # Accept optional spaces around dots in the raw scraped text.
    section_pattern = re.compile(r'^(\d+(?:\s*\.\s*\d+)+)\s*(.*)$')

    lines = [ln.strip() for ln in text.splitlines()]
    current_section = None
    current_content: List[str] = []

    for line in lines:
        if not line:
            # preserve paragraph breaks inside a section
            if current_content:
                current_content.append('')
            continue

        # Try to match a dotted section header
        m = section_pattern.match(line)
        if m:
            raw_num = m.group(1)
            # normalize number to remove internal spaces around dots: "20 . 1" -> "20.1"
            section_num = re.sub(r'\s*\.\s*', '.', raw_num).strip()
            section_title = m.group(2).strip()

            # If a part_prefix is provided, only accept headers that belong to that part
            if part_prefix:
                if not (section_num == part_prefix or section_num.startswith(f"{part_prefix}.")):
                    continue

            # finalize previous section
            if current_section:
                content = "\n".join(current_content).strip()
                if content:
                    current_section['content'] = content
                    sections.append(current_section)

            # start a new section record
            hierarchy_level = len(section_num.split('.'))
            full_title = f"{section_num} {section_title}".strip()
            current_section = {
                "section_number": section_num,
                "section_title": section_title,
                "hierarchy_level": hierarchy_level,
                "full_title": full_title
            }
            current_content = []
            continue

        # If not a header, append to current section's content (if we have one)
        if current_section:
            current_content.append(line)
        else:
            # If no current section, skip preamble lines that are not part of a matching section
            # (we only want explicit part sections)
            continue

    # flush last section
    if current_section and current_content:
        content = "\n".join(current_content).strip()
        if content:
            current_section['content'] = content
            sections.append(current_section)

    return sections


# Merge / Split helpers
def merge_small_sections(sections: List[Dict], min_chars: int = 200) -> List[Dict]:
    """
    Merge sections whose content is too small with the following section that is
    at the same or deeper hierarchy level, preserving hierarchy metadata.
    """
    if not sections:
        return []

    merged = []
    i = 0
    while i < len(sections):
        cur = sections[i]
        cur_len = len(cur.get('content', '') or '')

        if cur_len < min_chars and i + 1 < len(sections):
            nxt = sections[i + 1]
            # Only merge when the next section is at same or deeper level
            if nxt['hierarchy_level'] >= cur['hierarchy_level']:
                merged_content = (cur.get('content', '') or '') + "\n\n" + (nxt.get('content', '') or '')
                merged_section = cur.copy()
                merged_section['content'] = merged_content
                merged_section['merged_with'] = nxt['section_number']
                merged.append(merged_section)
                i += 2
                continue

        merged.append(cur)
        i += 1

    return merged


def split_large_sections(sections: List[Dict], max_chars: int = 2000) -> List[Dict]:
    """
    Split large sections into smaller chunks at paragraph boundaries.
    """
    result: List[Dict] = []

    for section in sections:
        content = section.get('content', '') or ''
        if len(content) <= max_chars:
            result.append(section)
            continue

        paragraphs = [p for p in content.split('\n\n') if p.strip()]
        chunk: List[str] = []
        chunk_len = 0
        chunk_idx = 0

        for para in paragraphs:
            para_len = len(para)
            if chunk and (chunk_len + para_len > max_chars):
                # flush chunk
                s = section.copy()
                s['content'] = '\n\n'.join(chunk)
                s['chunk_number'] = chunk_idx
                s['is_split'] = True
                # append a suffix to the section number so chunks remain unique but searchable
                s['section_number'] = f"{section['section_number']}.{chunk_idx}"
                result.append(s)
                chunk_idx += 1
                chunk = [para]
                chunk_len = para_len + 2
            else:
                chunk.append(para)
                chunk_len += para_len + 2

        if chunk:
            s = section.copy()
            s['content'] = '\n\n'.join(chunk)
            s['chunk_number'] = chunk_idx
            s['is_split'] = True if chunk_idx > 0 else False
            s['section_number'] = f"{section['section_number']}.{chunk_idx}" if chunk_idx > 0 else section['section_number']
            result.append(s)

    return result


# Enrichment
def extract_tax_keywords(text: str) -> List[str]:
    patterns = [
        r'\bpenalty\b', r'\bpenalties\b', r'\brelief\b', r'\babatement\b',
        r'\breasonable cause\b', r'\bIRC\b', r'\bInternal Revenue Code\b',
        r'\bform \d+\b', r'\btaxpayer\b', r'\bassessments?\b',
        r'\bstatute\b', r'\bregulation\b', r'\bcompliance\b'
    ]
    found = set()
    for p in patterns:
        for m in re.finditer(p, text, flags=re.IGNORECASE):
            found.add(m.group(0))
    return sorted(found)


def create_breadcrumb(section: Dict, document_metadata: Dict) -> str:
    parts = [
        document_metadata.get('part', ''),
        document_metadata.get('title', ''),
        section.get('full_title', '')
    ]
    return " > ".join([p for p in parts if p])


def enrich_section(section: Dict, document_metadata: Dict) -> Dict:
    """
    Add summary, keywords, NER entities, and breadcrumb metadata to the section record.
    """
    content = section.get('content', '') or ''
    enriched = dict(section)  # shallow copy

    # attach document metadata
    enriched['document_metadata'] = document_metadata
    
    section_num = section.get("section_number", "")
    full_title = section.get("full_title", "") or section.get("section_title", "")
    # Put important metadata first (helps embedding match short queries)
    prefix = " | ".join([p for p in [document_metadata.get("part",""), section_num, full_title] if p])
    enriched['text_for_embedding'] = (prefix + "\n\n" + content).strip()

    # summary: first reasonably long sentence
    sentences = re.split(r'(?<=[\.\?\!])\s+', content)
    summary = ""
    for s in sentences:
        s_clean = s.strip()
        if len(s_clean.split()) >= 6:
            summary = s_clean if len(s_clean) <= 200 else s_clean[:200] + "..."
            break
    enriched['summary'] = summary

    # tax keywords
    enriched['tax_keywords'] = extract_tax_keywords(content)

    # NER (focus on relevant labels)
    entities = []
    try:
        doc = nlp(content)
        for ent in doc.ents:
            if ent.label_ in {"MONEY", "PERCENT", "DATE", "ORG", "LAW"}:
                entities.append({
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char
                })
    except Exception:
        entities = []

    enriched['entities'] = entities
    enriched['breadcrumb'] = create_breadcrumb(section, document_metadata)

    return enriched


# I/O helpers
def save_jsonl(path: str, records: List[Dict]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def upload_to_gcs(records: List[Dict], bucket_name: str, dest_path: str) -> None:
    if not bucket_name:
        raise ValueError("GCS bucket name not configured")
    bucket = gcs_client.bucket(bucket_name)
    blob = bucket.blob(dest_path)
    jsonl_data = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    blob.upload_from_string(jsonl_data, content_type="application/jsonl")
    print(f"Uploaded {len(records)} chunks -> gs://{bucket_name}/{dest_path}")


# Main document pipeline
def process_document(document_data: Dict, source_name: str) -> List[Dict]:
    """
    Process one document:
      - clean
      - extract sections that belong to the document's part only (e.g. '20')
      - merge small sections and split large ones
      - enrich and return chunks
    """
    # Basic metadata
    document_metadata = {
        "source": source_name,
        "part": document_data.get("part", ""),
        "part_name": document_data.get("part_name", ""),
        "title": document_data.get("title", ""),
        "url": document_data.get("url", "")
    }

    raw_content = document_data.get("content", "") or ""
    if not raw_content.strip():
        print(f"Warning: empty content for {source_name}")
        return []

    cleaned = clean_irs_content(raw_content)

    # determine part prefix (e.g., "part20" -> "20")
    part_field = document_metadata.get("part", "") or ""
    m = re.search(r"\d+", part_field)
    part_prefix = m.group(0) if m else None

    # extract sections — only those beginning with the part prefix (if available)
    sections = extract_section_hierarchy(cleaned, part_prefix=part_prefix)
    if not sections:
        print(f"Warning: no matching sections found for {source_name} (part={part_prefix})")
        return []

    print(f"  Found {len(sections)} matching sections in {source_name}")

    # merge small and split large
    sections = merge_small_sections(sections, min_chars=200)
    sections = split_large_sections(sections, max_chars=2000)

    print(f"  After merge/split: {len(sections)} final chunks")

    # enrich
    chunks = []
    for i, sec in enumerate(sections):
        enriched = enrich_section(sec, document_metadata)
        enriched['chunk_id'] = f"{source_name}::section_{i}"
        chunks.append(enriched)

    return chunks


# Pipeline entrypoint
def main():
    print("Loading IRS documents from GCS...")
    docs = load_json_from_gcs(BUCKET_NAME, prefix="irm/")  # returns list of (path, data)
    print(f"Loaded {len(docs)} documents")

    all_chunks: List[Dict] = []

    for source_name, document_data in docs:
        print(f"\nProcessing source: {source_name}")
        if isinstance(document_data, list):
            # file contains multiple documents
            for idx, subdoc in enumerate(document_data):
                subname = f"{source_name}_{idx}"
                chunks = process_document(subdoc, subname)
                all_chunks.extend(chunks)
        else:
            chunks = process_document(document_data, source_name)
            all_chunks.extend(chunks)

    print("\nProcessing complete.")
    print(f"Total chunks: {len(all_chunks)}")
    if all_chunks:
        lengths = [len(c.get('content', '')) for c in all_chunks]
        print(f"Avg length: {sum(lengths) / len(lengths):.0f}, min: {min(lengths)}, max: {max(lengths)}")

    # save locally and upload
    save_jsonl(LOCAL_OUT, all_chunks)
    print(f"Saved local JSONL -> {LOCAL_OUT}")

    if BUCKET_NAME:
        upload_to_gcs(all_chunks, BUCKET_NAME, GCS_OUT)

    print("Done.")


if __name__ == "__main__":
    main()
