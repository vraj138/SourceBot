#!/usr/bin/env python3
"""
create_embeddings.py

Generate embeddings for sectioned IRM chunks and store them in a Chroma DB.

Goals / features:
 - Ensure section numbers and titles are present in both metadata and the text
   that gets embedded (helps exact-match queries like "IRM 20.1.5.13(2)").
 - Batch processing with retries and robust error handling.
 - Post-insert sanity checks (sample lookups) to ensure the DB can retrieve by section number.
 - Save failed chunks for manual inspection.

Usage:
  python src/create_embeddings.py
"""
from __future__ import annotations

import json
import os
import shutil
import zipfile
import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone

from dotenv import load_dotenv
from tqdm import tqdm

# VertexAI & LangChain/Chroma imports
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document

from google.cloud import storage


# Configuration (tweakable)
load_dotenv()

CHUNKS_FILE = os.getenv("CHUNKS_FILE", "data/chunks_sectioned.jsonl")
LOCAL_CHROMA_DIR = os.getenv("LOCAL_CHROMA_DIR", "data/chroma_db_sectioned")
LOCAL_ZIP = os.getenv("LOCAL_ZIP", "data/chroma_db_sectioned.zip")
GCS_ZIP_PATH = os.getenv("GCS_ZIP_PATH", "irm/chroma_db_sectioned.zip")

GCS_BUCKET = os.getenv("GCS_BUCKET_NAME")
GCP_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-005")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_DELAY = float(os.getenv("RETRY_DELAY", "2.0"))

# Sanity-check sample size for validation (controls how many sample queries we run after indexing)
VALIDATION_SAMPLE = int(os.getenv("VALIDATION_SAMPLE", "10"))
VALIDATION_TOP_K = int(os.getenv("VALIDATION_TOP_K", "3"))

# GCS client
if GCP_CREDENTIALS:
    gcs_client = storage.Client.from_service_account_json(GCP_CREDENTIALS)
else:
    gcs_client = storage.Client()


# Small helpers (Exact time)
def now_iso() -> str:
    """Return current UTC time in ISO 8601 format with 'Z' suffix."""
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def ensure_dir(path: str) -> None:
    if not path:
        return
    os.makedirs(path, exist_ok=True)


def load_chunks(file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL chunks; return list of dicts."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Chunks file not found: {file_path}")

    chunks: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                chunks.append(obj)
            except json.JSONDecodeError as e:
                print(f"[warn] Skipping malformed JSONL line {n}: {e}")
    print(f"[info] Loaded {len(chunks)} chunks from {file_path}")
    return chunks


def normalize_section_number(s: Optional[str]) -> str:
    """Normalize a variety of section-number-like strings to a canonical compact form."""
    if not s:
        return ""
    s = str(s).strip()
    # remove leading/trailing punctuation and whitespace, replace spaces, remove trailing dots
    s = s.strip(" .")
    s = s.replace(" ", "")
    # remove surrounding "preamble." variants or "section:" labels
    s = re_sub_once_prefix(s, ("preamble.", "SECTION:", "section:", "sec:", "sec"))
    # collapse multiple dots if any weird characters exist
    s = s.strip()
    return s


def re_sub_once_prefix(s: str, prefixes):
    for p in prefixes:
        if s.lower().startswith(p.lower()):
            return s[len(p) :]
    return s


def flatten_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten document_metadata (if present) and ensure Chroma-friendly metadata types.
    Converts lists -> comma-separated strings, dicts -> json strings (except document_metadata).
    """
    allowed_simple = (str, int, float, bool, type(None))

    out: Dict[str, Any] = {}
    for k, v in (metadata or {}).items():
        if isinstance(v, allowed_simple):
            out[k] = "" if v is None else v
        elif isinstance(v, list):
            # join simple lists; otherwise json-dump
            if all(isinstance(x, (str, int, float, bool)) for x in v):
                out[k] = ", ".join(str(x) for x in v)
            else:
                out[k] = json.dumps(v, ensure_ascii=False)
        elif isinstance(v, dict):
            out[k] = json.dumps(v, ensure_ascii=False)
        else:
            out[k] = str(v)

    return out


def prepare_text_for_embedding(chunk: Dict[str, Any]) -> str:
    """
    Build the actual text we will embed. This prepends the section number & title
    and the breadcrumb to make retrieval by section-number/title robust.

    IMPORTANT: If `chunk` already contains `text_for_embedding` (produced by prepare_data),
    prefer that value (it may be tuned).
    """
    # If upstream already produced a text_for_embedding, use it directly
    if chunk.get("text_for_embedding"):
        return chunk["text_for_embedding"]

    parts: List[str] = []

    section_num = normalize_section_number(chunk.get("section_number") or chunk.get("full_title", ""))
    full_title = chunk.get("full_title", "") or chunk.get("section_title", "") or ""
    if section_num:
        parts.append(f"SECTION: {section_num}")
    if full_title and full_title != section_num:
        parts.append(f"TITLE: {full_title}")

    # Breadcrumb (document context)
    breadcrumb = chunk.get("breadcrumb") or ""
    if breadcrumb:
        parts.append(f"CONTEXT: {breadcrumb}")

    # Summary (if present) first - helps short lookups
    summary = chunk.get("summary", "")
    if summary and len(summary) < 1000:
        parts.append(f"SUMMARY: {summary}")

    # Main content (required)
    content = chunk.get("content", "") or chunk.get("text", "") or ""
    if content:
        parts.append(content)

    # Keywords appended to help catch tax-term queries
    keywords = chunk.get("tax_keywords") or []
    if keywords:
        if isinstance(keywords, list):
            kw = ", ".join(str(x) for x in keywords)
        else:
            kw = str(keywords)
        parts.append(f"KEYWORDS: {kw}")

    return "\n\n".join(p for p in parts if p)


def clean_metadata_for_chroma(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build metadata dict for Chroma. Flatten nested document metadata and ensure
    string-friendly values.
    """
    metadata = {}

    # Prefer explicit fields if present
    section_number_raw = chunk.get("section_number") or chunk.get("full_title") or ""
    metadata["section_number"] = normalize_section_number(section_number_raw)

    for key in ("section_title", "full_title", "chunk_id", "breadcrumb"):
        if key in chunk:
            metadata[key] = chunk.get(key) or ""

    # flatten document_metadata if present
    doc_meta = chunk.get("document_metadata") or {}
    if isinstance(doc_meta, dict):
        for k, v in flatten_metadata(doc_meta).items():
            metadata[f"doc_{k}"] = v

    # other useful fields (if present at top-level)
    for key in ("part", "part_name", "source"):
        if key in chunk:
            metadata[key] = chunk.get(key) or ""

    # any remaining top-level keys that are simple should be included
    for k, v in chunk.items():
        if k in metadata:
            continue
        if k in ("content", "summary", "tax_keywords", "entities", "document_metadata", "text_for_embedding", "text"):
            continue
        # allow simple types
        if isinstance(v, (str, int, float, bool)) or v is None:
            metadata[k] = "" if v is None else v

    # processing metadata
    metadata["indexed_at"] = now_iso()
    return metadata


# Embedding processor
class EmbeddingProcessor:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name
        self.embeddings = None
        self.failed_chunks: List[Dict[str, Any]] = []
        self.stats = {
            "total": 0,
            "success": 0,
            "failed": 0,
            "batches": 0,
            "start": None,
            "end": None,
        }

    def initialize(self) -> bool:
        """Initialize VertexAI embeddings client and do a quick connectivity test."""
        try:
            print(f"[info] Initializing Vertex AI embeddings: {self.model_name}")
            self.embeddings = VertexAIEmbeddings(model_name=self.model_name)
            # small test call
            test = self.embeddings.embed_query("connectivity test")
            assert test is not None
            print("[info] Embeddings initialized")
            return True
        except Exception as e:
            print(f"[error] Could not initialize embeddings: {e}")
            return False

    def _make_doc(self, chunk: Dict[str, Any]) -> Document:
        """Create a LangChain Document ready for Chroma from a chunk dict."""
        # Prefer precomputed embedding text if given, else construct from fields
        text = chunk.get("text_for_embedding") or prepare_text_for_embedding(chunk)
        if not text or not str(text).strip():
            raise ValueError("Empty text after enrichment for chunk: " + str(chunk.get("chunk_id", chunk.get("section_number", "<unknown>"))))
        metadata = clean_metadata_for_chroma(chunk)
        # Ensure a stable id for the chunk
        doc_id = chunk.get("chunk_id") or chunk.get("id") or f"{metadata.get('section_number','')}-{int(time.time()*1000)}"
        # LangChain Document stores metadata; the vector DB wrappers will persist ids based on insertion
        return Document(page_content=text, metadata=metadata)

    def process_batches(self, chunks: List[Dict[str, Any]]) -> bool:
        """Main batching loop. Creates or appends to CHROMA directory."""
        ensure_dir(LOCAL_CHROMA_DIR)

        # remove any existing DB to force a clean rebuild
        if os.path.exists(LOCAL_CHROMA_DIR):
            print(f"[info] Removing existing Chroma directory: {LOCAL_CHROMA_DIR}")
            shutil.rmtree(LOCAL_CHROMA_DIR)

        self.stats["start"] = datetime.utcnow()

        documents_batch: List[Document] = []
        batch_num = 0

        self.stats["total"] = len(chunks)

        for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="batches"):
            batch_num += 1
            batch_chunks = chunks[i : i + BATCH_SIZE]
            documents: List[Document] = []

            for ch in batch_chunks:
                try:
                    doc = self._make_doc(ch)
                    documents.append(doc)
                except Exception as e:
                    print(f"[warn] Skipping chunk {ch.get('chunk_id','?')} : {e}")
                    self.failed_chunks.append(ch)
                    self.stats["failed"] += 1

            if not documents:
                continue

            # Retry logic per batch
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    if batch_num == 1:
                        # create DB from first batch
                        vectordb = Chroma.from_documents(
                            documents=documents,
                            embedding=self.embeddings,
                            persist_directory=LOCAL_CHROMA_DIR,
                        )
                    else:
                        # load existing and add and persist
                        vectordb = Chroma(persist_directory=LOCAL_CHROMA_DIR, embedding_function=self.embeddings)
                        vectordb.add_documents(documents)

                    vectordb.persist()
                    self.stats["success"] += len(documents)
                    self.stats["batches"] += 1
                    print(f"[info] Batch {batch_num} persisted ({len(documents)} docs)")
                    break

                except Exception as e:
                    print(f"[error] Batch {batch_num} attempt {attempt} failed: {e}")
                    if attempt < MAX_RETRIES:
                        print(f"[info] Retrying batch {batch_num} in {RETRY_DELAY}s...")
                        time.sleep(RETRY_DELAY)
                    else:
                        print(f"[error] Batch {batch_num} failed after {MAX_RETRIES} attempts")
                        self.failed_chunks.extend(batch_chunks)
                        self.stats["failed"] += len(batch_chunks)
                        break

        self.stats["end"] = datetime.utcnow()
        return True

    def save_failed(self, out_path: str = "data/failed_chunks.jsonl") -> None:
        if not self.failed_chunks:
            return
        ensure_dir(os.path.dirname(out_path))
        with open(out_path, "w", encoding="utf-8") as fh:
            for c in self.failed_chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"[info] Saved {len(self.failed_chunks)} failed chunks -> {out_path}")

    def stats_summary(self) -> None:
        started = self.stats.get("start")
        ended = self.stats.get("end")
        duration = (ended - started) if started and ended else None
        print("\n=== EMBEDDING STATS ===")
        print(f"Total chunks: {self.stats['total']}")
        print(f"Successful embeds (approx): {self.stats['success']}")
        print(f"Failed chunks: {self.stats['failed']}")
        print(f"Batches processed: {self.stats['batches']}")
        if duration:
            print(f"Duration: {duration}")


# Validation helpers
def validate_index(sample_sections: List[str]) -> None:
    """
    Run a few sample queries against the new DB to ensure the DB returns chunks
    that match the requested section numbers. Prints the top-K matches and metadata.
    """
    if not os.path.exists(LOCAL_CHROMA_DIR):
        print("[warn] Chroma DB not found for validation")
        return

    embeddings = VertexAIEmbeddings(model_name=EMBEDDING_MODEL)
    db = Chroma(persist_directory=LOCAL_CHROMA_DIR, embedding_function=embeddings)

    failures = []
    for sect in sample_sections:
        query_text = f"SECTION: {sect}"
        try:
            results = db.similarity_search_with_score(query_text, k=VALIDATION_TOP_K)
            if results:
                print(f"\n[validate] Query SECTION: {sect} -> top {VALIDATION_TOP_K} matches:")
                matched_any = False
                for rank, (doc, score) in enumerate(results, start=1):
                    meta = doc.metadata or {}
                    matched_section = normalize_section_number(meta.get("section_number") or meta.get("full_title") or "")
                    snippet = doc.page_content[:300].replace("\n", " ")
                    print(f"  {rank}. section_number={matched_section} score={score:.4f} chunk_meta={meta.get('chunk_id') or meta.get('doc_source','-')}")
                    print(f"     snippet: {snippet}...")
                    if matched_section and matched_section.startswith(str(sect).split(".")[0]):
                        matched_any = True
                if not matched_any:
                    failures.append((sect, [normalize_section_number((d.metadata or {}).get("section_number") or "") for d, _ in results]))
            else:
                print(f"[warn] Query {sect} -> no results")
                failures.append((sect, None))
        except Exception as e:
            print(f"[error] Validation query {sect} failed: {e}")
            failures.append((sect, None))

    if failures:
        print(f"[warn] {len(failures)} sample validation queries did not match expectations.")
    else:
        print("[info] Validation sample passed.")

    # clean up loaded DB instance
    try:
        db.persist()
    except Exception:
        pass


# Utility: zip & upload
def zip_chroma_dir(src_dir: str, out_zip: str) -> None:
    if not os.path.exists(src_dir):
        raise FileNotFoundError(f"Chroma dir not found: {src_dir}")
    ensure_dir(os.path.dirname(out_zip))
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(src_dir):
            for fn in files:
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, src_dir)
                zf.write(full, arc)
    size_mb = os.path.getsize(out_zip) / (1024 * 1024)
    print(f"[info] Saved Chroma zip ({size_mb:.1f} MB) -> {out_zip}")


def upload_to_gcs(local_path: str, bucket: str, dest_path: str) -> None:
    if not bucket:
        print("[warn] No GCS bucket configured; skipping upload.")
        return
    bucket_obj = gcs_client.bucket(bucket)
    blob = bucket_obj.blob(dest_path)
    print(f"[info] Uploading {local_path} -> gs://{bucket}/{dest_path}")
    blob.upload_from_filename(local_path)
    print("[info] Upload complete.")


# Main
def main():
    print("=== create_embeddings.py ===")
    start = datetime.utcnow()

    # load chunks
    try:
        chunks = load_chunks(CHUNKS_FILE)
    except Exception as e:
        print(f"[error] Could not load chunks: {e}")
        return

    if not chunks:
        print("[warn] No chunks to index.")
        return

    processor = EmbeddingProcessor(model_name=EMBEDDING_MODEL)
    if not processor.initialize():
        print("[error] Could not initialize embeddings. Exiting.")
        return

    ok = processor.process_batches(chunks)
    processor.stats_summary()
    processor.save_failed()

    if not ok:
        print("[warn] Indexing completed with failures; inspect failed_chunks.jsonl")
    else:
        print("[info] Indexing finished successfully.")

    # Zip and upload the DB
    try:
        zip_chroma_dir(LOCAL_CHROMA_DIR, LOCAL_ZIP)
        upload_to_gcs(LOCAL_ZIP, GCS_BUCKET, GCS_ZIP_PATH)
    except Exception as e:
        print(f"[warn] Could not zip/upload Chroma DB: {e}")

    # Quick validation: sample some section numbers from the dataset
    sample_sections = []
    for c in chunks[:VALIDATION_SAMPLE]:
        sec = normalize_section_number(c.get("section_number") or c.get("full_title", ""))
        if sec:
            sample_sections.append(sec)
    if sample_sections:
        print("[info] Running basic validation queries (sample)...")
        validate_index(sample_sections)

    elapsed = datetime.utcnow() - start
    print(f"[done] Total time: {elapsed}")


if __name__ == "__main__":
    main()
