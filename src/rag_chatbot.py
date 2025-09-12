#!/usr/bin/env python3
"""
rag_chatbot.py

A straightforward, human-readable RAG chatbot for IRS guidance.

Purpose:
 - Load a sectioned Chroma DB (embedded with Vertex AI embeddings).
 - Retrieve relevant sections using a hybrid strategy.
 - Use a Google generative model to answer questions restricted to supplied
   context, and return confidence + source metadata.

Usage:
  python src/rag_chatbot.py --chroma-dir data/chroma_db_sectioned
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import textwrap
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timezone
from dotenv import load_dotenv

# External deps (kept as in your original)
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains.llm import LLMChain
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_vertexai import VertexAIEmbeddings

# config & env
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_LOCATION = os.getenv("GCP_LOCATION", "us-central1")

if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is required in environment variables")

# initialize Vertex AI once
# vertexai.init(project=GCP_PROJECT_ID, location=GCP_LOCATION)

# logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("rag-chatbot")

# helpers
NUMBERED_PART_RE = re.compile(r"\b(\d+)(?:\.\d+)*\b")
SECTION_HEADING_RE = re.compile(r"\b\d+(?:\.\d+)+\b")

def now_iso() -> str:
    """Return current UTC time in ISO 8601 format with 'Z' suffix."""
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

# query processing
class QueryProcessor:
    """Utilities for extracting hints from a user's question."""
    
    @staticmethod
    def extract_section_from_text(text: str) -> Optional[str]:
        """
        Return the first dotted-section token found, e.g. "20.1.5" or "20.1.5(2)" -> "20.1.5"
        """
        if not text:
            return None
        m = re.search(r"\b(\d+(?:\.\d+)+)", text)
        if m:
            return m.group(1)
        return None

    @staticmethod
    def extract_part_from_text(text: str) -> Optional[str]:
        """
        Try to find an IRM 'part' hint in the user's text.
        Examples:
            "IRM 20.1.1" -> "part20"
            "part 20" -> "part20"
            "20.1.1" -> "part20"
        """
        if not text:
            return None
        t = text.lower()

        # IRM: "irm 20.1.1" or "irm: 20"
        m = re.search(r"irm[\s:]*([0-9]+(?:\.[0-9]+)*)", t)
        if m:
            return f"part{m.group(1).split('.')[0]}"

        # "part 20" / "part-20"
        m = re.search(r"part[\s\-]*([0-9]+)", t)
        if m:
            return f"part{m.group(1)}"

        # plain section number like "20.1" or "20.1.1"
        m = re.search(r"\b([0-9]+)\.[0-9]+(?:\.[0-9]+)?\b", t)
        if m:
            return f"part{m.group(1)}"

        return None

    @staticmethod
    def extract_tax_concepts(text: str) -> List[str]:
        """Return detected tax concept keywords (simple rule-based extraction)."""
        if not text:
            return []
        patterns = [
            r"\bpenalty\b", r"\bpenalties\b", r"\babatement\b", r"\brelief\b",
            r"\breasonable cause\b", r"\bfirst time abate\b", r"\bfta\b",
            r"\bfailure to file\b", r"\bftf\b", r"\bfailure to pay\b",
            r"\bftp\b", r"\bestimated tax\b", r"\bunderpayment\b",
            r"\binnocent spouse\b", r"\boffer in compromise\b", r"\boic\b",
            r"\binstallment agreement\b"
        ]
        found = set()
        for p in patterns:
            for m in re.finditer(p, text, flags=re.IGNORECASE):
                found.add(m.group(0))
        return sorted(found)

    @staticmethod
    def enhance_query(text: str) -> str:
        """Return an enhanced query string that includes detected concepts."""
        concepts = QueryProcessor.extract_tax_concepts(text)
        if concepts:
            return f"{text} (related concepts: {', '.join(concepts)})"
        return text

# retrieval
class EnhancedRetriever:
    """
    Hybrid retrieval and simple re-ranking.
    Uses Chromadb similarity_search_with_score as the underlying primitive.
    """

    def __init__(self, chroma: Chroma):
        self.chroma = chroma

    def retrieve_with_hybrid_strategy(
        self,
        query: str,
        k: int = 6,
        part_filter: Optional[str] = None,
        section_filter: Optional[str] = None,  
        diversity_threshold: float = 0.7,
        debug: bool = False,
    ) -> List[Tuple[Document, float, str]]:
        """
        Steps:
         1) If part_filter is present, do a part-scoped search first.
         2) Do a broader global search (more candidates).
         3) Optionally do a concept-enhanced search to capture related docs.
         4) Merge, deduplicate, re-rank and ensure some section diversity.
        """

        candidates: List[Tuple[Document, float, str]] = []

        if section_filter:
            try:
                # Many Chroma wrappers accept 'filter' or 'where' param.
                try:
                    sec_hits = self.chroma.similarity_search_with_score(query, k=k, filter={"section_number": section_filter})
                except TypeError:
                    # fallback if wrapper expects 'where'
                    sec_hits = self.chroma.similarity_search_with_score(query, k=k, where={"section_number": section_filter})
                # If any exact matches, return them immediately (they're high precision)
                if sec_hits:
                    if debug:
                        logger.debug("Exact-section hits (%s): %d", section_filter, len(sec_hits))
                    return [(d, s, f"section:{section_filter}") for d, s in sec_hits]
            except Exception as ex:
                logger.debug("Exact-section metadata search failed (continuing): %s", ex)
        
        # Part-scoped search (prefer local, narrowly scoped docs)
        if part_filter:
            try:
                part_hits = self.chroma.similarity_search_with_score(query, k=k, filter={"part": part_filter})
                candidates.extend([(d, s, f"part:{part_filter}") for d, s in part_hits])
                if debug:
                    logger.debug("Part-scoped hits: %d", len(part_hits))
            except Exception as ex:
                logger.warning("Part-scoped search failed: %s", ex)

        # Global search (wider net)
        try:
            global_hits = self.chroma.similarity_search_with_score(query, k=k * 2)
            for d, s in global_hits:
                if not self._already_seen(d, candidates):
                    candidates.append((d, s, "global"))
            if debug:
                logger.debug("Global hits: %d", len(global_hits))
        except Exception as ex:
            logger.warning("Global search failed: %s", ex)

        # Concept-enhanced (mild penalty to avoid overpowering)
        enhanced_query = QueryProcessor.enhance_query(query)
        if enhanced_query != query:
            try:
                concept_hits = self.chroma.similarity_search_with_score(enhanced_query, k=k)
                for d, s in concept_hits:
                    if not self._already_seen(d, candidates):
                        candidates.append((d, s * 0.9, "concept"))
                if debug:
                    logger.debug("Concept hits: %d", len(concept_hits))
            except Exception as ex:
                logger.warning("Concept search failed: %s", ex)

        # Re-rank and diversify
        final = self._rerank_and_diversify(candidates, k=k, diversity_threshold=diversity_threshold)

        if debug:
            self._debug_print(final)

        return final

    @staticmethod
    def _already_seen(doc: Document, candidates: List[Tuple[Document, float, str]]) -> bool:
        """Simple content overlap check to avoid exact duplicates."""
        for existing_doc, _, _ in candidates:
            if EnhancedRetriever._jaccard_sim(existing_doc.page_content or "", doc.page_content or "") > 0.85:
                return True
        return False

    @staticmethod
    def _jaccard_sim(a: str, b: str) -> float:
        """Very small Jaccard on word tokens for dedupe purposes."""
        if not a or not b:
            return 0.0
        A = set(a.lower().split()[:200])
        B = set(b.lower().split()[:200])
        if not A or not B:
            return 0.0
        return len(A & B) / len(A | B)

    def _rerank_and_diversify(
        self,
        items: List[Tuple[Document, float, str]],
        k: int,
        diversity_threshold: float,
    ) -> List[Tuple[Document, float, str]]:
        """
        Basic re-rank: sort by score (ascending if lower is better),
        then pick up to k while encouraging different base sections.
        """
        if not items:
            return []

        # sort by score (the chroma client returns distance-like numbers in many setups)
        items_sorted = sorted(items, key=lambda t: t[1])

        picked: List[Tuple[Document, float, str]] = []
        seen_base_sections = set()

        for doc, score, tag in items_sorted:
            if len(picked) >= k:
                break

            section_num = (doc.metadata or {}).get("section_number", "")
            base_section = section_num.split(".")[0] if section_num else ""

            # allow either new base section or very high relevance
            if base_section not in seen_base_sections or score < 0.3:
                picked.append((doc, score, tag))
                if base_section:
                    seen_base_sections.add(base_section)

        return picked

    @staticmethod
    def _debug_print(results: List[Tuple[Document, float, str]]):
        logger.debug("Retrieved %d docs:", len(results))
        for i, (doc, score, tag) in enumerate(results, start=1):
            meta = doc.metadata or {}
            logger.debug(
                " %d) score=%.4f tag=%s part=%s section=%s title=%s",
                i,
                score,
                tag,
                meta.get("part"),
                meta.get("section_number"),
                meta.get("full_title") or meta.get("title"),
            )

# response generation
class ResponseGenerator:
    """
    Uses a ChatGoogleGenerativeAI LLM to produce an answer constrained to the
    supplied context. Also computes a simple confidence score.
    """

    def __init__(self, model: str = "gemini-1.5-flash", temperature: float = 0.1):
        self.llm = ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=GOOGLE_API_KEY)
        self.prompt = self._make_prompt()

    def _make_prompt(self) -> PromptTemplate:
        template = textwrap.dedent(
            """
            You are an expert IRS tax guidance assistant. Answer using ONLY the provided CONTEXT.
            If the context does not contain the answer, say: "I don't have information about this in the provided IRS manual sections."

            CONTEXT:
            {context}

            USER QUESTION:
            {question}

            INSTRUCTIONS:
             - Answer directly and cite applicable sections in square brackets, e.g. [Section 20.1.5.1].
             - If multiple conditions apply, enumerate them clearly.
             - If information is partial, say what is missing.

            ANSWER:
            """
        ).strip()

        return PromptTemplate(input_variables=["context", "question"], template=template)

    def build_context(self, results: List[Tuple[Document, float, str]], max_chars_per_doc: int = 1500) -> str:
        """Turn retrieved docs into a concatenated context block for the LLM."""
        parts = []
        for idx, (doc, score, tag) in enumerate(results, start=1):
            meta = doc.metadata or {}
            sect = meta.get("section_number") or f"unknown-{idx}"
            title = meta.get("full_title") or meta.get("title") or ""
            part = meta.get("part") or ""
            url = meta.get("doc_url") or meta.get("doc_url_string") or meta.get("doc_doc_url") or meta.get("url") or ""
            header = f"== {sect}{(' — ' + title) if title else ''}{(' (' + part + ')') if part else ''} =="
            if url:
                header += f"\nSOURCE: {url}"
            # show a short summary if present (helps quick Qs)
            summary = (meta.get("summary") or "")[:500]
            content = (doc.page_content or "")[:max_chars_per_doc]
            if summary:
                parts.append(header + "\nSUMMARY: " + summary + "\n\n" + content)
            else:
                parts.append(header + "\n" + content)

        return "\n\n".join(parts)

    def generate(self, question: str, results: List[Tuple[Document, float, str]]) -> Dict[str, Any]:
        """Run the LLM and return structured output with confidence and sources."""
        if not results:
            return {
                "answer": "I don't have relevant information in the IRS manual sections available to me.",
                "confidence": 0.0,
                "sources": [],
                "sections_referenced": [],
                "retrieval_strategy_used": [],
            }

        context = self.build_context(results)
        chain = LLMChain(llm=self.llm, prompt=self.prompt)
        raw = chain.run({"context": context, "question": question})
        answer = self._to_text(raw)

        # convert similarity/distance scores to a rough confidence estimate:
        avg_score = sum(score for _, score, _ in results) / len(results)
        confidence = clamp01((1.0 - float(avg_score)) * 1.2)

        sources = [
            {
                "title": (doc.metadata or {}).get("full_title") or (doc.metadata or {}).get("title") or "Unknown",
                "url": (doc.metadata or {}).get("url", ""),
                "part": (doc.metadata or {}).get("part", ""),
                "section": (doc.metadata or {}).get("section_number", ""),
            }
            for doc, _, _ in results
        ]
        sections = list({(doc.metadata or {}).get("section_number", "") for doc, _, _ in results if (doc.metadata or {}).get("section_number")})

        strategies = [strategy for _, _, strategy in results]

        return {
            "answer": answer,
            "confidence": confidence,
            "sources": sources,
            "sections_referenced": sections,
            "retrieval_strategy_used": strategies,
        }

    @staticmethod
    def _to_text(raw) -> str:
        if raw is None:
            return ""
        # LLMChain.run often returns a string; safeguard for other forms.
        if isinstance(raw, str):
            return raw.strip()
        if hasattr(raw, "content"):
            return str(raw.content).strip()
        if isinstance(raw, dict) and "text" in raw:
            return str(raw["text"]).strip()
        return str(raw).strip()

# top-level chatbot 
class IRSRagChatbot:
    """
    Thin orchestration layer:
     - load chroma
     - retrieve using EnhancedRetriever
     - generate answers using ResponseGenerator
     - maintain simple conversation history
    """

    def __init__(self, chroma_dir: str = "data/chroma_db_sectioned", model: str = "gemini-1.5-flash", temperature: float = 0.1):
        self.chroma_dir = chroma_dir
        self.chroma = self._load_chroma()
        self.retriever = EnhancedRetriever(self.chroma)
        self.generator = ResponseGenerator(model=model, temperature=temperature)
        self.history: List[Dict[str, Any]] = []

    def _load_chroma(self) -> Chroma:
        """Load the chroma DB with VertexAI embeddings (single-line helper)."""
        embeddings = VertexAIEmbeddings(model_name="text-embedding-005")
        return Chroma(persist_directory=self.chroma_dir, embedding_function=embeddings)

    def ask(self, question: str, top_k: int = 6, part_hint: Optional[str] = None, debug: bool = False) -> Dict[str, Any]:
        """Handle a user question end-to-end and record the exchange in history."""
        if not question:
            return {"answer": "", "confidence": 0.0, "sources": [], "sections_referenced": []}
        
        part_hint = part_hint or QueryProcessor.extract_part_from_text(question)
        section_hint = QueryProcessor.extract_section_from_text(question)
        results = self.retriever.retrieve_with_hybrid_strategy(
            query=question,
            k=top_k,
            part_filter=part_hint,
            section_filter=section_hint,
            debug=debug,
        )

        response = self.generator.generate(question, results)

        self.history.append({
            "timestamp": now_iso(),
            "question": question,
            "part_hint": part_hint,
            "response": response,
        })
        return response

    def format_for_display(self, response: Dict[str, Any]) -> str:
        """Pretty-format the chatbot response for a terminal display."""
        lines = []
        lines.append("=== ANSWER ===\n")
        lines.append(response.get("answer", ""))
        lines.append("\n")
        lines.append(f"=== CONFIDENCE: {response.get('confidence', 0.0):.1%} ===\n")

        sources = response.get("sources", [])
        if sources:
            lines.append("=== SOURCES ===")
            for i, s in enumerate(sources, 1):
                title = s.get("title", "Unknown")
                sec = s.get("section")
                url = s.get("url")
                line = f"{i}. {title}"
                if sec:
                    line += f" (Section {sec})"
                lines.append(line)
                if url:
                    lines.append(f"   URL: {url}")
        return "\n".join(lines)

# CLI / interactive
def parse_args():
    p = argparse.ArgumentParser(description="IRS RAG Chatbot (section-based retrieval)")
    p.add_argument("--chroma-dir", type=str, default="data/chroma_db_sectioned", help="chroma DB directory")
    p.add_argument("--model", type=str, default="gemini-1.5-flash", help="Gemini model id")
    p.add_argument("--top-k", type=int, default=6, help="how many chunks to consider")
    p.add_argument("--temp", type=float, default=0.1, help="LLM temperature")
    p.add_argument("--part", type=str, default=None, help="force part filter (e.g. part20)")
    p.add_argument("--debug", action="store_true", help="enable debug logging")
    return p.parse_args()

def main():
    args = parse_args()
    if args.debug:
        logger.setLevel(logging.DEBUG)

    try:
        print("Loading IRS RAG Chatbot...")
        bot = IRSRagChatbot(chroma_dir=args.chroma_dir, model=args.model, temperature=args.temp)
        print("Ready. Type 'help' for commands. Press Ctrl+C or type 'quit' to exit.")
    except Exception as ex:
        logger.exception("Failed to initialize chatbot: %s", ex)
        return

    while True:
        try:
            q = input("\nYour question: ").strip()
            if not q:
                continue
            cmd = q.lower().strip()
            if cmd in {"quit", "exit"}:
                print("Goodbye.")
                break
            if cmd == "help":
                print("Commands: help | history | clear | quit\nEnter any question to search the IRS manuals.")
                continue
            if cmd == "history":
                for i, h in enumerate(bot.history[-10:], 1):
                    print(f"{i}. {h['question']} ({h['timestamp']})")
                continue
            if cmd == "clear":
                bot.history.clear()
                print("Conversation history cleared.")
                continue

            print("Searching IRS manual...\n")
            resp = bot.ask(question=q, top_k=args.top_k, part_hint=args.part, debug=args.debug)
            print(bot.format_for_display(resp))
        except KeyboardInterrupt:
            print("\nInterrupted. Exiting.")
            break
        except Exception as ex:
            logger.exception("Error while processing question: %s", ex)
            print("An error occurred. Enable --debug for more details.")

if __name__ == "__main__":
    main()
