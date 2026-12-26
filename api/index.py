"""Lightweight FastAPI backend for the Vercel-compatible Hybrid RAG app.

Serves:
- GET  /            -> Static frontend (public/index.html) when running locally
- GET  /api/health  -> Service & knowledge base health check
- GET  /api/chunks  -> Pre-chunked PDF contents for local/browser retrieval
- POST /api/upload  -> Parse and chunk uploaded PDFs with pypdf
- DELETE /api/docs/{filename} -> Remove a document from the active store
- POST /api/chat    -> Online Cloud Mode RAG using BM25 + Gemini (google-genai)
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
PUBLIC_DIR = BASE_DIR / "public"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K_CHUNKS = 4
FALLBACK_ANSWER = "I cannot find this information in your documents."
ALLOWED_GEMINI_MODELS = {"gemini-2.5-flash", "gemini-2.5-pro"}

STRICT_SYSTEM_PROMPT = f"""You are a high-precision, strictly grounded document assistant.
Follow these rules without exception:
1. Answer ONLY using facts explicitly stated in the <context> excerpts provided.
2. NEVER use outside knowledge, guess, or extrapolate beyond the provided context.
3. Cite the exact document name and page number in the format [filename.pdf, Page X] for EVERY factual claim.
4. If the provided context does not contain enough information to answer the question, reply with exactly:
"{FALLBACK_ANSWER}"
"""

app = FastAPI(title="Offline-First Hybrid RAG API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache of chunks per filename (seeded from ./docs on cold start).
_DOC_CHUNKS_STORE: dict[str, list[dict[str, Any]]] | None = None


class ChunkPayload(BaseModel):
    """Serialized chunk schema shared between frontend and backend."""

    chunk_id: str
    source: str
    page: int
    text: str


class ChatRequest(BaseModel):
    """Payload for Online Cloud Mode /api/chat requests."""

    question: str = Field(..., min_length=1)
    model: str = Field(default="gemini-2.5-flash")
    api_key: str = Field(default="")
    chunks: Optional[list[ChunkPayload]] = Field(default=None)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return re.findall(r"[a-z0-9]+", text.lower())


def recursive_split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text cleanly along paragraph/line/sentence boundaries."""
    cleaned = re.sub(r"\s+\n", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(segment: str, sep_idx: int) -> list[str]:
        if len(segment) <= chunk_size or sep_idx >= len(separators):
            return [segment]

        sep = separators[sep_idx]
        parts = list(segment) if sep == "" else segment.split(sep)
        if len(parts) == 1:
            return _split(segment, sep_idx + 1)

        chunks: list[str] = []
        current = ""
        for idx, part in enumerate(parts):
            piece = part if sep == "" else (
                f"{part}." if (sep == ". " and idx < len(parts) - 1) else part
            )
            joiner = "" if sep == "" else (" " if sep == ". " else sep)
            candidate = (
                f"{current}{joiner}{piece}".strip()
                if current
                else piece.strip()
            )
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(piece.strip()) > chunk_size:
                    chunks.extend(_split(piece.strip(), sep_idx + 1))
                    current = ""
                else:
                    current = piece.strip()
        if current:
            chunks.append(current)
        return chunks

    raw_pieces = _split(cleaned, 0)
    if chunk_overlap <= 0 or len(raw_pieces) <= 1:
        return [p for p in raw_pieces if p.strip()]

    overlapped: list[str] = []
    for idx, piece in enumerate(raw_pieces):
        if idx == 0:
            overlapped.append(piece)
            continue
        prev = raw_pieces[idx - 1]
        tail = prev[-chunk_overlap:].lstrip()
        merged = f"{tail} {piece}".strip() if tail else piece
        if len(merged) > chunk_size + chunk_overlap:
            merged = merged[-(chunk_size + chunk_overlap) :].lstrip()
        overlapped.append(merged)
    return [p for p in overlapped if p.strip()]


def extract_chunks_from_pdf_bytes(pdf_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Extract text per page from PDF bytes and chunk with source/page metadata."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks: list[dict[str, Any]] = []
    counter = 0

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        if not raw_text.strip():
            continue
        for chunk_text in recursive_split_text(raw_text):
            chunks.append(
                {
                    "chunk_id": f"{filename}::p{page_idx}::c{counter}",
                    "source": filename,
                    "page": page_idx,
                    "text": chunk_text,
                }
            )
            counter += 1
    return chunks


def get_store() -> dict[str, list[dict[str, Any]]]:
    """Lazily load and cache chunks from bundled PDFs in ./docs."""
    global _DOC_CHUNKS_STORE
    if _DOC_CHUNKS_STORE is not None:
        return _DOC_CHUNKS_STORE

    store: dict[str, list[dict[str, Any]]] = {}
    if DOCS_DIR.exists():
        for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
            try:
                store[pdf_path.name] = extract_chunks_from_pdf_bytes(
                    pdf_path.read_bytes(), pdf_path.name
                )
            except Exception:
                continue
    _DOC_CHUNKS_STORE = store
    return _DOC_CHUNKS_STORE


def flatten_store(store: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Flatten per-file chunk dictionary into an ordered chunk list."""
    all_chunks: list[dict[str, Any]] = []
    for filename in sorted(store.keys()):
        all_chunks.extend(store[filename])
    return all_chunks


def retrieve_top_chunks_bm25(
    question: str,
    chunks: list[dict[str, Any]],
    top_k: int = TOP_K_CHUNKS,
) -> list[dict[str, Any]]:
    """Rank chunks using BM25Okapi and return the top_k most relevant chunks."""
    if not chunks:
        return []

    corpus_tokens = [tokenize(c["text"]) for c in chunks]
    query_tokens = tokenize(question)
    if not query_tokens:
        return []

    bm25 = BM25Okapi(corpus_tokens)
    raw_scores = bm25.get_scores(query_tokens)
    max_score = float(max(raw_scores)) if len(raw_scores) > 0 else 0.0
    if max_score <= 0.0:
        return []

    scored = []
    for chunk, score in zip(chunks, raw_scores):
        score_val = float(score)
        norm_score = (score_val / max_score) if max_score > 0 else 0.0
        scored.append(
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": round(norm_score, 4),
                "raw_score": score_val,
            }
        )

    scored.sort(key=lambda item: item["raw_score"], reverse=True)
    return scored[:top_k]


def format_context_blocks(evidence: list[dict[str, Any]]) -> str:
    """Format top chunks with explicit filename and page headers."""
    blocks = []
    for idx, item in enumerate(evidence, start=1):
        blocks.append(
            f"[Chunk {idx} | Source: {item['source']} | Page {item['page']}]\n{item['text']}"
        )
    return "\n\n---\n\n".join(blocks)


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve static frontend when running FastAPI directly."""
    index_path = PUBLIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="public/index.html not found")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Return service status and current indexed document/chunk counts."""
    store = get_store()
    all_chunks = flatten_store(store)
    return {
        "status": "ok",
        "docs_count": len(store),
        "chunk_count": len(all_chunks),
        "files": sorted(store.keys()),
    }


@app.get("/api/chunks")
async def list_chunks() -> dict[str, Any]:
    """Return all chunks from the active store for offline browser retrieval."""
    store = get_store()
    all_chunks = flatten_store(store)
    file_summary = [
        {"name": name, "chunks": len(store[name])}
        for name in sorted(store.keys())
    ]
    return {"files": file_summary, "chunks": all_chunks}


@app.post("/api/upload")
async def upload_pdfs(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Parse uploaded PDFs into chunks and add them to the active knowledge base."""
    store = get_store()
    uploaded_summary: list[dict[str, Any]] = []
    new_chunks: list[dict[str, Any]] = []

    for upload in files:
        safe_name = Path(upload.filename or "").name
        if not safe_name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{safe_name}'. Only PDF files are allowed.",
            )
        pdf_bytes = await upload.read()
        try:
            chunks = extract_chunks_from_pdf_bytes(pdf_bytes, safe_name)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to parse PDF '{safe_name}': {exc}",
            ) from exc

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=f"No extractable text found in '{safe_name}'.",
            )

        store[safe_name] = chunks
        new_chunks.extend(chunks)
        uploaded_summary.append({"name": safe_name, "chunks": len(chunks)})

        # Best-effort persist locally; silently skip on read-only serverless FS.
        try:
            DOCS_DIR.mkdir(parents=True, exist_ok=True)
            (DOCS_DIR / safe_name).write_bytes(pdf_bytes)
        except OSError:
            pass

    all_chunks = flatten_store(store)
    return {
        "uploaded": uploaded_summary,
        "new_chunks": new_chunks,
        "total_chunks": len(all_chunks),
        "files": [
            {"name": name, "chunks": len(store[name])}
            for name in sorted(store.keys())
        ],
    }


@app.delete("/api/docs/{filename}")
async def delete_document(filename: str) -> dict[str, Any]:
    """Remove a PDF from the active knowledge base."""
    safe_name = Path(filename).name
    store = get_store()
    if safe_name not in store:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found")

    del store[safe_name]
    try:
        target = DOCS_DIR / safe_name
        if target.exists():
            target.unlink()
    except OSError:
        pass

    return {
        "deleted": safe_name,
        "files": [
            {"name": name, "chunks": len(store[name])}
            for name in sorted(store.keys())
        ],
    }


@app.post("/api/chat")
async def cloud_chat(payload: ChatRequest) -> dict[str, Any]:
    """Online Cloud Mode Q&A via BM25 retrieval + Gemini API."""
    api_key = payload.api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Missing Gemini API Key. Enter your key in Online Mode settings.",
        )

    model_name = payload.model.strip() or "gemini-2.5-flash"
    if model_name not in ALLOWED_GEMINI_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported Gemini model '{model_name}'.",
        )

    if payload.chunks is not None:
        active_chunks = [c.model_dump() for c in payload.chunks]
    else:
        active_chunks = flatten_store(get_store())

    if not active_chunks:
        return {
            "answer": FALLBACK_ANSWER,
            "evidence": [],
            "mode": "online",
            "model": model_name,
        }

    evidence = retrieve_top_chunks_bm25(payload.question, active_chunks, TOP_K_CHUNKS)
    if not evidence:
        return {
            "answer": FALLBACK_ANSWER,
            "evidence": [],
            "mode": "online",
            "model": model_name,
        }

    context_text = format_context_blocks(evidence)
    user_prompt = (
        f"<context>\n{context_text}\n</context>\n\n"
        f"Question: {payload.question}\n\n"
        "Answer using ONLY the context above and cite [filename.pdf, Page X] "
        "for every factual claim."
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=STRICT_SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        answer_text = (response.text or "").strip() or FALLBACK_ANSWER
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API request failed: {exc}",
        ) from exc

    clean_evidence = [
        {
            "rank": idx,
            "source": item["source"],
            "page": item["page"],
            "score": item["score"],
            "text": item["text"],
        }
        for idx, item in enumerate(evidence, start=1)
    ]

    return {
        "answer": answer_text,
        "evidence": clean_evidence,
        "mode": "online",
        "model": model_name,
    }
