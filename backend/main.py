"""Mini RAG API: ask questions about your own documents.

Run locally:   uvicorn main:app --reload
Then open:     http://127.0.0.1:8000/docs
"""
import io
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()  # reads .env on your laptop; on Railway the variables come from the dashboard

from rag import RAGStore  # noqa: E402  (imported after load_dotenv on purpose)
from schemas import (  # noqa: E402
    AddDocumentRequest,
    AddDocumentResponse,
    AskRequest,
    AskResponse,
    DocumentInfo,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag-api")

store = RAGStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts.
    try:
        n = store.load_folder("data")
        log.info("Loaded %d chunks from data/", n)
    except Exception as e:  # the API should still start so /health can tell us what is wrong
        log.error("Could not load starter documents: %s", e)
    yield


app = FastAPI(
    title="Mini RAG API",
    description="Upload documents and ask questions about them. Built with FastAPI and Gemini.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS lets a frontend on another domain (Vercel/Netlify) call this API.
origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def home():
    return {"message": "Mini RAG API is running. Visit /docs to try it."}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "documents": len(store.list_documents()),
        "chunks": len(store.chunks),
        "api_key_set": bool(os.getenv("GEMINI_API_KEY")),
    }


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return store.list_documents()


@app.post("/documents", response_model=AddDocumentResponse, status_code=201)
def add_document(doc: AddDocumentRequest):
    try:
        added = store.add_document(doc.title, doc.text)
    except Exception as e:
        log.error("Embedding failed: %s", e)
        raise HTTPException(status_code=502, detail="Could not embed the document. Check the server logs.")
    return AddDocumentResponse(title=doc.title, chunks_added=added, total_chunks=len(store.chunks))


@app.post("/upload", response_model=AddDocumentResponse, status_code=201)
async def upload_file(file: UploadFile = File(...)):
    name = file.filename or "upload"
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in {"txt", "md", "pdf"}:
        raise HTTPException(status_code=400, detail="Only .txt, .md and .pdf files are allowed.")
    raw = await file.read()
    if len(raw) > 2_000_000:
        raise HTTPException(status_code=413, detail="File is larger than 2 MB.")
    if ext == "pdf":
        from pypdf import PdfReader
        text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)
    else:
        text = raw.decode("utf-8", errors="ignore")
    if len(text.strip()) < 20:
        raise HTTPException(status_code=400, detail="The file has no readable text.")
    title = name.rsplit(".", 1)[0]
    try:
        added = store.add_document(title, text)
    except Exception as e:
        log.error("Embedding failed: %s", e)
        raise HTTPException(status_code=502, detail="Could not embed the document. Check the server logs.")
    return AddDocumentResponse(title=title, chunks_added=added, total_chunks=len(store.chunks))


@app.delete("/documents/{title}")
def delete_document(title: str):
    if not store.remove_document(title):
        raise HTTPException(status_code=404, detail=f"No document called '{title}'.")
    return {"deleted": title, "total_chunks": len(store.chunks)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        answer, sources = store.answer(req.question, req.top_k)
    except Exception as e:
        log.error("Answering failed: %s", e)
        raise HTTPException(status_code=502, detail="The AI model did not respond. Check the server logs.")
    return AskResponse(question=req.question, answer=answer, sources=sources)
