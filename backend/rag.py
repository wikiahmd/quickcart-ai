"""The RAG part: chunk documents, embed them, search them, and answer with an LLM.

Everything is kept in memory (a Python list and a NumPy array), so there is no
database to set up. The trade-off: when the server restarts, only the files in
the data/ folder are loaded again. Documents added through the API are lost.
"""
import os
from pathlib import Path

import numpy as np

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-flash-latest")

PROMPT_TEMPLATE = """You are a helpful assistant for a small business.
Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I don't know based on the documents I have."
Keep the answer short and mention which document it came from.

Context:
{context}

Question: {question}
Answer:"""


def chunk_text(text: str, chunk_words: int = 120, overlap: int = 30) -> list[str]:
    """Split text into overlapping chunks of roughly `chunk_words` words."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


class RAGStore:
    def __init__(self):
        self.chunks: list[dict] = []          # each item: {"title": ..., "text": ...}
        self.vectors: np.ndarray | None = None  # one row per chunk
        self._client = None

    # ---------- talking to Gemini ----------
    @property
    def client(self):
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file (or Railway variables).")
            from google import genai
            self._client = genai.Client(api_key=api_key)
        return self._client

    def embed(self, texts: list[str]) -> np.ndarray:
        """Turn a list of texts into normalised vectors (one row per text)."""
        vectors = []
        for i in range(0, len(texts), 50):  # send at most 50 texts per request
            result = self.client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i + 50])
            vectors.extend(e.values for e in result.embeddings)
        arr = np.array(vectors, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(model=CHAT_MODEL, contents=prompt)
        return (response.text or "").strip()

    # ---------- managing documents ----------
    def add_document(self, title: str, text: str) -> int:
        self.remove_document(title)  # adding the same title again replaces it
        pieces = chunk_text(text)
        if not pieces:
            return 0
        new_vectors = self.embed(pieces)
        self.chunks.extend({"title": title, "text": p} for p in pieces)
        self.vectors = new_vectors if self.vectors is None else np.vstack([self.vectors, new_vectors])
        return len(pieces)

    def remove_document(self, title: str) -> bool:
        keep = [i for i, c in enumerate(self.chunks) if c["title"] != title]
        if len(keep) == len(self.chunks):
            return False
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else None
        return True

    def list_documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c["title"]] = counts.get(c["title"], 0) + 1
        return [{"title": t, "chunks": n} for t, n in counts.items()]

    def load_folder(self, folder: str = "data") -> int:
        """Load every .txt and .md file in the folder at startup."""
        total = 0
        for path in sorted(Path(folder).glob("*")):
            if path.suffix.lower() in {".txt", ".md"}:
                total += self.add_document(path.stem, path.read_text(encoding="utf-8"))
        return total

    # ---------- retrieval + generation ----------
    def search(self, question: str, top_k: int = 3) -> list[dict]:
        if self.vectors is None:
            return []
        q = self.embed([question])[0]
        scores = self.vectors @ q  # cosine similarity, because all vectors are normalised
        best = np.argsort(scores)[::-1][:top_k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in best]

    def answer(self, question: str, top_k: int = 3) -> tuple[str, list[dict]]:
        sources = self.search(question, top_k)
        if not sources:
            return "No documents are loaded yet. Add one with POST /documents first.", []
        context = "\n\n".join(f"[{s['title']}] {s['text']}" for s in sources)
        answer = self.generate(PROMPT_TEMPLATE.format(context=context, question=question))
        return answer, sources
