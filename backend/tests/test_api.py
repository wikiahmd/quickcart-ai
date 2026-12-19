"""Tests for the Mini RAG API.

These tests do NOT call Gemini. We replace the two AI functions (embed and
generate) with fake ones, so the tests are fast, free and work offline.
Run with:  pytest -v   (from inside the backend folder)
"""
import hashlib
import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import main  # noqa: E402


def fake_embed(texts):
    """Bag-of-words vectors: texts that share words get similar vectors."""
    vecs = np.zeros((len(texts), 256), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.lower().split():
            idx = int(hashlib.md5(word.strip(".,?!").encode()).hexdigest(), 16) % 256
            vecs[row, idx] += 1
    vecs += 1e-6
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def fake_generate(prompt):
    return "FAKE ANSWER"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.store, "embed", fake_embed)
    monkeypatch.setattr(main.store, "generate", fake_generate)
    main.store.chunks, main.store.vectors = [], None
    with TestClient(main.app) as c:  # "with" runs the startup code, which loads data/
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_starter_documents_loaded(client):
    titles = [d["title"] for d in client.get("/documents").json()]
    assert "quickcart-policies" in titles


def test_add_document(client):
    r = client.post("/documents", json={"title": "hours", "text": "The shop is open from 10 am to 8 pm every day except Sunday."})
    assert r.status_code == 201
    assert r.json()["chunks_added"] == 1


def test_ask_returns_answer_and_sources(client):
    r = client.post("/ask", json={"question": "How many days do I have to return an item?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "FAKE ANSWER"
    assert body["sources"][0]["title"] == "quickcart-policies"


def test_question_too_short_is_rejected(client):
    r = client.post("/ask", json={"question": "hi"})
    assert r.status_code == 422  # Pydantic validation error


def test_delete_missing_document_gives_404(client):
    r = client.delete("/documents/does-not-exist")
    assert r.status_code == 404


def test_upload_rejects_wrong_file_type(client):
    r = client.post("/upload", files={"file": ("photo.jpg", b"not really an image", "image/jpeg")})
    assert r.status_code == 400


def test_upload_txt_file(client):
    content = b"Our warranty covers electronics for 6 months from the date of delivery."
    r = client.post("/upload", files={"file": ("warranty.txt", content, "text/plain")})
    assert r.status_code == 201
    assert r.json()["title"] == "warranty"
