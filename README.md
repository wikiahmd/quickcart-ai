# Mini RAG API

Ask questions about your own documents. A FastAPI backend retrieves the most relevant chunks with Gemini embeddings and answers with a Gemini chat model. A one-page HTML frontend talks to the API.

Live frontend: (paste your Vercel/Netlify link)
Live API docs: (paste your Railway link)/docs

## Tech stack

- Backend: Python, FastAPI, Pydantic, Uvicorn
- AI: Google Gemini API (embeddings + chat), NumPy cosine-similarity search
- Frontend: HTML, CSS, JavaScript (fetch)
- Testing: pytest, Postman
- Deployment: Railway (backend), Vercel or Netlify (frontend)

## Project structure

```
rag-api-activity/
├── backend/
│   ├── main.py            # FastAPI app and endpoints
│   ├── rag.py             # chunking, embeddings, search, answer
│   ├── schemas.py         # Pydantic request/response models
│   ├── data/              # .txt/.md files loaded at startup
│   ├── tests/test_api.py  # 8 tests, no API key needed
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── index.html
└── Mini-RAG-API.postman_collection.json
```

## Run locally

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate     Mac/Linux: source venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env               # Mac/Linux: cp .env.example .env
# open .env and paste your Gemini API key
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs. Then open `frontend/index.html` in your browser.

Run the tests: `pytest -v` (inside the backend folder).

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | /health | Status, number of documents and chunks |
| GET | /documents | List loaded documents |
| POST | /documents | Add a document from JSON `{title, text}` |
| POST | /upload | Upload a .txt, .md or .pdf file |
| DELETE | /documents/{title} | Remove a document |
| POST | /ask | Ask a question `{question, top_k}` |

## Limitations

- Documents are kept in memory. Anything added through the API is lost when the server restarts; only files in `backend/data/` come back.
- No login, so anyone with the URL can add or delete documents.
- Answers are only as good as the documents and the retrieved chunks.
