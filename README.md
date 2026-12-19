# QuickCart Assist 🛒✨

**An AI customer-support assistant for QuickCart, a fictional Pakistani online store.** Ask a question in plain English, such as *"How long does a card refund take?"*, and get an answer taken only from the store's policy documents. Every answer shows the passages it came from.

It is built with **RAG (retrieval-augmented generation)**. A FastAPI backend finds the most relevant parts of the documents, and Google Gemini writes the answer from those parts alone. If the answer isn't in the documents, the assistant says so instead of guessing.

🔗 **Live demo:** [https://quickcart-ai-frontend.vercel.app](https://quickcart-ai-frontend.vercel.app)
📘 **Live API docs:** [https://quickcart-ai-production-680afc5c.up.railway.app/docs](https://quickcart-ai-production-680afc5c.up.railway.app/docs)

![QuickCart Assist screenshot](docs/screenshot.png)
<!-- Add a screenshot at docs/screenshot.png, or delete the line above -->

---

## The problem

Support teams answer the same questions every day: how long refunds take, whether cash on delivery is available, what can be returned, when same-day delivery applies. QuickCart Assist answers these instantly from the official policies, and it shows its sources so customers and agents can trust the answer.

## How it works

```
                 ┌──────────────── startup ────────────────┐
 policy docs ──► split into overlapping chunks ──► Gemini embeddings ──► vectors in memory

                 ┌──────────────── each question ──────────┐
 question ──► embed ──► cosine similarity (NumPy) ──► top-k chunks ──► Gemini chat model ──► answer + sources
```

1. **Chunking:** documents in `backend/data/` are split into chunks of about 120 words, with a 30-word overlap.
2. **Embedding:** each chunk becomes a vector with `gemini-embedding-001`.
3. **Retrieval:** the question is embedded too, and the closest `top_k` chunks are found by cosine similarity.
4. **Generation:** the chat model answers using only those chunks. The chunks are returned with the answer as sources.

## Features

- 💬 Chat-style web interface with suggested questions, a typing indicator and copy-to-clipboard
- 📑 Source cards with a match score for every answer
- 🎚️ Adjustable number of sources (`top_k` from 1 to 10)
- 📤 Add knowledge by uploading a `.txt`, `.md` or `.pdf`, or by pasting text
- 🗂️ List and remove documents from the knowledge base
- ✅ Input validation with Pydantic, and clear error codes (400, 404, 413, 422, 502)
- 🧪 8 automated tests that run without an API key
- 📱 Responsive layout that works on phones

## Tech stack

| Layer | Tools |
|---|---|
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| AI | Google Gemini API (`gemini-embedding-001` for embeddings, `gemini-3.5-flash-lite` for chat), NumPy vector search |
| Frontend | HTML, CSS, JavaScript (Fetch API), one file with no build step |
| Testing | pytest, Postman |
| Deployment | Railway (API), Vercel or Netlify (frontend) |

## API endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status, number of documents and chunks, and whether the API key is set |
| GET | `/documents` | List the loaded documents |
| POST | `/documents` | Add a document from JSON `{ "title", "text" }` |
| POST | `/upload` | Upload a `.txt`, `.md` or `.pdf` file (max 2 MB) |
| DELETE | `/documents/{title}` | Remove a document |
| POST | `/ask` | Ask a question `{ "question", "top_k" }` and get an answer with sources |

Example request:

```http
POST /ask
Content-Type: application/json

{ "question": "How long does a card refund take?", "top_k": 3 }
```

Example response, shortened:

```json
{
  "question": "How long does a card refund take?",
  "answer": "Card payments are refunded to the same card within 7 to 10 working days...",
  "sources": [{ "title": "quickcart-policies", "text": "...", "score": 0.81 }]
}
```

## Project structure

```
quickcart-ai/
├── backend/
│   ├── main.py            # FastAPI app and all endpoints
│   ├── rag.py             # chunking, embeddings, search, answer generation
│   ├── schemas.py         # Pydantic request and response models
│   ├── data/              # policy documents loaded at startup
│   ├── tests/test_api.py  # 8 tests, no API key needed
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   └── .env.example
├── frontend/
│   └── index.html         # the whole web app in one file
├── Mini-RAG-API.postman_collection.json
└── README.md
```

## Run it locally

You need Python 3.10 or newer and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate      Mac/Linux: source venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env                # Mac/Linux: cp .env.example .env
```

Open `backend/.env` and fill in:

```
GEMINI_API_KEY=your-key-here
CHAT_MODEL=gemini-3.5-flash-lite
```

Then start the server:

```bash
uvicorn main:app --reload
```

- API docs: http://127.0.0.1:8000/docs
- Frontend: open `frontend/index.html` in your browser
- Tests: `pytest -v`, run inside `backend/`

## Deployment

**Backend on Railway**
- Root Directory: `backend`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Variables: `GEMINI_API_KEY`, `CHAT_MODEL=gemini-3.5-flash-lite`
- Optional variable: `ALLOWED_ORIGINS`, set to your frontend URL to limit CORS

**Frontend on Vercel or Netlify**
- Set `API_URL` in `frontend/index.html` to the Railway URL, with no slash at the end
- Root directory: `frontend`, with no build command

## Testing with Postman

Import `Mini-RAG-API.postman_collection.json` and set the collection variable `base_url`. Use `http://127.0.0.1:8000` locally, or your Railway URL for the live API. Then use **Run collection** to run every request with its tests.

## Limitations

- Documents are kept in memory. Anything added through the API is lost when the server restarts; only the files in `backend/data/` come back.
- There's no login, so anyone with the URL can add or remove documents.
- Answers are only as good as the documents and the chunks that are retrieved.
- QuickCart is a fictional store, and all the policy data is made up.

## What I learned

_(One or two honest sentences: for example, why the frontend worked locally but hit a CORS error after deployment, or how a renamed Gemini model caused a 502 and how you found it in the logs.)_

---

Built during the **AI Engineering Bootcamp at atomcamp**.
