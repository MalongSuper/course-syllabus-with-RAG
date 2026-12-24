# Course Syllabus Q&A Bot

A lightweight question-answering chatbot that helps students quickly find information in course syllabus documents using **Retrieval-Augmented Generation (RAG)** with Google Gemini models.

Users can upload a syllabus document and ask questions about course requirements, exam schedules, grading policies, and other important details. Instead of manually searching through lengthy documents, students receive relevant answers grounded in the provided content, with references to the original document for verification.

## Key Features

- **Document Upload:** Support for course syllabus files in PDF, DOCX, PNG, JPG, and JPEG formats.
- **Document Preview:** Open uploaded files in a popup: PDFs retain page navigation, images display at fitted size, and DOCX files render as a read-only preview.
- **Document Extraction:** Read selectable PDF text directly, OCR scanned pages in mixed or image-based PDFs when native text is insufficient, and extract DOCX paragraphs, headings, and tables into the shared index.
- **Image OCR:** Gemini vision transcribes PNG, JPG, and JPEG uploads and scanned PDF pages, preserving Vietnamese diacritics and English text.
- **Natural Language Q&A:** Answer questions about course information using everyday language (Vietnamese or English).
- **Context-Aware Retrieval:** Interpret follow-up questions using recent chat context and retrieve relevant document content using the configured Gemini or local embeddings.
- **Semantic Query Understanding:** Use Gemini to interpret implicit questions, expand syllabus terminology, and route cross-section or analytical queries.
- **Multi-Section Answers:** Combine evidence from relevant grading, assessment, attendance, examination, and other syllabus sections; search the full extracted document for literal mentions and distinct listed-item counts.
- **Natural Conversation:** Respond conversationally to greetings and unrelated questions while redirecting users toward syllabus support; ask a brief clarification only when needed.
- **Grounded Explanations:** Lead with syllabus-supported facts, then naturally explain useful implications without repeating fixed “Documented Facts” or “Interpretation” headings.
- **Source Citations:** Show relevant excerpts with original document names and PDF page numbers so users can verify answers; similarity scores are used internally for retrieval ranking and are not shown as answer-confidence scores.
- **Markdown Answers:** Render formatted headings, emphasis, lists, code, and tables with citation markers omitted from displayed prose.
- **Dual-Model Fallback:** Primary (`gemini-3.5-flash-lite`) with automatic fallback to (`gemini-3.8-flash`) on API failures.
- **Model Transparency:** Shows which model generated each answer.

## Architecture

- **Embedding Model:** `gemini-embedding-2` for document and query vectorization
- **Primary Generation:** `gemini-3.5-flash-lite` (low latency, cost-efficient)
- **Fallback Generation:** `gemini-3.8-flash` (activated automatically on retryable errors)
- **Vector Search:** NumPy-based cosine similarity (no external vector DB required)

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+ (for web frontend)
- Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Get a Gemini API Key

1. Visit [Google AI Studio](https://aistudio.google.com/apikey)
2. Create a new API key
3. Copy the key for the next step

### 2. Configure Environment

```bash
cd /path/to/t5

# Create .env file with your API key
echo "GEMINI_API_KEY=YOUR_API_KEY" > .env

# Optional: customize models (defaults shown)
cat >> .env << 'EOF'
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_PRIMARY_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.8-flash
GEMINI_MAX_RETRIES=2
GEMINI_REQUEST_TIMEOUT=60.0
EOF
```

### 3. Install Python Dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r RAG/requirements.txt
```

### 4. Run the Desktop App (Tkinter)

```bash
python3 -m RAG.app
```

- Click "Upload syllabus or image"
- Select a PDF, DOCX, PNG, JPG, or JPEG syllabus file
- Wait for indexing to complete
- Ask questions via quick buttons or type your own

### 5. Run the Web Frontend + API

**Terminal 1 - Start the API:**
```bash
source venv/bin/activate
python3 RAG/api.py
```
API runs at `http://localhost:8000`

**Terminal 2 - Start the Frontend:**
```bash
npm install
npm run dev
```
Frontend runs at `http://localhost:5173` (proxies `/api` to Python backend)

## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | *required* | Your Google AI Studio API key |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Embedding model for retrieval |
| `GEMINI_PRIMARY_MODEL` | `gemini-3.5-flash-lite` | Primary generation model |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.8-flash` | Fallback generation model |
| `GEMINI_MAX_RETRIES` | `2` | Max retries per model before fallback |
| `GEMINI_REQUEST_TIMEOUT` | `60.0` | Request timeout in seconds |
| `RAG_MAX_EVALUATION_ATTEMPTS` | `2` | Maximum runtime evaluation/regeneration attempts |

## Project Structure

```
course-syllabus-with-RAG/
├── .env.example          # Environment-variable template
├── .gitignore
├── README.md
├── package.json          # Frontend dependencies and npm scripts
├── vite.config.js        # Vite development and API proxy configuration
├── RAG/
│   ├── api.py                    # FastAPI web backend and document/chat endpoints
│   ├── app.py                    # Tkinter desktop interface
│   ├── config.py                 # Environment settings and shared RAG result types
│   ├── embeddings.py             # Gemini/local embeddings and disk embedding cache
│   ├── runtime_evaluation.py     # Modular real-time answer evaluator
│   ├── exhaustive.py             # Deterministic document-wide counting, matching, and listing
│   ├── metadata.py               # Chunk model plus document/course/semester metadata extraction
│   ├── model.py                  # Main SyllabusRAG pipeline, OCR, generation, and fallbacks
│   ├── query_understanding.py    # Gemini-powered query rewriting and intent analysis
│   ├── retrieval.py              # Chunk, long-context, hybrid, and fallback retrieval strategies
│   ├── test_rag_improvements.py # Unit tests for query routing and retrieval behavior
│   └── requirements.txt          # Python dependencies
├── src/
│   ├── main.js           # Frontend application state, API calls, and UI rendering
│   ├── markdown.js       # Markdown rendering and answer text animation
│   └── style.css         # Responsive layout, themes, and component styles
├── docs/                 # Vietnamese project and RAG explanations
└── dist/                 # Generated production frontend bundle
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/documents` | Upload syllabus (PDF/DOCX/PNG/JPG/JPEG) |
| `GET` | `/api/documents/{id}/status` | Check processing status |
| `POST` | `/api/chat` | Ask a question about uploaded syllabus |

## Troubleshooting

**`GEMINI_API_KEY environment variable is required`**
- Ensure `.env` file exists in project root with `GEMINI_API_KEY=your_key`
- Or export it: `export GEMINI_API_KEY=your_key`

**Rate limit errors (429)**
- The system automatically retries with exponential backoff
- Falls back to `gemini-3.8-flash` if primary model is rate-limited

**Empty answers / "syllabus does not provide enough information"**
- The model only answers from retrieved context
- Try rephrasing or check if the information exists in the document

## Useful Links

- [Project Spreadsheet](https://docs.google.com/spreadsheets/d/1LGi9FnhTFO-Vmth_wOkhMwrVozuz94vcYC3Sa1jn9Ok/edit?pli=1&gid=0#gid=0)
- [Original Repository](https://github.com/Gowtham58/Syllabus-ChatBOT-RAG/tree/main)
- [Google AI Studio](https://aistudio.google.com/apikey)
- [Gemini API Documentation](https://ai.google.dev/gemini-api/docs)
