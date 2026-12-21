# Course Syllabus RAG Workflow

## 1. Document ingestion

1. FastAPI accepts PDF, DOCX, PNG, JPG, or JPEG uploads and stores each upload temporarily.
2. The selected extractor reads text: PyMuPDF for PDF pages, python-docx for DOCX paragraphs and tables, or Gemini OCR for image input and qualifying PDF pages.
3. Extracted text is split with `SentenceSplitter` while preserving source, page, section, and document metadata.
4. Chunk embeddings are created through Gemini embeddings or the configured local embedding provider and retained with the document index.

## 2. Live query workflow

1. **Receive the question:** The frontend sends the document ID, question, and recent conversation turns to `POST /api/chat`.
2. **Understand the query:** `QueryUnderstander` analyzes intent and may rewrite a follow-up question. Rule-based reconciliation preserves deterministic handling for literal counts and ambiguous or unrelated requests.
3. **Route retrieval:** `ask_full()` selects chunk, hybrid, long-context, or exhaustive retrieval according to intent and query understanding.
4. **Retrieve evidence:** The retriever collects relevant chunks and source/page metadata. Counting and exhaustive listing paths can inspect all extracted document text or all relevant matchers.
5. **Generate an initial answer:** Retrieved passages are numbered in source-card order and supplied to Gemini with the original question and language-specific grounded-answer instructions.
6. **Evaluate in real time:** `RuntimeAnswerEvaluator` automatically evaluates the initial answer against the original question and retrieved evidence.
7. **Recover if necessary:** If the answer fails, the evaluator identifies missing evidence, weaknesses, failed criteria, and a recovery action. The pipeline performs targeted evidence expansion or deterministic counting, regenerates the answer, and evaluates it again.
8. **Return the final response:** After bounded evaluation attempts, the API returns a passed answer with its retrieved sources, or a qualified answer that clearly states which information could not be verified.

## 3. Runtime evaluation criteria

The evaluator returns structured evidence for every live chatbot request:

| Criterion | Question checked |
|---|---|
| Faithfulness | Are all important claims supported by retrieved syllabus evidence, and do citations point to supporting passages? |
| Relevance | Does the answer address the student's actual question and requested scope? |
| Evidence coverage | Did retrieval collect all relevant sections, pages, and chunks needed by the question? |
| Completeness | Did the answer address every requested item, comparison, count, or listing? |

The evaluator also returns missing information, weaknesses, and a recommended recovery action. Unsupported claims, irrelevant answers, incomplete listings/comparisons, and missing sections trigger targeted recovery rather than a cosmetic score.

## 4. Recovery behavior

- **Unsupported claims:** Remove unsupported statements or regenerate with verified evidence.
- **Irrelevant answer:** Reinterpret the original question and retrieve evidence for it.
- **Missing sections or evidence:** Expand retrieval using the evaluator's identified gaps.
- **Incomplete comparison:** Retrieve evidence for missing comparison subjects.
- **Incomplete listing:** Broaden exhaustive retrieval across relevant document sections.
- **Literal counting:** Use exact full-document matching rather than generated estimates.

The maximum number of evaluation and regeneration attempts is configured with `RAG_MAX_EVALUATION_ATTEMPTS` and defaults to `2`. Evaluator failures or malformed JSON are treated as failures, not passes. Citation labels remain limited to sources actually retrieved.

## 5. Counting and exhaustive handling

- Literal occurrence questions such as "How many times is Python mentioned?" use exact deterministic text matching.
- Listing and cross-section questions combine exact, semantic, and entity/exhaustive matchers where applicable.
- Assessment components, percentages, and structured listings must come from retrieved evidence.
- Semantic similarity alone does not prove an exhaustive list is complete.

## 6. API and response metadata

`POST /api/chat` invokes `SyllabusRAG.ask_full()` and returns:

- `answer`
- `sources`
- `strategy`
- `retrieval_metadata`
- `model_used`
- `fallback_activated`
- `retrieval_latency_ms`
- `generation_latency_ms`
- `evaluation_latency_ms`
- `total_latency_ms`

The frontend continues to display the final answer and source cards normally. Internal evaluation reasoning is not exposed as a separate technical score.

## 7. Standalone evaluation removal

The old separate evaluation dataset, harness, metric reporting, and evaluation-only workflow are removed:

- `RAG/evaluation.py` is not part of the application.
- `RAG/eval_dataset.json` is not used.
- Offline evaluation metrics do not compete with or replace runtime answer validation.
- `RuntimeAnswerEvaluator` is the single answer-evaluation mechanism.

## 8. Main implementation references

- [`RAG/api.py`](./RAG/api.py): upload/status/chat API integration
- [`RAG/model.py`](./RAG/model.py): ingestion, retrieval routing, generation, evaluation, and recovery
- [`RAG/runtime_evaluation.py`](./RAG/runtime_evaluation.py): structured four-criterion evaluator
- [`RAG/query_understanding.py`](./RAG/query_understanding.py): query intent and rewrite analysis
- [`RAG/retrieval.py`](./RAG/retrieval.py): chunk, hybrid, and long-context retrieval
- [`RAG/exhaustive.py`](./RAG/exhaustive.py): exact and exhaustive matching
- [`RAG/config.py`](./RAG/config.py): runtime model, retrieval, and evaluation settings
