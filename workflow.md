# Course Syllabus Q&A Bot — System Workflow and Technical Documentation

> **Documentation status:** This document consolidates the problem definition, verified architecture and ingestion, retrieval and answer generation, and evaluation/technical consistency. It describes the inspected implementation and its configured behavior.

## 1. Introduction and Problem Definition

### 1.1 What Is a Course Syllabus?

A course syllabus is a course-level guide that communicates what a course covers, what students are expected to learn, how the course is organized, and how student work will be assessed. Its exact contents and layout vary by institution and instructor. A syllabus commonly includes:

- Course description, learning objectives, and expected learning outcomes.
- Semester, credit hours, course duration, and meeting information.
- Prerequisites and other enrollment requirements.
- Course policies, regulations, and expectations for participation or attendance.
- Textbooks, readings, software, and other learning resources.
- Lecture topics, weekly schedules, examinations, and laboratory exercises.
- Grading components, weights, and assessment criteria.

These details collectively help students understand both the academic content and the practical requirements of taking a course.

### 1.2 Why Students Need a Course Syllabus

Students consult a syllabus to understand course content and learning expectations, check prerequisites and required materials, plan their semester, and learn how examinations, assignments, laboratories, and other work contribute to the final grade. This information also helps them make informed decisions about course selection and manage their workload.

Finding an answer may require more than locating one sentence. For example, understanding a final grade can involve bringing together several assessment components and their stated weights.

### 1.3 Problems with Traditional Text-Based Syllabi

Although a syllabus is an important reference, using it can be inconvenient when information is lengthy or difficult to locate:

- Documents may be lengthy and text-heavy.
- Structures and formatting can differ between courses or file formats.
- Related details may be spread across sections, tables, or pages.
- Manual searching takes time, especially when a student does not know the document’s terminology.
- Relationships between course topics, assessments, and policies may not be explicit in one place.
- Questions that combine information from multiple sections require students to find, compare, and reconcile that information themselves.

Searching for a word can help with a direct lookup, but does not by itself explain how several pieces of syllabus information fit together.

### 1.4 Project Motivation

The **Course Syllabus Q&A Bot** is motivated by the need to make syllabus information easier to access through natural-language questions. Rather than requiring students to navigate the document manually, the system is intended to locate relevant material and formulate an answer using the uploaded syllabus as its evidence.

Representative questions illustrate the range of tasks:

| Question | Type of information need |
|---|---|
| “What are the prerequisites for this course?” | Direct lookup of a course requirement. |
| “How is the final grade calculated?” | Lookup that may require combining grading information from a section or table. |
| “How many times is Python mentioned in the syllabus?” | Literal occurrence counting across the extracted document, not a semantic estimate. |
| “Which topics are covered in both the lecture and laboratory sections?” | Comparison that requires finding and relating information from multiple parts of the document. |

Table 1. Representative student questions and the type of information need each motivates

These examples describe the project’s motivating use cases; they do not imply that every answer is guaranteed to be complete or correct. Response quality depends on what the document contains, what text can be extracted, and whether relevant evidence is retrieved.

### 1.5 Proposed System

The Course Syllabus Q&A Bot is a document-based question-answering system using **Retrieval-Augmented Generation (RAG)**. In broad terms, RAG retrieves relevant content from a supplied document and provides that content to a language model when it generates a response. This grounds answers in the syllabus rather than relying only on the model’s general knowledge.

The project currently provides document upload and question-answering paths. Its code supports PDF, DOCX, PNG, JPG, and JPEG inputs; extracts text (using OCR where applicable); indexes content as chunks; retrieves evidence; and generates answers with source information. The following sections describe the verified extraction behavior, retrieval routing, model configuration, and separate evaluation harness.

### 1.6 High-Level System Workflow

The following pipeline is a conceptual view of the system. A numbered stage is not necessarily a separate source-code module or function.

```text
Syllabus upload
      |
      v
Format recognition and text extraction
      |
      v
Text processing, chunking, and metadata
      |
      v
Embedding and document index
      |
      v
Student question -> question analysis and retrieval strategy
      |
      v
Retrieved RAG chunks + current user question
      |
      v
Generation model -> answer with [N] references tied to evidence order
      |
      +-> matching [N]-numbered source cards under "FROM YOUR SYLLABUS"

Separate/offline path: evaluation dataset + supplied syllabus
      -> evaluation harness (only when explicitly run)
```

Figure 1. High-level system workflow pipeline (syllabus upload → format recognition and text extraction → text processing/chunking → embedding and document index → question analysis/retrieval strategy → retrieved RAG chunks → answer generation with numbered source cards; offline evaluation path)

| Stage | High-level purpose | Current implementation status |
|---|---|---|
| 1. Upload the course syllabus | Accept a syllabus document as the source of course information. | Implemented in the API for PDF, DOCX, PNG, JPG, and JPEG uploads. |
| 2. Identify format and extract contents | Use a format-appropriate path to obtain text. | Implemented: PDF text extraction with OCR for qualifying image/scanned content, DOCX paragraph/table extraction, and Gemini-based OCR for image uploads. |
| 3. Process extracted information | Retain usable text and relevant source details. | Implemented as part of indexing; page, source, section, and heuristic document metadata are retained where available. |
| 4. Split and organize into chunks | Create smaller retrieval units while preserving source context. | Implemented using `SentenceSplitter`; chunking and associated metadata are handled in the RAG pipeline. |
| 5. Generate vector embeddings | Represent chunks and questions as vectors for similarity-based search. | Implemented with Gemini embeddings by default when available, with a configurable local SentenceTransformer provider; NumPy ranks dot products over the document vectors. Exact cosine equivalence for Gemini queries requires verification because the query vector is not explicitly normalized in project code. |
| 6. Retrieve relevant information | Find evidence related to the current question. | Implemented through retrieval over indexed chunks; some retrieval strategies also assemble broader document/page context, but final answer generation uses the selected chunks. |
| 7. Apply a retrieval strategy | Select a search path suited to the question. | Implemented routing includes chunk, long-context, hybrid, and exhaustive paths. Question analysis and routing use Gemini-assisted analysis plus rule-based logic. Literal occurrence counts use deterministic matching over extracted text. |
| 8. Provide evidence to the generation model | Supply retrieved RAG chunks alongside the current user question and answer instructions. | Retrieved passages are numbered in the same order as the displayed source cards. The model cites those labels, and invalid references are removed before display. |
| 9. Generate an answer grounded in the syllabus | Respond using the supplied evidence and return source information. | Implemented with configured Gemini generation models, including a fallback model; the API returns answer and source data. |
| 10. Evaluate retrieval and response quality | Assess how well strategies retrieve evidence and support responses. | A separate evaluation harness and dataset are available in `RAG/evaluation.py` and `RAG/eval_dataset.json`. |

Table 2. High-level system stages, purpose, and current implementation status

### 1.7 Scope and Documentation Status

This central document covers problem motivation, repository and ingestion architecture, retrieval and generation, and evaluation/technical consistency. It describes the current implementation and its evaluation capabilities.

## 2. System Architecture and Technology Stack

This document focuses on the project's HTML/JavaScript browser interface backed by a local Python HTTP API. The browser application uses the shared `SyllabusRAG` implementation for document indexing and question answering.

### 2.1 Main Execution Paths

**Browser application**

1. `index.html` loads the Vite frontend from `src/main.js`.
2. The browser uploads a selected file to `POST /api/documents`, polls `GET /api/documents/{id}/status`, then submits questions to `POST /api/chat`.
3. `vite.config.js` proxies browser requests under `/api` to the FastAPI service on `127.0.0.1:8000`.
4. `RAG/api.py` validates and temporarily saves an upload, then `_build_index()` constructs a `SyllabusRAG` instance in a worker thread. The API retains the ready RAG object in its in-memory document registry.
5. On a question, `chat()` calls `SyllabusRAG.ask_full()` and returns the answer, source passages, and response metadata. `src/main.js` renders the answer and source cards; `src/markdown.js` uses `marked` and `DOMPurify` to render and sanitize Markdown.

**Shared indexing and question-answering core**

`SyllabusRAG.__init__()` in `RAG/model.py` loads Gemini and RAG settings, initializes an embedding provider, and calls `_build_index()`. `_build_index()` extracts chunks, embeds them, records the active embedding model information, and creates the retrieval components. `ask_full()` is the question entry point used by the API and evaluation harness.

### 2.2 Technology and Component Responsibilities

| Category | Technology | Responsibility and source |
|---|---|---|
| Programming language | Python | Implements document ingestion, indexing, retrieval, generation, and the HTTP API. |
| HTML/browser interface | HTML, vanilla JavaScript, and Vite | File selection, upload/status polling, chat requests, and answer/source display in [`src/main.js`](./src/main.js); page structure in [`index.html`](./index.html). |
| Browser-to-API development connection | Vite proxy | Forwards `/api` requests to the Python service in [`vite.config.js`](./vite.config.js). |
| HTTP backend | FastAPI and Pydantic | Upload, status, and chat endpoints; request validation and dispatch in [`RAG/api.py`](./RAG/api.py): `upload_document()`, `document_status()`, and `chat()`. |
| RAG orchestration | Python | Coordinates extraction, embeddings, retrieval, and generation in [`RAG/model.py`](./RAG/model.py): `SyllabusRAG`. |
| PDF processing | PyMuPDF (`fitz`) | Reads PDF page text, blocks, images, and page geometry in `SyllabusRAG._extract_chunks()`. |
| DOCX processing | `python-docx` | Reads paragraphs, heading styles, and tables in `SyllabusRAG._extract_chunks()`. |
| Image handling and OCR input | Pillow and Gemini API | Opens/converts/resizes image content with Pillow, then transcribes it through `SyllabusRAG._ocr_image()`. |
| Text chunking | LlamaIndex Core `SentenceSplitter` | Splits extracted text in `SyllabusRAG._extract_chunks()` and `_chunks_from_ocr_page()`. |
| Chunk and document metadata | Python dataclass and regex heuristics | Defines `Chunk` and extracts course ID, semester, and document type in [`RAG/metadata.py`](./RAG/metadata.py). |
| Embedding and vector operations | Google `google-generativeai`, NumPy; optional SentenceTransformers | Creates/caches embeddings and checks model compatibility in [`RAG/embeddings.py`](./RAG/embeddings.py); retrieval ranks vector dot products (cosine-equivalence caveat in Section 7.1). |
| Index and cache storage | In-memory Python objects, NumPy arrays, `.npy`/JSON cache | Keeps ordered chunks and vectors in each `SyllabusRAG` instance; optional embedding cache is stored on disk. |
| Answer formatting | Gemini generation API | Uses language-specific system prompts and source evidence in `RAG/model.py`: `SYSTEM_PROMPT_EN`, `SYSTEM_PROMPT_VI`, and `SyllabusRAG._generate_answer()`. |
| Retrieval evaluation | NumPy/Python metrics and LLM-as-judge prompts | `RAGEvaluator` in [`RAG/evaluation.py`](./RAG/evaluation.py) uses [`RAG/eval_dataset.json`](./RAG/eval_dataset.json) as a separate evaluation harness. |
| Tests | Python `unittest` | Focused behavior tests are in [`RAG/test_rag_improvements.py`](./RAG/test_rag_improvements.py). |

### 2.3 Dependencies, Configuration, and Non-Application Artifacts

- Python dependencies are listed in [`RAG/requirements.txt`](./RAG/requirements.txt). They include FastAPI, PyMuPDF, Pillow, `python-docx`, LlamaIndex Core, NumPy, `google-generativeai`, and `python-dotenv`. `sentence-transformers` is identified there as the local embedding option.
- Frontend dependencies and scripts are listed in [`package.json`](./package.json). `marked` and `dompurify` are imported by the active frontend for answer rendering. Although `mammoth` and `pdfjs-dist` are declared dependencies, no imports of them were found in `src/`; document extraction is performed by the Python backend.
- [`RAG/config.py`](./RAG/config.py) defines `GeminiConfig` and `RAGSettings`. `GEMINI_API_KEY` is required. The default embedding identifier is `gemini-embedding-2`; defaults for answer generation are `gemini-3.5-flash-lite` and `gemini-3.8-flash`. These values can be overridden by environment variables.
- [`RAG/evaluation.py`](./RAG/evaluation.py) defines the callable evaluation harness (`RAGEvaluator.run()`), which can be run separately from the live question-answering flow.

## 3. Document Ingestion and Processing

### 3.1 Upload and Format Selection

The web frontend accepts `.pdf`, `.docx`, `.png`, `.jpg`, and `.jpeg` by filename extension and enforces a 25 MB client-side limit in `src/main.js`. The API independently validates the extension and enforces the same size limit in `RAG/api.py:upload_document()`. In the shared RAG core, `SyllabusRAG.__init__()` checks that the path exists and selects the extraction branch from its lowercase suffix.

The uploaded file is written to a temporary file and indexed asynchronously. `RAG/api.py:_build_index()` constructs the RAG object; it deletes the temporary input after indexing completes or fails.

### 3.2 Format-Specific Extraction

```text
Uploaded document
       |
       +-- .pdf ------------------> PyMuPDF page text and image inspection
       |                                |
       |                                +-- selectable text sufficient,
       |                                |   no qualifying large image -> use text
       |                                |
       |                                +-- page has image(s) and little native
       |                                    text OR a large page image -> Gemini OCR
       |                                    -> merge OCR lines with native text
       |
       +-- .docx -----------------> python-docx paragraphs, headings, and tables
       |                            -> section-organized text
       |
       +-- .png / .jpg / .jpeg ---> Pillow image loading/conversion
                                    -> Gemini OCR transcription
       |
       v
                 extracted text -> common chunk and metadata pipeline
```

Figure 2. Format-specific extraction flow for uploaded documents (PDF via PyMuPDF with optional Gemini OCR; DOCX via python-docx paragraphs/headings/tables; images via Pillow + Gemini OCR into a common chunk pipeline)

| Input | Actual extraction path | Preparation and retained information |
|---|---|---|
| PDF | `SyllabusRAG._extract_chunks()` opens the PDF with PyMuPDF. It reads page text through `page.get_text("dict")`, assembling text from lines/spans while also recording text-block rectangles and image rectangles. | Pages retain their original 1-based page number. OCR is considered only when the page contains images and either its non-whitespace native text is under 40 characters or at least one embedded image covers 25% or more of the page area. The page is rendered with PyMuPDF and passed to `_ocr_image()`. If native text exists, `_merge_ocr_lines()` appends OCR lines not already represented; otherwise OCR text is used. Selectable text that does not meet the OCR condition remains on the native-text path. |
| DOCX | `SyllabusRAG._extract_chunks()` uses `python-docx` to iterate paragraphs and tables in document order. | Paragraph text is stripped. Styles beginning with `Heading`, `Title`, or `Subtitle` establish section titles. Non-empty table cells are read row-wise and joined with ` | `; repeated merged-cell references in a row are deduplicated. Each collected section is split separately, and its heading is retained as `section_title` metadata. |
| PNG, JPG, JPEG | `SyllabusRAG._extract_chunks()` opens the image with Pillow and sends it to `_ocr_image()`. | `_ocr_image()` converts to RGB and thumbnails the image to at most 2200 by 2200 pixels before Gemini transcription. The prompt requests transcription in the original language, preserving headings, numbers, line breaks, and Vietnamese diacritics; it instructs the model not to translate or summarize. The image is represented as page 1 in the shared chunk structure. |

Table 3. Format-specific extraction path and the information retained for each input type (PDF, DOCX, PNG/JPG/JPEG)

OCR uses a Gemini generative model: `_ocr_image()` tries the configured primary generation model and then its fallback model, with the configured retry and timeout behavior. The OCR prompt and this fallback are distinct from the embedding call.

### 3.3 Common Text and Source Representation

Extracted content is prepared differently by format rather than passed through one universal normalizer:

- PDF native text is assembled from spans and lines; OCR lines are merged with native lines after case-folded, punctuation-insensitive duplicate checks.
- DOCX paragraphs and cells are stripped of surrounding whitespace. Table rows are serialized as pipe-separated text, and heading-delimited sections are preserved during splitting.
- Image OCR output is stripped and treated as a single-page text source.

The shared pipeline stores extracted page text in `SyllabusRAG.full_text_by_page` where page numbers exist. DOCX content has no original PDF page mapping and uses `page=None`. PDF chunks may also retain approximate text-block rectangles for source display.

### 3.4 Document Chunking

#### 3.4.1 Purpose and Boundary Strategy

The system embeds and searches passages rather than treating an entire syllabus as one undifferentiated text string. Smaller passages allow the retrieval step to rank localized evidence and preserve a link back to its source. The active application uses LlamaIndex Core's `SentenceSplitter`.

`RAG/config.py:RAGSettings` sets `chunk_size=180` and `chunk_overlap=40` by default and allows the values to be configured with `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP`. The application passes these values to `SentenceSplitter` in `SyllabusRAG._extract_chunks()` and `_chunks_from_ocr_page()`. The project configuration does not label the units of these two values, so this document does not describe them as words or tokens.

The splitter is applied within format-aware boundaries:

- **PDF:** text is split per page, not as one continuous cross-page stream. The page's detected or guessed section title is attached as metadata.
- **DOCX:** content is grouped by heading-style paragraphs and tables, then each section is split independently.
- **Image:** OCR text is treated as one page and passed through the same splitter.

The PDF heading value is inferred from text blocks with larger font size or bold styling, with `_guess_section_title()` as a fallback. It is a heuristic label for the page, not a guaranteed semantic outline.

#### 3.4.2 Chunk Identity and Metadata

Each `Chunk` in `RAG/metadata.py` contains the text, original source filename, page when available, `chunk_index`, and a stable `chunk_id` generated by `make_chunk_id(source, page, chunk_index)`. It also carries:

- Heuristically extracted `course_id`, `semester`, and `doc_type`.
- A metadata dictionary containing available source, page, extraction method, OCR flag, and section title.
- PDF text rectangles when the extraction path can associate a chunk with page blocks.

`extract_document_metadata()` uses regular-expression patterns for course identifiers and semesters and keyword matching for document type. Course ID detection can also inspect the filename. DOCX metadata is inferred from the aggregated document text; PDF metadata is inferred from the page text passed to the helper during page processing. These values are best-effort metadata, not authoritative document labels.

The chunk order and corresponding embedding rows are kept aligned in `SyllabusRAG.chunks` and `SyllabusRAG.embeddings`. The original source/page metadata travels with each retrieved chunk so the answer path can return source excerpts and page references.

#### 3.4.3 Illustrative Chunk Example

The following example shows the text and metadata associated with finalized chunks. These values are illustrative and do not represent data extracted from a project document.

**Chunk 1**

**Text**

> Artificial Intelligence is a field of computer science focused on creating systems that can perform tasks requiring human-like intelligence.

**Metadata**

| Field | Example value |
|---|---|
| `source` | `intro_to_AI.pdf` |
| `page` | `1` |
| `chunk_index` | `0` |
| `chunk_id` | `intro_to_AI_p1_0` |
| `course_id` | `CS101` |
| `semester` | `Fall 2026` |
| `doc_type` | `syllabus` |
| `section_title` | `Course Description` |

**Chunk 2**

**Text**

> Machine Learning is a subset of AI that enables computers to learn patterns from data and improve their performance.

**Metadata**

| Field | Example value |
|---|---|
| `source` | `intro_to_AI.pdf` |
| `page` | `2` |
| `chunk_index` | `1` |
| `chunk_id` | `intro_to_AI_p2_1` |
| `course_id` | `CS101` |
| `semester` | `Fall 2026` |
| `doc_type` | `syllabus` |
| `section_title` | `Course Topics` |

These examples illustrate the finalized chunk structure; they are not actual extracted project data.

## 4. Embedding Generation

### 4.1 Embeddings in the System

An embedding is a numerical representation of a text passage. Instead of comparing only identical words, the application can compare the vector for a question with vectors for syllabus passages. An embedding model maps the text into a vector space in which related usage and meaning can be represented by nearby vectors. Similarity is a retrieval signal: it helps rank candidate passages, but it is not a probability that a passage is correct or sufficient.

As a conceptual illustration, “Students must complete the prerequisite before enrolling” and “The prerequisite is required prior to course registration” express related ideas despite different wording. An embedding model may represent these passages with nearby vectors. This example explains the retrieval concept; it is not a measured result from this project's sample files.

### 4.2 Configured Providers and Model Identifier

The active Gemini embedding provider is implemented in `RAG/embeddings.py:GeminiEmbeddingProvider`. Its default model identifier is **`gemini-embedding-2`**, also the default in `RAG/config.py:GeminiConfig` and `GEMINI_EMBEDDING_MODEL`. The identifier is configurable; therefore the code establishes the default setting, not a guarantee that every deployment uses that model.

`SyllabusRAG.__init__()` creates an `EmbeddingManager` and calls `initialize(prefer_gemini=True)`. The default `RAGSettings.embedding_provider` is `auto`; the manager attempts Gemini first and can use the configured local SentenceTransformer provider (`all-MiniLM-L6-v2`) when the settings permit and Gemini initialization fails. `GEMINI_API_KEY` is required by `GeminiConfig.from_env()` for application initialization.

| Provider | Model/configuration | Role in this repository |
|---|---|---|
| Gemini embedding | `gemini-embedding-2` by default; override with `GEMINI_EMBEDDING_MODEL` | Default embedding path. `GeminiEmbeddingProvider._embed_one()` calls `google.generativeai.embed_content()` with `retrieval_document` for chunk text and `retrieval_query` for question text. |
| Local SentenceTransformer | `all-MiniLM-L6-v2` by default; selected from `RAG_LOCAL_EMBEDDING_MODEL` | Alternate provider path in `LocalEmbeddingProvider`; the manager can fall back to it when allowed by `RAG_EMBEDDING_PROVIDER`. It is not the primary embedding model when Gemini succeeds. |

### 4.3 Document and Query Embedding Flow

**During document ingestion:** after extraction and chunking, `SyllabusRAG._build_index()` collects the chunk texts and passes them to `EmbeddingManager.embed_chunks()`. The manager reuses available cached vectors or calls the active provider to embed the text as document content. The resulting vectors are arranged in a NumPy `float32` matrix whose row order matches `SyllabusRAG.chunks`. Document vectors are normalized in the embedding pipeline. The selected provider, model identifier, runtime vector dimension, and chunk count are recorded as `EmbeddingModelInfo`.

**During question processing:** `SyllabusRAG.ask_full()` analyzes the question and may use a rewritten standalone query when query analysis provides one. The chunk retrieval path calls `EmbeddingManager.verify_compatible()`, which embeds the retrieval query using the active provider and `retrieval_query` task type for Gemini. It checks that the query and indexed vectors have matching provider/model identifiers and dimensions before returning the query vector for comparison.

Using a compatible embedding space matters because a query vector is meaningful against a document vector only when both were generated by a compatible model and have compatible dimensions. Comparing vectors from different models could rank passages arbitrarily. The explicit compatibility checks in `verify_compatible()` reject a changed provider/model or dimension and request re-ingestion rather than silently compare incompatible vectors.

#### 4.3.1 Illustrative Chunk-to-Vector Example

The embedding model converts the text of each finalized chunk into a numeric vector. The vector values shown below are abbreviated and illustrative; they are not generated by the project's embedding provider and do not represent actual project data.

**Chunk 1**

**Text**

> Artificial Intelligence is a field of computer science focused on creating systems that can perform tasks requiring human-like intelligence.

**Illustrative embedding**

```text
[0.12, -0.08, 0.31, 0.05, -0.17, 0.22, ...]
```

**Vector record**

| Field | Illustrative value |
|---|---|
| `chunk_id` | `intro_to_AI_p1_0` |
| `row_index` | `0` |
| `provider` | `illustrative embedding provider` |
| `model` | `illustrative embedding model` |
| `vector_dimension` | `768 or another provider-defined dimension` |
| `normalized` | `yes, in the document embedding pipeline` |

**Chunk 2**

**Text**

> Machine Learning is a subset of AI that enables computers to learn patterns from data and improve its performance.

**Illustrative embedding**

```text
[0.09, -0.11, 0.28, 0.08, -0.14, 0.25, ...]
```

**Vector record**

| Field | Illustrative value |
|---|---|
| `chunk_id` | `intro_to_AI_p2_1` |
| `row_index` | `1` |
| `provider` | `illustrative embedding provider` |
| `model` | `illustrative embedding model` |
| `vector_dimension` | `768 or another provider-defined dimension` |
| `normalized` | `yes, in the document embedding pipeline` |

The resulting index is the ordered pairing of chunk content and embedding rows:

```text
SyllabusRAG.chunks[0]  ->  embeddings[0]  ->  intro_to_AI_p1_0
SyllabusRAG.chunks[1]  ->  embeddings[1]  ->  intro_to_AI_p2_1
```

This alignment allows retrieval to rank a numeric vector and then return the matching text, source, page, and metadata. The displayed values are only a format illustration, not actual embeddings or an asserted vector dimension.

### 4.4 Vector and Cache Association

The searchable document vectors are held in memory as `SyllabusRAG.embeddings` and are associated with their original text and source metadata by matching row order to `SyllabusRAG.chunks`. `EmbeddingManager` also supports in-memory reuse and a disk cache of `.npy` vectors with JSON model metadata under the configured cache directory (default `.rag_cache`). Cache reuse is checked against the expected model name.

The Gemini provider uses a document task type for syllabus passages and a query task type for user questions. The shared model identity and dimension checks allow those two inputs to be compared within the configured embedding space; no model-specific vector dimension or token limit is asserted here.

## 5. Retrieval Architecture

### 5.1 Core Retrieval Pipeline

The core RAG path has two inputs that meet at retrieval:

**Input A — Course syllabus**

1. Original PDF, DOCX, or image file.
2. Format-specific extracted text and page/section context where available.
3. `Chunk` objects containing passage text, source identity, and metadata.
4. A vector row for each chunk, held alongside the ordered chunks.

**Input B — User question**

1. Natural-language question, plus limited recent conversation context when supplied by the interface.
2. Query understanding in `QueryUnderstander.analyze()`; a rewritten standalone question may be returned to resolve a follow-up.
3. Query embedding from the same active provider/model used for the indexed document.

```text
INPUT A: COURSE SYLLABUS
Original file
    -> format-specific extraction
    -> text organized by page/section
    -> SentenceSplitter chunks + source metadata
    -> chunk embeddings
    -> in-memory indexed document knowledge
                                      \
                                       +-> RETRIEVAL -> selected evidence
                                      /                    |
INPUT B: USER QUESTION                                    v
Question + recent conversation                   Gemini generation prompt
    -> query understanding / optional rewrite              |
    -> query embedding                                      v
                                                    Answer + source passages
```

Figure 3. Core retrieval pipeline: syllabus document side (original file → format-specific extraction → page/section text → SentenceSplitter chunks with source metadata → chunk embeddings → in-memory indexed document knowledge) and question side (question + recent turns → query understanding/rewrite → query embedding) meet at RETRIEVAL to produce selected evidence → Gemini generation prompt → answer + source passages

In the core chunk path, `ChunkRetriever.retrieve()` obtains a compatible question vector, applies any metadata filters, computes scores against candidate rows in the NumPy embedding matrix, and ranks the chunks. `SyllabusRAG.ask_full()` then formats retrieved evidence as context and calls `_generate_answer()` with a language-appropriate system prompt and answer instructions. The configured Gemini generation model produces the answer; the response and selected source passages are returned to the calling interface.

The document embeddings and question embedding are therefore not two independent stores. They are paired inputs to a similarity search: the document side is prepared once when the file is indexed, while the question side is prepared when a question is processed. Retrieval connects them by ranking the stored syllabus passages against the question representation.

### 5.2 Data Flow Between Components

| Step | Data passed between components | Main implementation points |
|---|---|---|
| 1. Select and upload | Browser `File` and filename/extension. | `src/main.js:selectFile()` and `startIndexing()`; API `upload_document()`. |
| 2. Accept and route file | Validated extension, temporary file path, generated document ID, and processing status. | `RAG/api.py:upload_document()` stores the upload and submits `_build_index()`. |
| 3. Build index | Local file path becomes extracted page/section text and an ordered `list[Chunk]`. | `SyllabusRAG.__init__()`, `_build_index()`, `_extract_chunks()`, and `_chunks_from_ocr_page()` in `RAG/model.py`; `Chunk` and metadata helpers in `RAG/metadata.py`. |
| 4. Embed document content | Chunk texts and stable source/chunk keys become a NumPy embedding matrix plus embedding-model metadata. | `EmbeddingManager.embed_chunks()` and `record_index()` in `RAG/embeddings.py`; `SyllabusRAG._build_index()` retains the matrix and chunk list. |
| 5. Make the document available | The API records `ready` or `error` status and stores the in-memory `SyllabusRAG` instance; the browser polls until ready. | `RAG/api.py:_build_index()` and `document_status()`; `src/main.js:pollStatus()`. |
| 6. Submit a question | Question, document ID, and recent conversation turns reach the backend. | `src/main.js:sendQuestion()` sends JSON to `/api/chat`; `RAG/api.py:ChatRequest` validates the request and `chat()` calls `ask_full()`. |
| 7. Analyze and represent the query | Question (and recent context for follow-up resolution) becomes a retrieval query and then an embedding. | `QueryUnderstander.analyze()` in `RAG/query_understanding.py`; `SyllabusRAG.ask_full()`; `EmbeddingManager.verify_compatible()` and `embed_query()`. |
| 8. Retrieve and generate | Ranked syllabus evidence is numbered and supplied with the question to the generation model. | `ChunkRetriever.retrieve()` in `RAG/retrieval.py`; `SyllabusRAG._build_numbered_context()` and `_generate_answer()` in `RAG/model.py`. |
| 9. Return and display | Answer and selected source passages travel back to the HTML interface. | API response from `chat()`; browser source cards in `src/main.js`. |
| 10. Assess separately | Evaluation cases are run against selected syllabus files and strategies; metrics/reports are collected outside a live user request. | `RAGEvaluator.run()`, `summary()`, and `save()` in `RAG/evaluation.py`; behavioral coverage in `RAG/test_rag_improvements.py`. |

Table 4. Data flow between components across upload, indexing, query analysis, retrieval/generation, response, and separate assessment

The retrieval and generation sections below describe the implemented branches and their integration rather than assuming that every RAG technique is present.

### 5.3 Semantic Chunk-Based Retrieval

#### 5.3.1 Purpose and Retrieval Sequence

Semantic chunk retrieval ranks syllabus passages by how closely their vector representations relate to the user's question. It can find relevant wording even when the question and syllabus use different terms; ordinary literal keyword matching would miss some such paraphrases. In the active chunk retriever, the comparison is embedding-based.

The normal chunk path in `ChunkRetriever.retrieve()` follows this sequence:

1. `SyllabusRAG.ask_full()` passes the analyzed or rewritten retrieval question to the retriever.
2. `EmbeddingManager.verify_compatible()` embeds the question with the active provider and verifies it matches the indexed provider, model, and vector dimension.
3. Optional `RetrievalFilters` restrict eligible chunks by exact `course_id`, `semester`, and/or `doc_type` values before ranking. A missing filter does not constrain that field.
4. NumPy computes `candidate_embeddings @ query_embedding` for eligible rows, and `np.argsort(scores)[::-1]` orders them from highest score down.
5. The retriever returns at most `top_k` chunks, with text, source, page, metadata, and score preserved.

The default `RAGSettings.top_k` is 5, configurable through `RAG_TOP_K`. For a query marked as multi-chunk, full-document, open-ended, cross-section, or ambiguous, `ask_full()` raises the effective candidate count to at least 8. `RAG_SIMILARITY_THRESHOLD` is optional: with no configured threshold, the top candidates are ranked rather than rejected by a hard cutoff. The code assigns confidence bands based on scores, but a similarity score is not a probability of correctness.

#### 5.3.2 Query Expansion and Cross-Section Questions

`QueryUnderstander.analyze()` uses the configured primary Gemini generation model to identify intent, optionally rewrite follow-ups, propose alternative phrasings, and name likely syllabus sections. It receives the question and recent conversation history, not the full syllabus. If the call fails or its result is unusable, its rule-based heuristic supplies fallback intent and query details. `ask_full()` reconciles those results before choosing a retrieval branch.

When the chosen strategy is chunk retrieval and query analysis supplies section names or expanded phrasings, `SyllabusRAG._retrieve_with_expansion()` runs additional semantic searches, merges candidates by `chunk_id`, filters newly discovered candidates against the configured similarity threshold (or the medium-score default), sorts the merged set by score, and keeps at most `top_k`. Thus, different syllabus sections can contribute passages, but this is still expanded semantic search—not a lexical search over section headings.

Questions that appear to require broad comparison may instead be routed to the long-context or hybrid branch described below. The router's decision depends on Gemini query analysis and its heuristic fallback.

**Implementation references:** [`RAG/retrieval.py`](./RAG/retrieval.py), `ChunkRetriever.retrieve()`, `_filter_chunks()`, and `_confidence_from_score()`; [`RAG/model.py`](./RAG/model.py), `SyllabusRAG.ask_full()` and `_retrieve_with_expansion()`; [`RAG/query_understanding.py`](./RAG/query_understanding.py), `QueryUnderstander.analyze()`; [`RAG/embeddings.py`](./RAG/embeddings.py), `EmbeddingManager.verify_compatible()`.

### 5.4 Full-Document Long-Context Processing

#### 5.4.1 Why and When It Is Used

Top-K chunk retrieval deliberately returns a limited set of passages. That can be insufficient when an answer depends on overall course structure, repeated topics, comparisons across many weeks, or evidence distributed throughout the syllabus. The long-context path instead supplies a broader document representation to answer generation.

With the normal `"auto"` request, `SyllabusRAG.ask_full()` chooses `long_context` when query analysis sets `needs_full_document`, after first handling literal counting and listing intents. This classification comes from Gemini-assisted query analysis combined with heuristic signals. An API caller may also explicitly request a strategy through `ChatRequest.strategy`; the browser UI normally leaves it at the default `"auto"`.

#### 5.4.2 Document Context Construction and Length Handling

`LongContextRetriever._full_document_text()` assembles page-addressable text in ascending page order, prefixing each page with a marker such as `=== Page 3 ===`. If page text is unavailable (for example, DOCX content has no original PDF page mapping), it uses the stored full-document text instead.

The default character-based settings in `RAGSettings` are:

| Setting | Default | Use |
|---|---:|---|
| `long_context_max_chars` | 90,000 | If the assembled context is at or below this length, pass the full text through. Above it, summarize before final answer generation. |
| `long_context_target_chars` | 25,000 | Target maximum length for the compressed document representation. |
| `long_context_pages_per_summary` | 4 | Number of pages grouped for each first-stage summary when page boundaries are available. |

Table 5. Long-context document context settings (character thresholds, not verified token counts)

These are character thresholds, not verified token counts or a claim about a particular model's context window.

For page-based documents longer than the configured maximum, `_hierarchical_summary()` groups pages, summarizes each group via `_summarize_block()`, and preserves page references in its summary prompt. If the joined summaries exceed the target, it asks the generation helper for a further combined summary; if that remains too long, it truncates to the target length and adds a truncation note. When no page mapping exists, it summarizes character blocks instead and does not invent page references.

The summarization prompt requests preservation of syllabus facts, dates, requirements, grading rules, topics, and outcomes. The question affects routing and the final answer prompt; intermediate summaries provide a general document summary.

#### 5.4.3 How It Differs from Top-K Retrieval

`document_context` contains the complete extracted document when it fits, or a compressed representation when it exceeds the configured limit. In the application path, `SyllabusRAG._run_retrieval()` also performs semantic chunk retrieval, replacing the long-context retriever's page placeholder chunks with ranked chunk evidence. The final answer prompt uses the retrieved chunks and the current user question.

The long-context retriever accepts metadata filters. In the normal `SyllabusRAG` path the supplemental source chunks are filtered, while the broader context remains document-wide.

The long-context path can use the configured Gemini generation helper for an intermediate summary. Summarization failures may affect retrieval-side context, so “full-document” describes the input source rather than guaranteeing every fact survives compression.

**Implementation references:** [`RAG/retrieval.py`](./RAG/retrieval.py), `LongContextRetriever._full_document_text()`, `_hierarchical_summary()`, `_summarize_block()`, and `retrieve()`; [`RAG/model.py`](./RAG/model.py), `SyllabusRAG._run_retrieval()` and `_generate_text_only()`; [`RAG/config.py`](./RAG/config.py), `RAGSettings`.

### 5.5 Hybrid Retrieval

#### 5.5.1 What Is Combined

The implemented `HybridRetriever` combines:

1. **Semantic chunk retrieval** for the question and any additional query formulations.
2. **Broader page context** for the pages represented by the selected chunks.

Additional section names and synonym-style phrasings are sent through `ChunkRetriever` as semantic queries. Metadata filters apply to these chunk searches.

#### 5.5.2 Candidate Fusion and Context Assembly

`SyllabusRAG.ask_full()` supplies the rewritten question and, when query expansion is enabled, section labels and expanded queries from `QueryAnalysis`. `HybridRetriever.retrieve()`:

1. Starts with the main query, removes duplicate additional queries case-insensitively, and runs each through the same `ChunkRetriever`, with no more than seven queries total (the main question plus at most six additions).
2. Walks the result lists rank by rank, considering the main-query list first at each rank. Additional-query candidates below `RAG_SIMILARITY_THRESHOLD` (or `SCORE_MEDIUM`, 0.40, when no custom threshold is configured) are rejected.
3. Deduplicates candidates by `chunk_id`, stopping once it has `top_k` chunks. Candidates are fused by rank-wise interleaving.
4. Collects the distinct page numbers represented by those chunks and appends the extracted text for those pages, in page order, as `document_context`. If that selected-page block exceeds `long_context_max_chars`, it is summarized with `_summarize_block()`.
5. Returns both the selected chunk evidence and the page-level context. The final answer-generation prompt is built from the selected, numbered source chunks and the current question; the broader page-level context is not passed to that prompt.

The approach offers focused, ranked excerpts alongside surrounding page text, which can retain context around table rows or cross-section evidence. The document context is page-level, not a reconstructed section hierarchy. Query expansion can find useful passages missed by the original wording.

**Implementation references:** [`RAG/retrieval.py`](./RAG/retrieval.py), `HybridRetriever.retrieve()` and `ChunkRetriever.retrieve()`; [`RAG/model.py`](./RAG/model.py), `SyllabusRAG.ask_full()`; [`RAG/config.py`](./RAG/config.py), `RAGSettings.long_context_max_chars` and `similarity_threshold`.

### 5.6 Exhaustive Document Retrieval

#### 5.6.1 Purpose and Selection

Exhaustive retrieval addresses requests that require collecting multiple occurrences or candidate passages across the document rather than relying on a few top-ranked chunks. The question analyzer distinguishes literal occurrence counts from counts of distinct listed items and can classify listing requests. In automatic routing:

- A literal count with extracted term(s) uses `ExhaustiveRetriever.count_keyword()`.
- A count request without a usable literal term is routed to hybrid retrieval.
- A listing request uses `ExhaustiveRetriever.retrieve()` with exact, semantic, and entity matching enabled.

The route is chosen before retrieval; exhaustive retrieval is a conditional branch, not a post-processing step that runs for every question.

#### 5.6.2 Literal Occurrence Counting

For “How many times is Python mentioned in this syllabus?”, the code extracts the requested term and calls `count_keyword()`. This method scans the extracted full text page by page (or the full-document text when pages are unavailable), not overlapping chunks. `ExactMatcher` is case-insensitive and whole-word by default (`exhaustive_exact_case_sensitive=false`, `exhaustive_exact_whole_word=true`), with settings available to change those options. It records exact match offsets, page numbers, and short surrounding excerpts.

`SyllabusRAG._format_counting_answer()` reports the deterministic total and matching pages without asking the generation model to estimate the count. It includes at most ten distinct supporting excerpts in the answer and returns a small set of source passages for display. Thus, overlap between adjacent chunks does not inflate literal counts. “Python” is counted as a literal term under the configured matching rule; this is not the same as counting every semantically related programming-language reference.

#### 5.6.3 Listing and Cross-Section Examples

For a listing query, `ExhaustiveRetriever.retrieve()` starts with all chunks eligible under metadata filters and combines the requested matchers:

- **Exact matching:** `_extract_keywords()` removes common stop words and keeps up to ten remaining question terms. The matcher scans full extracted page text (or the full text when pages are unavailable) and returns excerpts around matches.
- **Semantic matching:** `SemanticMatcher` compares the query to eligible chunk embeddings and returns at most `exhaustive_semantic_top_n` (default 50) chunks whose scores meet `exhaustive_semantic_threshold` (default 0.55).
- **Entity matching:** when explicitly enabled for a listing route, `EntityMatcher` scans eligible chunks for literal substrings from built-in dictionaries such as programming languages, assessment types, and textbooks.

The accumulated results are deduplicated, then aggregated with page and metadata information. Deduplication keys exact matches by page, term, and character offsets; semantic/entity results are keyed by page and chunk ID. The result list preserves matcher accumulation order (exact, then semantic, then entity).

Examples and limitations:

| Question | What the current implementation does |
|---|---|
| “How many times is Python mentioned?” | Uses the deterministic full-extracted-text whole-word count path described above. |
| “List every section that discusses programming languages.” | A listing classification can activate exact, semantic, and entity matching; the programming-language entity dictionary can find chunks containing its listed names. Results identify matching passages/pages and include available section metadata. |
| “What are all the assessment components and their respective percentages?” | If classified as a listing, matchers collect candidate passages across eligible chunks and the generation model is asked to identify distinct listed items. |
| “Which topics appear in both lecture and laboratory sections?” | Query analysis may route this as a cross-section question to hybrid or long-context processing. The model synthesizes the relationship from the retrieved evidence. |

Table 6. Exhaustive listing examples and what the current implementation does per question type

For listing, all deduplicated exact/entity results and up to the configured semantic candidate limit can be passed as context. The count path computes totals directly and sends a bounded set of example excerpts to the user-facing answer.

**Implementation references:** [`RAG/exhaustive.py`](./RAG/exhaustive.py), `ExhaustiveRetriever`, `count_keyword()`, `retrieve()`, `ExactMatcher`, `SemanticMatcher`, `EntityMatcher`, `_deduplicate()`, and `_detect_entity_types()`; [`RAG/model.py`](./RAG/model.py), `SyllabusRAG.ask_full()`, `_format_counting_answer()`, and `_exhaustive_result_to_retrieval_result()`; [`RAG/config.py`](./RAG/config.py), exhaustive retrieval settings.

### 5.7 Retrieval Strategy Integration

#### 5.7.1 Routing Is Conditional, Not a Four-Stage Sequence

The four named strategies are alternatives selected for a question. They do not all run sequentially for every request. In the normal application request, `SyllabusRAG.ask_full()` first asks `QueryUnderstander` for structured intent and needs (using only the question and recent history), then reconciles its output with heuristic classification. For the default `"auto"` strategy, the effective routing precedence is:

1. Casual or unrelated questions receive a local conversational response without syllabus retrieval.
2. Literal counting with identifiable terms uses exhaustive exact counting.
3. Counting without identifiable terms uses hybrid retrieval.
4. Listing uses exhaustive retrieval with exact, semantic, and entity matchers.
5. `needs_full_document` uses long-context processing.
6. Cross-section, multi-chunk, open-ended, ambiguous, or multi-section requests use hybrid retrieval.
7. Other factual questions use chunk retrieval.

The ordering matters: a literal count/listing route is considered before `needs_full_document`, and a full-document flag is considered before the hybrid conditions. An API caller can pass a non-auto strategy explicitly; the browser frontend normally sends no strategy and therefore uses the automatic path.

#### 5.7.2 Strategy Interaction Diagram

```text
Question + recent conversation
              |
              v
QueryUnderstander (primary Gemini model)
  + heuristic fallback/reconciliation
              |
              +-- casual / unrelated ------> canned local response; no retrieval
              |
              +-- literal count + term ----> Exhaustive count_keyword()
              |                              exact page-text scan
              |                              -> deterministic count answer
              |
              +-- listing -----------------> ExhaustiveRetriever.retrieve()
              |                              exact + semantic + entity results
              |                              -> generation formats the matches
              |
              +-- counting without term --> HybridRetriever
              |
              +-- needs_full_document ----> LongContextRetriever
              |                              full text or hierarchical summary
              |                              + ChunkRetriever for source evidence
              |
              +-- cross-section /
              |   multi-chunk / open /
              |   ambiguous ----------------> HybridRetriever
              |                              semantic queries (main + expansions)
              |                              + matching-page context
              |
              +-- ordinary fact ------------> ChunkRetriever
                                             semantic top-k passages
              |
              v
Context and source assembly -> answer generation (unless deterministic/local path)
```

Figure 4. Retrieval strategy interaction diagram: question + recent turns go through QueryUnderstander (primary Gemini model) with heuristic fallback/reconciliation, routing to casual/unrelated (local response), literal count + term (exhaustive count_keyword), listing (exhaustive match collection), counting without term (hybrid), needs_full_document (long-context retriever), cross-section/multi-chunk/open/ambiguous (hybrid), or ordinary fact (chunk retriever); all evidence paths converge into context and source assembly then answer generation

In the hybrid branch, one question may trigger multiple semantic searches and then page-context assembly. In the long-context branch, full-document processing is paired with a separate chunk search for source excerpts. In exhaustive listing, exact, semantic, and entity matchers may all run in one selected branch. These are integrations within a chosen strategy, not execution of all four strategies.

`StrategySelector` and `FallbackRetriever` are also constructed in `SyllabusRAG._build_retrievers()`. However, the normal `ask_full()` flow resolves `"auto"` into a concrete strategy before calling `_run_retrieval()`. Its `"auto"` fallback branch and regex-based `StrategySelector` therefore are not the routine router for the default live path. They should not be described as the active default sequence unless a caller invokes that fallback route directly.

## 6. Answer Generation

### 6.1 Embedding and Generation Models Have Different Roles

| Model | Main responsibility | Current default/configuration |
|---|---|---|
| Embedding model | Converts syllabus chunks and the user's retrieval query into vectors used to rank passages. | `gemini-embedding-2`, configurable through `GEMINI_EMBEDDING_MODEL`; local `all-MiniLM-L6-v2` is an alternate embedding provider when enabled. |
| Primary generation model | Analyzes question intent, summarizes long contexts when needed, and generates natural-language answers from evidence. | `gemini-3.5-flash-lite` (`GEMINI_PRIMARY_MODEL`). |
| Fallback generation model | Retries answer/summarization generation with another configured model after primary-generation failure. | `gemini-3.8-flash` (`GEMINI_FALLBACK_MODEL`). |

Table 7. Embedding vs generation model roles and their current default/configuration identifiers

The embedding model does not write the final prose answer. Conversely, the generation model is not used as the semantic vector index. Query understanding also uses the configured primary generation model, while literal counts are formatted deterministically after the exact text scan.

### 6.2 Prompt and Context Assembly

For the standard chunk, long-context, and hybrid answer path, `SyllabusRAG._generate_answer()`:

1. Selects and orders up to eight retrieved passages for display as source cards.
2. Converts those same passages into numbered evidence using `_build_numbered_context()`. A passage labeled `[1]` in the prompt is displayed as source card `[1]`.
3. Adds the current user's question and the applicable system and answer instructions.
4. Calls `_attempt_generation()` with the primary generation model, then the fallback model if the primary exhausts its configured retries with an error.

The final answer-generation input is therefore the retrieved RAG chunks plus the current user question, with system/answer instructions. Conversation history may be used earlier by `QueryUnderstander` to resolve a follow-up for retrieval, but it is not added as a separate final-answer context. Full-document or page context may be produced during retrieval but is not passed to this generation call. Answer citations must use the exact labels provided and only refer to passages that appear in the source-card list.

`SYSTEM_PROMPT_EN` and `SYSTEM_PROMPT_VI` instruct the model to answer in the detected question language, use only supplied syllabus chunks, avoid inventing policies/dates/grades, distinguish supported facts from interpretation, say when evidence is insufficient, and cite claims with the matching evidence labels.

Generation settings are configured in `GeminiConfig` and `SyllabusRAG._attempt_generation()`: default maximum retries is 2 per model, request timeout is 60 seconds, generation temperature is 0.1, and maximum output is 512 tokens. Retry behavior is limited to errors recognized as transient; primary and fallback failures result in a generation error on the standard answer path.

### 6.3 Missing Evidence and Return Path

After generation, the system returns the same score-ordered, page-diversified passages used to number the prompt, with up to eight displayed. Each source card shows its `[N]` label along with filename, page when available, excerpt, and similarity score. Citation labels in the answer therefore correspond to the card with the same number.

#### 6.3.1 Citation Number and Syllabus Number Ambiguity

A bracketed number can have two meanings:

- **Syllabus-authored number:** `[1]`, `[2]`, or another bracketed number may already exist in the uploaded course syllabus.
- **Answer citation:** `[1]`, `[2]`, or `[N]` in a generated answer points to the correspondingly numbered source card under “FROM YOUR SYLLABUS.”

Before generation, numeric references already present inside syllabus excerpts are rewritten as `(syllabus reference N)` in the model context. This distinguishes source-document numbering from the `[N]` labels assigned to retrieved chunks. The original excerpt shown in each source card is unchanged.

After generation, citation markers are checked against the number of source cards. Valid labels are kept; out-of-range numbers are removed; grouped references such as `[1, 2]` or `[1-3]` are normalized to the corresponding individual labels. Source-card selection is based on retrieval ranking and page diversification, not on citations the model happened to emit, so every label remains stable and points to the same card.

If retrieval returns no chunks for the final answer generator, `ask_full()` returns a localized “the syllabus does not state this” message without calling the answer model (except the literal-count route, which can validly return zero). When evidence exists but is insufficient, the system prompts the generation model to say so rather than guess. Ambiguous requests can return a clarification question. Casual and unrelated questions use local responses without syllabus claims.

The exhaustive literal-count route is a notable exception to LLM answer generation: `_format_counting_answer()` composes the count and brief evidence excerpts directly in Python. Exhaustive listing still uses a Gemini generation call to organize its collected matches into a user-facing list.

`RAG/api.py:chat()` returns the answer, source records, chosen strategy, model-used/fallback metadata, and timing data. The browser's `src/main.js` renders the answer and source cards.

**Implementation references:** [`RAG/model.py`](./RAG/model.py), `SYSTEM_PROMPT_EN`, `SYSTEM_PROMPT_VI`, `SyllabusRAG._build_numbered_context()`, `_generate_answer()`, `_attempt_generation()`, `_diversify_sources()`, and `ask_full()`; [`RAG/config.py`](./RAG/config.py), `GeminiConfig`; [`RAG/api.py`](./RAG/api.py), `chat()`; [`src/main.js`](./src/main.js), `sendQuestion()` and `renderSource()`.

## 7. Evaluation and Retrieval Assessment

### 7.1 Cosine Similarity and Retrieval Scores

Cosine similarity compares the direction of two vectors:

```text
cosine(a, b) = (a · b) / (||a|| ||b||)
```

Figure 5. Cosine similarity formula used as the basis for retrieval-score ranking (document embeddings are normalized; query-side normalization for Gemini is not explicitly applied, so scores are described as dot-product similarity)

When vectors are unit-normalized, their dot product equals cosine similarity. The active `ChunkRetriever.retrieve()` and `SemanticMatcher.find_matches()` implementations rank candidates using NumPy matrix multiplication (`candidate_embeddings @ query_embedding`). Document embeddings are normalized by the embedding pipeline; the local SentenceTransformer query path also requests normalized vectors. However, `GeminiEmbeddingProvider.embed_query()` returns the Gemini vector without explicitly applying the project’s `_normalize()` helper. Consequently, the source code alone does not establish that every Gemini score is mathematically exact cosine similarity. The model/API normalization behavior remains an implementation detail to verify. Until then, the safest description is **dot-product similarity used as a retrieval score**, with the code/evaluator naming it cosine similarity.

Higher scores sort earlier and influence the retrieval result; the code also uses the top score for a heuristic confidence label and may add a note when it is below a configured threshold. Similarity indicates geometric closeness in the embedding space, not a probability, a guarantee of relevance, or proof that the final answer is correct.

`RAGEvaluator.mean_cosine_similarity()` averages the scores returned with selected sources. This is a reported retrieval-score statistic, not an independently judged relevance metric. Relevance is separately approximated from dataset page and keyword labels.

### 7.2 Implemented Evaluation Mechanisms

`RAGEvaluator` in [`RAG/evaluation.py`](./RAG/evaluation.py) is a callable, separate evaluation harness. It loads [`RAG/eval_dataset.json`](./RAG/eval_dataset.json), runs each case through the `chunk`, `long_context`, `hybrid`, and `auto` strategy labels, and can summarize or save results. The dataset contains 18 authored cases across simple, cross-section, counting, and listing types.

| Evaluation dimension | Implemented method | Interpretation and limitation |
|---|---|---|
| Retrieval ranking | Precision@K, recall@K, MRR, and binary-gain nDCG@K | A chunk is labeled relevant if its page is in `relevant_pages` **or** its text contains a `relevant_keywords` phrase. This is a simple dataset proxy, not a human-validated semantic judgment. |
| Retrieval score | Mean of returned source scores (`mean_cosine`) | Averages retrieval scores; its exact cosine interpretation for Gemini query vectors requires the normalization verification described in Section 7.1. |
| Answer grounding and quality | LLM-as-judge scores for faithfulness, answer relevancy, answer correctness versus a reference, context precision, and context recall | Uses prompts sent through `rag.generate_text`; the context is built from returned source chunks. These are model-generated judgments, not human ratings. Judge-call errors or unparseable scores become `0.0`, which can conflate failure with a genuinely poor score. |
| Counting | Exact or partial count score when a dataset case has `ground_truth_count` | The predicted count is extracted from the answer text using a pattern and numeric fallback; this evaluates answer formatting/extraction as well as count correctness. |
| Listing/entities | Entity precision and recall where ground-truth entities are supplied | Entity extraction checks whether reference strings occur in the answer; it is not general entity recognition. |
| Evidence completeness | Fraction of relevant ground-truth pages present in the returned sources | Runs for applicable counting/listing cases with relevant pages; it measures page coverage, not whether all facts on those pages were retrieved. |
| Source-page relevance | Fraction of returned source pages that are labeled relevant | This checks source-page relevance; inline `[N]` labels in answers refer to the displayed source cards, while this metric evaluates their page relevance. |
| Runtime | Retrieval, generation, and total latency | Records elapsed times for each case. |

Table 8. Evaluation dimensions, implemented methods, and their interpretation/limitations

The `auto` evaluation label can exercise query routing, and exhaustive behavior is reached through routing for appropriate cases. The harness’s generation metrics use the returned source chunks as context.

## 8. Complete End-to-End Workflow

### 8.1 Integrated System Workflow

The diagram below combines document ingestion/indexing, the conditional live-query branches, and separate evaluation. A live question follows the branch selected for its intent. Exact occurrence counting returns a deterministic answer; evidence-retrieval branches proceed through answer generation.

```text
DOCUMENT INGESTION (once per uploaded document)

  PDF   -> PyMuPDF text/blocks; OCR for qualifying image/scanned pages --+
  DOCX  -> python-docx paragraphs, headings, and tables -----------------+-->
  Image -> Pillow preparation + Gemini OCR -----------------------------+
                                                                         |
                                                                         v
                                       Extracted text + source/page metadata
                                                                         |
                                                                         v
                                         SentenceSplitter chunks + metadata
                                                                         |
                                                                         v
                                  Document embeddings + in-memory chunk index

LIVE QUESTION-ANSWERING (per user question)

Question + recent turns -> QueryUnderstander / rule-based reconciliation
                                     |
                                     v
                            Conditional routing
       |
       +-- casual/unrelated -> local response -> API / HTML interface
       |
       +-- ordinary factual -> ChunkRetriever top-k
       |
       +-- broader/multi-section -> expanded semantic queries
       |                            + page context (hybrid interleaving)
       |
       +-- long-document -> full text or summary
       |                    + semantic source chunks
       |
       |   These evidence paths converge:
       |   retrieved RAG chunks + current user question
       |   -> number passages in source-card order
       |   -> Gemini generation with [N] citation instructions
       |   -> validate [N] labels -> answer + matching source cards
       |
       +-- exact count -> exhaustive full-text scan
       |                  -> deterministic answer + source excerpts -> UI
       |
       +-- listing -> exact/semantic/entity matchers
                      -> deduplicate matches -> Gemini list formatting
                      -> answer + source references -> UI

SEPARATE EVALUATION (only when RAGEvaluator is explicitly run)
Dataset + supplied syllabus files -> chunk / long_context / hybrid / auto
    -> retrieval, LLM-judge, exhaustive-proxy, and latency metrics
```

Figure 6. Integrated system workflow combining document ingestion/indexing (PDF/DOCX/image → extraction → chunks → embeddings → in-memory index), conditional live question-answering branches (casual/local, chunk, hybrid, long-document, exact count, listing), converging into retrieved RAG chunks + question → numbered passages → Gemini generation with [N] citations → validated answer + source cards, and separate offline evaluation path

In the diagram, “hybrid” refers to the project’s multiple semantic-query retrieval and rank-wise interleaving/page-context process, not lexical/BM25 fusion. Exhaustive listing may call the generation model to format collected matches; exact occurrence counting is deterministic.

### 8.2 End-to-End Query Workflow

The complete default question-answering path is question analysis followed by one conditional retrieval branch, context/prompt assembly, and a response path appropriate to the intent. The diagram distinguishes the live answer path from the separate evaluation process.

```text
User asks a question
        |
        v
Frontend sends question, document ID, and recent turns
        |
        v
FastAPI chat() -> SyllabusRAG.ask_full()
        |
        v
Gemini QueryUnderstander + heuristic reconciliation
        |
        +-- casual/unrelated --------------------> local response
        |
        +-- exact literal count -----------------> full-text exact count
        |                                           -> deterministic answer
        |
        +-- listing -----------------------------> exhaustive match collection
        |                                           -> Gemini formats list
        |
        +-- full-document need ------------------> full text / summary
        |                                           + semantic source chunks
        |
        +-- multi-section / broader question ----> semantic chunks across
        |                                           expanded queries + page context
        |
        +-- ordinary factual question -----------> filtered semantic top-k chunks
                                                    |
                                                    v
                     Retrieved RAG chunks + current user question
                          |                         |
                          |                         +-> system/answer instructions
                          |                                  |
                          |                                  v
                          |                     Primary Gemini generation
                          |                     -> fallback on eligible failure
                          |                                  |
                          |                                  v
                          |                     Validate citation labels
                          |                                  |
                          +-> Order and number source cards  |
                                   |                         |
                                   +----------+--------------+
                                              v
                                      API response
                                              |
                                              v
                                                       Frontend renders answer + numbered source cards

Separate evaluation path: RAGEvaluator + evaluation dataset -> metrics/report
```

Figure 7. End-to-end query workflow: user asks a question → frontend sends question + document ID + recent turns → FastAPI chat() → SyllabusRAG.ask_full() → Gemini QueryUnderstander + heuristic reconciliation → conditional branch (casual/unrelated local response; exact literal count full-text scan → deterministic answer; listing exhaustive match collection → Gemini list formatting; full-document need full text/summary + semantic source chunks; multi-section/broader question expanded semantic chunks + page context; ordinary factual filtered semantic top-k chunks) → retrieved RAG chunks + current user question → system/answer instructions → primary Gemini generation with fallback → validate citation labels → order and number source cards → API response → frontend renders answer + numbered source cards; separate evaluation path runs RAGEvaluator + evaluation dataset for metrics/report

The number of retrieval operations varies by branch: ordinary chunk search is a top-K vector ranking; hybrid search can run several semantic query variants and add page text; long-context processing may assemble broader context, while the final answer generator receives retrieved chunks plus the current user question; exhaustive counting scans extracted text directly; and exhaustive listing combines its configured matchers. Final-answer citation labels use the same order as the numbered source cards, and invalid labels are removed. Each request follows a selected retrieval path, while evaluation runs separately from live responses.

## 9. Strengths, Limitations, and Future Improvements

### 9.1 Strengths

- **Multiple syllabus formats:** PDF, DOCX, and common image uploads share an indexing pipeline, with OCR available for scanned pages and image files.
- **Source-aware answers:** Retrieved passages retain source and page metadata where available. Answers use numbered citations that correspond to the displayed source cards, and invalid citation labels are removed.
- **Several question paths:** Semantic chunk retrieval, hybrid retrieval, long-context processing, and exhaustive matching support different question types. Literal occurrence counts are computed deterministically from extracted text.
- **Configurable model and retrieval behavior:** Embedding and generation models, retrieval limits, filters, and related settings can be configured. Embedding reuse and disk caching are also available.
- **Separate quality tooling:** A callable evaluation harness and focused behavior tests provide a foundation for checking retrieval and answer behavior independently of live requests.

### 9.2 Limitations

| Area | Current limitation | Effect |
|---|---|---|
| Document extraction | OCR and format-specific extraction can lose reading order, table relationships, or visual layout; DOCX content has no original PDF page mapping. | Evidence may be incomplete or harder to trace for complex layouts. |
| Metadata and routing | Section labels and some document metadata are heuristic, while question routing depends on model analysis and heuristic fallback. | A question may be assigned a narrow retrieval path or less precise source metadata. |
| Retrieval and comparisons | Standard chunk retrieval is embedding-based; hybrid fusion interleaves ranked results, and cross-section comparisons rely on the model synthesizing retrieved evidence. | Lexical matches or relationships between sections can be missed, and broad lists may be incomplete. |
| Context integration | Long-context and hybrid retrieval can assemble broader document/page context, while final answer generation uses the selected source chunks. | Useful context outside the selected chunks may not inform the final answer. |
| Listing and tables | Listing combines exact, semantic, and dictionary-based entity matching; grading-table values are not independently validated as structured records. | Coverage depends on extraction, candidate matching, and the evidence passed to generation. |
| Similarity interpretation | Retrieval ranks dot products; the Gemini query-vector path does not explicitly normalize vectors in project code. Confidence bands are heuristic. | Scores and confidence labels should not be read as calibrated probabilities or definitive relevance judgments. |
| Evaluation evidence | The 18-case dataset uses page/keyword relevance proxies and LLM-as-judge metrics. The documentation includes no measured benchmark results or independent human ratings. | Current evidence does not establish real-world answer quality or comparative performance. |
| Evaluation coverage | Evaluation is a separate harness; its generated-answer judgments use returned source chunks as context, and it has no dedicated `exhaustive` strategy label. | Evaluation may not fully reflect broader context behavior or report every retrieval path separately. |
| Runtime scale | The active document index is held in memory by each `SyllabusRAG` instance. | Larger deployments may need persistent indexing and lifecycle management beyond the current process-local workflow. |

### 9.3 Future Improvements

1. **Strengthen document fidelity:** Add structure-aware table and reading-order extraction, retain clearer provenance for extracted cells, and measure OCR quality on representative scanned syllabi.
2. **Improve retrieval and routing:** Evaluate lexical-plus-vector retrieval and reranking, calibrate routing against a broader set of real questions, and add explicit evidence comparison for common cross-section tasks.
3. **Make complex answers more complete:** Pass relevant page/document context into the final prompt within a controlled budget, parse grading components and percentages into structured evidence, and validate generated lists against the retrieved records.
4. **Build stronger evaluation evidence:** Expand and maintain a representative dataset, add human-reviewed relevance and answer-quality labels, report results by question type and strategy, and distinguish judge failures from low scores. Include exhaustive behavior and context used by each live path.
5. **Prepare for larger deployments:** If deployment scale requires it, move document indexes to persistent storage and define document lifecycle, cache invalidation, and multi-worker behavior.

## 10. Implementation Reference

| Concern | Main source references |
|---|---|
| Web entry points and in-memory document lifecycle | [`RAG/api.py`](./RAG/api.py): `upload_document()`, `_build_index()`, `document_status()`, `chat()` |
| Shared document indexing and QA orchestration | [`RAG/model.py`](./RAG/model.py): `SyllabusRAG.__init__()`, `_build_index()`, `_extract_chunks()`, `ask_full()`, `_generate_answer()` |
| Chunk representation and inferred metadata | [`RAG/metadata.py`](./RAG/metadata.py): `Chunk` and metadata helpers |
| Embedding provider, compatibility checks, cache | [`RAG/embeddings.py`](./RAG/embeddings.py): `GeminiEmbeddingProvider`, `LocalEmbeddingProvider`, `EmbeddingManager` |
| Retrieval, routing, and candidate selection | [`RAG/retrieval.py`](./RAG/retrieval.py): `ChunkRetriever`, `SemanticMatcher`, `StrategySelector`, and the hybrid/long-context retrievers |
| Query intent and rewrite analysis | [`RAG/query_understanding.py`](./RAG/query_understanding.py): `QueryUnderstander` |
| Exhaustive count and listing support | [`RAG/exhaustive.py`](./RAG/exhaustive.py): exact, semantic, and entity matchers |
| Configuration and declared dependencies | [`RAG/config.py`](./RAG/config.py), [`RAG/requirements.txt`](./RAG/requirements.txt), [`package.json`](./package.json) |
| HTML/browser interface | [`index.html`](./index.html), [`src/main.js`](./src/main.js), [`src/markdown.js`](./src/markdown.js) |
| Evaluation data and harness | [`RAG/evaluation.py`](./RAG/evaluation.py), [`RAG/eval_dataset.json`](./RAG/eval_dataset.json) |

## 11. Summary

The Course Syllabus Q&A Bot is a document-grounded assistant that extracts and indexes PDF, DOCX, and image-based syllabi, then routes questions through semantic, hybrid, long-context, or exhaustive retrieval paths. It provides source-linked answers, with deterministic handling for literal occurrence counts, and includes a separate evaluation harness.

The current implementation establishes a useful foundation for syllabus lookup, but answer completeness depends on extraction fidelity, routing, and the evidence selected for generation. Broader document context may be assembled during retrieval while final answers are generated from selected source chunks. Evaluation tooling is present, but its dataset and automated judgments do not by themselves establish real-world answer quality; measured benchmark results and independent human review are needed.

The recommended next steps are to improve table and reading-order extraction, strengthen routing and retrieval with broader evaluation, pass relevant context to generation within controlled limits, and add human-reviewed quality measures. Persistent indexing and lifecycle improvements can follow if deployment scale requires them.
