# RAG Workflow

## 1. RAG / Embedding — Retrieve and Rank
- Extract selectable PDF text and OCR scanned or image-dominant PDF pages only when needed; extract DOCX paragraphs, headings, and tables in document order; OCR standalone images. Record the source, page where available, section title, and extraction method on chunks.
- Split all extracted text into chunks that share the same index and retrieval pipeline.
- Embed each chunk with the Gemini embedding model (`gemini-embedding-2`) and store the vectors.
- On a user question, embed the query and compute cosine similarity against all chunk embeddings.
- Return multiple semantically relevant passages, expanding the retrieval query for implicit terminology and related syllabus sections when needed. Cross-section questions use a larger candidate set and filter low-similarity expansion results. Each passage retains its original cosine score, text, source, PDF page, and coordinates.

## 2. Generation Model — Generate Response
- Feed the retrieved passages, recent conversation for reference resolution, and the user's question into the Gemini generation model. Only syllabus passages are evidence for course facts.
- Present supported facts first, then any useful interpretation in natural prose. Keep the distinction clear through wording and citations without fixed section labels or repetitive opening phrases.
- The primary model (`gemini-3.5-flash-lite`) generates the answer grounded in the retrieved context.
- On retryable failures (rate limit, timeout, etc.), automatically fall back to `gemini-3.8-flash`.
- Return the answer text along with the source passages for citation and PDF highlighting.
