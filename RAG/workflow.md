# RAG Workflow

## 1. RAG / Embedding — Retrieve and Rank
- Split the uploaded syllabus into text chunks (PDF text blocks or DOCX paragraphs).
- Embed each chunk with the Gemini embedding model (`gemini-embedding-2`) and store the vectors.
- On a user question, embed the query and compute cosine similarity against all chunk embeddings.
- Return the top-3 most similar passages (`TOP_K = 3`), each with its text, PDF page, coordinates, and score.

## 2. Generation Model — Generate Response
- Feed the retrieved top passages plus the user question into the Gemini generation model.
- The primary model (`gemini-3.5-flash-lite`) generates the answer grounded in the retrieved context.
- On retryable failures (rate limit, timeout, etc.), automatically fall back to `gemini-3.8-flash`.
- Return the answer text along with the source passages for citation and PDF highlighting.
