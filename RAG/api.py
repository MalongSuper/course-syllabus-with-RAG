"""Local HTTP API for the Coursewise browser frontend."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal
from dataclasses import asdict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import SyllabusRAG
from retrieval import RetrievalFilters, RetrievalStrategy
from config import RAGSettings


LOGGER = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
UPLOAD_DIRECTORY = Path(tempfile.gettempdir()) / "coursewise-uploads"
UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
MODEL_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="syllabus-rag")
DOCUMENTS: dict[str, dict[str, Any]] = {}
DOCUMENTS_LOCK = threading.Lock()

app = FastAPI(title="Coursewise Syllabus API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=1000)


class ChatRequest(BaseModel):
    document_id: str = Field(alias="documentId")
    question: str
    conversation_history: list[ConversationTurn] = Field(
        default_factory=list, alias="conversationHistory", max_length=12
    )
    top_k: int | None = Field(default=None, alias="topK")
    strategy: str | None = Field(default=None, alias="strategy")
    course_id: str | None = Field(default=None, alias="courseId")
    semester: str | None = Field(default=None, alias="semester")
    doc_type: str | None = Field(default=None, alias="docType")


def _build_index(document_id: str, file_path: Path) -> None:
    try:
        rag = SyllabusRAG(file_path)
        rag.prepare_chat_model()
    except Exception as exc:
        LOGGER.exception("Could not prepare uploaded syllabus %s", document_id)
        with DOCUMENTS_LOCK:
            record = DOCUMENTS.get(document_id)
            if record is not None:
                record.update(status="error", message=str(exc))
        return
    finally:
        file_path.unlink(missing_ok=True)

    with DOCUMENTS_LOCK:
        record = DOCUMENTS.get(document_id)
        if record is not None:
            record.update(
                rag=rag,
                status="ready",
                message="Syllabus and chat model are ready.",
            )


@app.post("/api/documents", status_code=202)
async def upload_document(file: UploadFile = File(...)) -> dict[str, str]:
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".docx", ".png", ".jpg", ".jpeg"}:
        raise HTTPException(
            status_code=400,
            detail="Choose a PDF, DOCX, PNG, JPG, or JPEG file.",
        )

    document_id = uuid.uuid4().hex
    file_path = UPLOAD_DIRECTORY / f"{document_id}{extension}"
    size = 0
    try:
        with file_path.open("wb") as destination:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="The file is larger than 25 MB.",
                    )
                destination.write(chunk)
    except Exception:
        file_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if size == 0:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    with DOCUMENTS_LOCK:
        DOCUMENTS.clear()
        DOCUMENTS[document_id] = {
            "status": "loading",
            "message": "Extracting syllabus text and preparing the chat model.",
            "rag": None,
        }

    MODEL_EXECUTOR.submit(_build_index, document_id, file_path)
    return {"documentId": document_id, "status": "loading"}


@app.get("/api/documents/{document_id}/status")
async def document_status(document_id: str) -> dict[str, str]:
    with DOCUMENTS_LOCK:
        record = DOCUMENTS.get(document_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Syllabus not found.")
        return {
            "status": str(record["status"]),
            "message": str(record["message"]),
        }


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    with DOCUMENTS_LOCK:
        record = DOCUMENTS.get(request.document_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Syllabus not found.")
        if record["status"] != "ready" or record["rag"] is None:
            raise HTTPException(
                status_code=409,
                detail="The syllabus is still being prepared.",
            )
        rag = record["rag"]

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Enter a question.")

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            MODEL_EXECUTOR,
            lambda: rag.ask_full(
                request.question,
                top_k=request.top_k,
                strategy=request.strategy or "auto",
                filters=RetrievalFilters(
                    course_id=request.course_id,
                    semester=request.semester,
                    doc_type=request.doc_type,
                ),
                conversation_history=[
                    {"role": turn.role, "content": turn.content}
                    for turn in request.conversation_history[-6:]
                ],
            ),
        )
    except Exception as exc:
        LOGGER.exception("Could not answer a syllabus question")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "answer": result.answer,
        "sources": result.sources,
        "strategy": result.strategy,
        "retrieval_metadata": asdict(result.retrieval_metadata),
        "model_used": result.generation_result.model_used,
        "fallback_activated": result.generation_result.fallback_activated,
        "retrieval_latency_ms": result.retrieval_latency_ms,
        "generation_latency_ms": result.generation_latency_ms,
        "evaluation_latency_ms": result.evaluation_latency_ms,
        "total_latency_ms": result.total_latency_ms,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
