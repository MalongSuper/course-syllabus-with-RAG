"""Metadata-aware document chunking.

Each chunk retains the metadata required for filtered retrieval:

* ``course_id`` -- course associated with the document
* ``semester`` -- academic semester
* ``doc_type`` -- document category (syllabus, schedule, outline, assessment policy, ...)
* ``page_number`` -- original PDF page number
* ``chunk_id`` -- unique chunk identifier
* ``source`` -- original document filename

Metadata is extracted heuristically from the document text and filename, so no
manual tagging is required. It is used to filter and organize retrieved chunks
without excluding relevant information when the user gives no constraints.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Course code patterns such as "CS 250", "CS106", "IT203".
_COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,4})\s*(\d{3}[A-Z]?)\b")
# Course label patterns such as "Mã môn học: CS106" / "Course Code: CS106".
_COURSE_LABEL_RE = re.compile(
    r"(?:course\s*code|mã\s*m[oò]n\s*h[oò]c|subject\s*code)\s*[:#]\s*([A-Z0-9]{3,10})",
    re.IGNORECASE,
)
# Semester patterns such as "Fall 2024", "Spring 2025", "Học kỳ 2", "2024-2025".
_SEMESTER_RE = re.compile(
    r"\b(Fall|Spring|Summer|Winter)\s+20\d{2}\b|\b(H\.?k\s*)?(\d)\s*/\s*20\d{2}\b"
    r"|\b(20\d{2})\s*[-–]\s*(20\d{2})\b|\b(Học\s+kỳ|hoc\s+ky)\s*(\d+)\b",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    """A text chunk with PDF coordinates and retrieval metadata."""

    chunk_id: str
    text: str
    source: str
    page: int | None
    course_id: str | None
    semester: str | None
    doc_type: str
    chunk_index: int
    rects: list[tuple[float, float, float, float]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "course_id": self.course_id,
            "semester": self.semester,
            "doc_type": self.doc_type,
            "chunk_index": self.chunk_index,
            "rects": self.rects,
            "metadata": dict(self.metadata),
        }


def extract_course_id(full_text: str, filename: str) -> str | None:
    """Best-effort course identifier from document text or filename."""
    match = _COURSE_LABEL_RE.search(full_text)
    if match:
        return match.group(1).upper()
    match = _COURSE_CODE_RE.search(full_text)
    if match:
        return f"{match.group(1).upper()}{match.group(2).upper()}"
    stem = Path(filename).stem.upper()
    match = _COURSE_CODE_RE.search(stem)
    if match:
        return f"{match.group(1).upper()}{match.group(2).upper()}"
    return None


def extract_semester(full_text: str) -> str | None:
    """Best-effort academic semester from document text."""
    match = _SEMESTER_RE.search(full_text)
    if not match:
        return None
    groups = [g for g in match.groups() if g]
    return " ".join(groups).strip()


DOC_TYPE_KEYWORDS: dict[str, list[str]] = {
    "syllabus": ["syllabus", "chương trình", "đề cương", "course description"],
    "schedule": ["schedule", "lịch", "weekly", "tuần", "calendar"],
    "assessment_policy": [
        "assessment",
        "grading",
        "đánh giá",
        "chấm điểm",
        "examination policy",
        "exam policy",
    ],
    "course_outline": ["outline", "outline of", "mục lục", "table of contents"],
}


def detect_doc_type(full_text: str) -> str:
    """Detect document category from headings and keywords."""
    text_lower = full_text.lower()
    scores: dict[str, int] = {}
    for doc_type, keywords in DOC_TYPE_KEYWORDS.items():
        scores[doc_type] = sum(1 for kw in keywords if kw in text_lower)
    best = max(scores, key=lambda k: scores[k])  # type: ignore[arg-type]
    if scores[best] == 0:
        return "syllabus"
    return best


def extract_document_metadata(full_text: str, filename: str) -> dict[str, str | None]:
    """Extract course_id, semester, and doc_type from a document."""
    return {
        "course_id": extract_course_id(full_text, filename),
        "semester": extract_semester(full_text),
        "doc_type": detect_doc_type(full_text),
    }


def make_chunk_id(source: str, page: int | None, chunk_index: int) -> str:
    """Stable unique identifier for a chunk."""
    page_part = str(page) if page is not None else "na"
    return f"{source}::p{page_part}::c{chunk_index}"


def new_chunk_id() -> str:
    """Random unique identifier (fallback when stable ids are not usable)."""
    return uuid.uuid4().hex[:12]
