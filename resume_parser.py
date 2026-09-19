"""
resume_parser.py
-----------------
Extracts plain text from a resume file, regardless of format (PDF, DOCX, TXT).
"""

from io import BytesIO
from pathlib import Path

import pdfplumber
import docx


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Extract raw text from a resume file given its bytes and original filename.
    Supports .pdf, .docx, and .txt.
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _extract_from_pdf(file_bytes)
    elif suffix == ".docx":
        return _extract_from_docx(file_bytes)
    elif suffix == ".txt":
        return file_bytes.decode("utf-8", errors="ignore")
    else:
        raise ValueError(
            f"Unsupported file type: {suffix}. Please upload a PDF, DOCX, or TXT file."
        )


def _extract_from_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def _extract_from_docx(file_bytes: bytes) -> str:
    document = docx.Document(BytesIO(file_bytes))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)
