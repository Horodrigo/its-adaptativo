"""Testes do RAGService que rodam fora do Docker.

O carregamento tardio do índice permite testar o recorte dos textos isoladamente.
"""
from __future__ import annotations

from backend.tutor.rag import RAGService


def test_chunk_text_splits_large_content():
    content = " ".join([f"palavra{i}" for i in range(260)])
    chunks = RAGService._chunk_text(content, max_words=100, overlap=10)

    assert len(chunks) == 3
    assert chunks[0].startswith("palavra0")
    assert "palavra90" in chunks[1]
