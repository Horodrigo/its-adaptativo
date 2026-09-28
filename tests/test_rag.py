"""Testes do RAGService que rodam fora do Docker.

Stubs para chromadb/sentence-transformers permitem testar a lógica pura
(chunking) sem as dependências pesadas do container.
"""
from __future__ import annotations

import sys
import unittest.mock as mock

# Stubs para dependências pesadas não disponíveis fora do container.
# `chromadb.utils` precisa existir como atributo para o `from ... import`.
_chromadb_stub = mock.MagicMock()
sys.modules.setdefault("chromadb", _chromadb_stub)
sys.modules.setdefault("chromadb.utils", _chromadb_stub.utils)
sys.modules.setdefault("sentence_transformers", mock.MagicMock())

from backend.tutor.rag import RAGService


def test_chunk_text_splits_large_content():
    content = " ".join([f"palavra{i}" for i in range(260)])
    chunks = RAGService._chunk_text(content, max_words=100, overlap=10)

    assert len(chunks) == 3
    assert chunks[0].startswith("palavra0")
    assert "palavra90" in chunks[1]
