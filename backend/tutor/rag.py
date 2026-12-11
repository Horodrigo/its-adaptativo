from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from functools import cached_property
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db.models import IndexedMaterial
from backend.tutor.relevance import rerank


@dataclass
class RetrievalResult:
	document: str
	metadata: dict
	distance: float


class RAGService:
	def __init__(self) -> None:
		settings = get_settings()
		self.settings = settings
		# Diretorios usados para ler materiais e persistir o indice vetorial.
		self.materials_path = Path(settings.course_materials_path)
		self.chroma_path = Path(settings.chroma_path)

	@cached_property
	def embedding_function(self):
		from chromadb.utils import embedding_functions
		return embedding_functions.SentenceTransformerEmbeddingFunction(
			model_name=self.settings.embedding_model_name
		)

	@cached_property
	def collection(self):
		import chromadb
		self.chroma_path.mkdir(parents=True, exist_ok=True)
		self.client = chromadb.PersistentClient(path=str(self.chroma_path))
		return self.client.get_or_create_collection(
			name=self.settings.chroma_collection_name,
			embedding_function=self.embedding_function,
			metadata={"hnsw:space": "cosine"},
		)

	def embed_texts(self, texts: list[str]) -> list[list[float]]:
		# Reusa o modelo de embeddings do indice para outros verificadores (guardrails).
		return self.embedding_function(texts)

	def list_material_files(self) -> list[Path]:
		self.materials_path.mkdir(parents=True, exist_ok=True)
		# Suporta apenas formatos textuais simples neste MVP.
		return sorted(
			[path for path in self.materials_path.rglob("*") if path.is_file() and path.suffix.lower() in {".txt", ".md"}]
		)

	def index_materials(self, db: Session) -> dict:
		indexed_files = 0
		skipped_files = 0
		total_chunks = 0

		for file_path in self.list_material_files():
			content = file_path.read_text(encoding="utf-8").strip()
			if not content:
				skipped_files += 1
				continue

			content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
			source_key = str(file_path.relative_to(self.materials_path))
			existing = db.query(IndexedMaterial).filter(IndexedMaterial.source_path == source_key).one_or_none()

			# Evita reindexar arquivos que nao mudaram desde a ultima execucao.
			if existing and existing.content_hash == content_hash:
				skipped_files += 1
				continue

			if existing:
				self._delete_existing_chunks(source_key)

			chunks = self._chunk_text(content)
			if not chunks:
				skipped_files += 1
				continue

			ids = [f"{source_key}:{index}" for index in range(len(chunks))]
			# Metadados ajudam a rastrear a origem do chunk no resultado da busca.
			metadatas = [
				{
					"source": source_key,
					"title": file_path.stem,
					"chunk_index": index,
				}
				for index in range(len(chunks))
			]

			self.collection.add(ids=ids, documents=chunks, metadatas=metadatas)

			preview = content[:250]
			if existing is None:
				existing = IndexedMaterial(
					source_path=source_key,
					title=file_path.stem,
					content_hash=content_hash,
					chunk_count=len(chunks),
					content_preview=preview,
				)
				db.add(existing)
			else:
				existing.title = file_path.stem
				existing.content_hash = content_hash
				existing.chunk_count = len(chunks)
				existing.content_preview = preview

			indexed_files += 1
			total_chunks += len(chunks)

		db.commit()
		return {
			"indexed_files": indexed_files,
			"skipped_files": skipped_files,
			"total_chunks": total_chunks,
		}

	def search(self, query: str, limit: int = 3) -> list[RetrievalResult]:
		# Mantém a mesma lista de candidatos para as consultas usuais de 1 a 10 trechos.
		count = self.collection.count()
		if not count or limit <= 0:
			return []
		results = self.collection.query(query_texts=[query], n_results=min(count, max(limit, 64)))
		documents = results.get("documents", [[]])[0]
		metadatas = results.get("metadatas", [[]])[0]
		distances = results.get("distances", [[]])[0]

		candidates = [
			RetrievalResult(document=document, metadata=metadata, distance=distance)
			for document, metadata, distance in zip(documents, metadatas, distances)
		]
		return rerank(query, candidates)[:limit]

	def _delete_existing_chunks(self, source_key: str) -> None:
		# Remove chunks antigos antes de inserir nova versao do arquivo.
		self.collection.delete(where={"source": source_key})

	@staticmethod
	def _chunk_text(content: str, max_words: int = 120, overlap: int = 20) -> list[str]:
		# Chunking com sobreposicao para preservar contexto entre pedaços vizinhos.
		normalized = re.sub(r"\s+", " ", content).strip()
		words = normalized.split(" ")
		if not words:
			return []

		chunks: list[str] = []
		start = 0
		while start < len(words):
			end = min(start + max_words, len(words))
			chunks.append(" ".join(words[start:end]))
			if end == len(words):
				break
			start = max(end - overlap, start + 1)
		return chunks
