from __future__ import annotations

from datetime import datetime, timezone
import re

import httpx
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db.models import InstructorReviewItem
from backend.kt.tracker import KnowledgeTracker
from backend.tutor.classifier import IntentClassifier, StudentIntent
from backend.tutor.guardrails import GuardrailReport, run_guardrails
from backend.tutor.rag import RAGService, RetrievalResult
from backend.tutor.socratic import build_prompt


class TutorPipelineService:
	def __init__(self, rag_service: RAGService | None = None) -> None:
		self.settings = get_settings()
		self.rag_service = rag_service or RAGService()
		self.classifier = IntentClassifier()
		self.tracker = KnowledgeTracker()

	def call_ollama(self, prompt: str) -> str:
		payload = {
			"model": self.settings.ollama_model,
			"prompt": prompt,
			"stream": False,
			"options": {"temperature": 0.3},
		}
		endpoint = f"{self.settings.ollama_base_url.rstrip('/')}/api/generate"

		try:
			with httpx.Client(timeout=self.settings.ollama_timeout_seconds) as client:
				response = client.post(endpoint, json=payload)
				response.raise_for_status()
				data = response.json()
				raw_text = data.get("response", "").strip()
				if raw_text:
					return raw_text
		except Exception:
			pass

		return (
			"Nao consegui acessar o LLM local neste momento. "
			"Vamos continuar de forma guiada: descreva o que voce ja tentou e qual erro apareceu."
		)

	def postprocess_remove_direct_solutions(self, response_text: str) -> str:
		text = response_text.strip()

		# Remove blocos de codigo completos para evitar entrega de solucao final.
		text = re.sub(r"```[\\s\\S]*?```", "[trecho de codigo removido pelo guardrail]", text)

		# Reduz respostas com assinatura de codigo pronto.
		direct_code_signatures = [
			r"(?im)^\s*def\s+\w+\s*\(",
			r"(?im)^\s*class\s+\w+\s*[:\(]",
			r"(?im)^\s*(from\s+\w+\s+import\s+|import\s+\w+)",
		]
		has_direct_code = any(re.search(pattern, text) for pattern in direct_code_signatures)
		if has_direct_code:
			return (
				"Vamos evitar entregar a solucao completa agora. "
				"Posso te ajudar por etapas: explique qual parte voce ja implementou "
				"e em qual ponto travou para eu te guiar com a proxima dica."
			)

		return text

	def chat(
		self,
		*,
		student_id: str,
		question: str,
		course_id: str,
		skill_id: str | None = None,
		db: Session | None = None,
	) -> dict:
		intent: StudentIntent = self.classifier.classify(question)
		context_items = self.rag_service.search(query=question, limit=self.settings.rag_top_k)

		# Consulta maestria atual para enriquecer o prompt (opcional)
		mastery: float | None = None
		if db is not None and skill_id:
			mastery = self.tracker.get_mastery(
				db=db, student_id=student_id, skill_id=skill_id, course_id=course_id
			)

		prompt = build_prompt(
			student_id=student_id,
			course_id=course_id,
			question=question,
			context_items=context_items,
			intent=intent,
			mastery=mastery,
		)
		llm_response = self.call_ollama(prompt)
		safe_response = self.postprocess_remove_direct_solutions(llm_response)

		# Etapa 5: guardrails (fidelidade, retrieval, solucao direta, idioma, IITL)
		report: GuardrailReport = run_guardrails(
			response_text=safe_response,
			context_documents=[item.document for item in context_items],
			context_distances=[float(item.distance) for item in context_items],
			embed_fn=self._safe_embed_fn(),
		)
		if report.needs_instructor_review and db is not None:
			db.add(
				InstructorReviewItem(
					student_id=student_id,
					course_id=course_id,
					question=question,
					response=safe_response,
					alerts=",".join(report.alerts),
				)
			)
			db.commit()

		context_used = [
			{
				"source": item.metadata.get("source", "desconhecido"),
				"title": item.metadata.get("title", "sem_titulo"),
				"chunk_index": int(item.metadata.get("chunk_index", -1)),
				"distance": float(item.distance),
				"document": item.document,
			}
			for item in context_items
		]

		return {
			"response": safe_response,
			"intent": intent.value,
			"context_used": context_used,
			"guardrails": report.as_dict(),
			"timestamp": datetime.now(timezone.utc).isoformat(),
		}

	def _safe_embed_fn(self):
		# Retorna a funcao de embeddings do RAG, ou None se indisponivel (ex.: testes).
		# O resultado da validacao e cacheado apos a primeira chamada.
		if not hasattr(self, "_embed_fn_cache"):
			try:
				embed = self.rag_service.embed_texts
				embed(["ping"])  # valida que a funcao opera neste ambiente
				self._embed_fn_cache = embed
			except Exception:
				self._embed_fn_cache = None
		return self._embed_fn_cache
