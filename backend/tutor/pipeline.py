from __future__ import annotations

from datetime import datetime, timezone
import re

import httpx
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db.models import InstructorReviewItem
from backend.kt.tracker import KnowledgeTracker
from backend.kt.codebench import Guidance, LABELS, MODULES, module_for
from backend.tutor.classifier import IntentClassifier, StudentIntent
from backend.tutor.guardrails import GuardrailReport, concept_review, run_guardrails
from backend.tutor.rag import RAGService
from backend.tutor.activities import activity, topic_for
from backend.tutor.socratic import build_prompt
from backend.tutor.verification import (
	index_disclosure, index_hint, replacement, suspect_claim, verify_draft,
)


class TutorPipelineService:
	def __init__(self, rag_service: RAGService | None = None) -> None:
		self.settings = get_settings()
		self.rag_service = rag_service or RAGService()
		self.classifier = IntentClassifier()
		self.tracker = KnowledgeTracker()

	def call_ollama(self, prompt: str) -> str | None:
		payload = {
			"model": self.settings.ollama_model,
			"prompt": prompt,
			"stream": False,
			"options": {"temperature": 0.3},
		}
		if self.settings.tutor_seed is not None:
			payload["options"]["seed"] = self.settings.tutor_seed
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

		return None

	def unavailable_message(self) -> str:
		return (
			"I could not reach the local LLM. Tell me what you have tried and what error appeared."
			if self.settings.tutor_language == "en" else
			"Nao consegui acessar o LLM local neste momento. "
			"Vamos continuar de forma guiada: descreva o que voce ja tentou e qual erro apareceu."
		)

	def postprocess_remove_direct_solutions(self, response_text: str) -> str:
		text = response_text.strip()

		# Remove blocos de codigo completos para evitar entrega de solucao final.
		removed_note = "[code removed by guardrail]" if self.settings.tutor_language == "en" else "[trecho de codigo removido pelo guardrail]"
		text = re.sub(r"```[\s\S]*?```", removed_note, text)

		# Reduz respostas com assinatura de codigo pronto.
		direct_code_signatures = [
			r"(?im)^\s*def\s+\w+\s*\(",
			r"(?im)^\s*class\s+\w+\s*[:\(]",
			r"(?im)^\s*(from\s+\w+\s+import\s+|import\s+\w+)",
		]
		has_direct_code = any(re.search(pattern, text) for pattern in direct_code_signatures)
		if has_direct_code:
			return (
				"Let's avoid giving the complete solution. Tell me which part you have implemented "
				"and where you got stuck so I can guide you with the next hint."
				if self.settings.tutor_language == "en" else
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
		adaptive: bool = True,
	) -> dict:
		intent: StudentIntent = self.classifier.classify(question)
		context_items = self.rag_service.search(query=question, limit=self.settings.rag_top_k)

		policy = Guidance(module_for(skill_id), "no_history")
		if db is not None:
			policy = self.tracker.hint(db=db, student_id=student_id, skill_id=skill_id,
			                           course_id=course_id, enabled=adaptive)
		if intent == StudentIntent.FORA_DE_ESCOPO:
			policy = Guidance(None, "out_of_scope")

		prompt = build_prompt(
			student_id=student_id,
			course_id=course_id,
			question=question,
			context_items=context_items,
			intent=intent,
			level=policy.level,
			module=LABELS[MODULES.index(policy.module)] if policy.module else None,
			language=self.settings.tutor_language,
		)
		llm_response = self.call_ollama(prompt)
		draft = llm_response or self.unavailable_message()
		documents = [item.document for item in context_items]
		report = run_guardrails(
			response_text=draft, context_documents=documents, question=question,
			context_distances=[float(item.distance) for item in context_items],
			embed_fn=self._safe_embed_fn() if documents else None,
			language=self.settings.tutor_language,
		)
		delivered, generation = draft, "ollama" if llm_response else "unavailable"
		if llm_response and intent != StudentIntent.FORA_DE_ESCOPO:
			review = self._review(question, draft, documents, policy, report)
			if review:
				reason, delivered = review
				generation = "review_hint"
				report.details["proposed_level"] = policy.level
				report.details["proposed_reason"] = policy.reason
				report.details["held_for"] = reason
				if not documents and reason == "retrieval_baixa_confianca":
					generation = "insufficient_context"
				elif not report.details.get("strategy_retained"):
					policy = Guidance(policy.module, "instructor_review")
				if reason not in report.alerts:
					report.alerts.append(reason)
				report.needs_instructor_review = True
		elif llm_response:
			delivered = ("I can help with the course programming topics. Which exercise are you working on?"
			             if self.settings.tutor_language == "en" else
			             "Posso ajudar com os temas de programação do curso. Em qual exercício você está trabalhando?")
			generation = "out_of_scope"
		if report.needs_instructor_review and db is not None and llm_response:
			db.add(InstructorReviewItem(
				student_id=student_id, course_id=course_id, question=question,
				response=draft, alerts=",".join(report.alerts),
			))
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
			"response": delivered,
			"guidance": vars(policy),
			"generation": generation,
			"intent": intent.value,
			"context_used": context_used,
			"guardrails": report.as_dict(),
			"timestamp": datetime.now(timezone.utc).isoformat(),
		}

	def _review(self, question: str, draft: str, documents: list[str], policy: Guidance,
	            report: GuardrailReport) -> tuple[str, str] | None:
		"""As regras e a segunda leitura examinam o original, nunca uma pista já filtrada."""
		language = self.settings.tutor_language
		known_error = concept_review(policy.module, draft, language)
		if known_error:
			return known_error
		reason = suspect_claim(question, draft)
		topic = topic_for(question)
		if report.low_retrieval_confidence:
			reason = "retrieval_baixa_confianca"
		elif reason == "revisar_centro_ambiguo" or index_disclosure(question, draft):
			report.details["strategy_retained"] = True
			if not reason:
				report.direct_solution_alert = True
			return reason or "solucao_direta", index_hint(policy.level, language)
		elif report.direct_solution_alert:
			reason = "solution"
		elif not reason:
			# Mascarar interrogações em literais sem apagar conteúdo após a pergunta.
			prose = re.sub(r"""`[^`\n]*`|"[^"\n]*"|'[^'\n]*'""", "LITERAL", draft).strip()
			if prose.count("?") > 1:
				reason = "perguntas_multiplas"
			elif "?" in prose and not prose.rstrip(" *").endswith("?"):
				reason = "resposta_apos_pergunta"
			elif len(draft.split()) > 80:
				reason = "formato_pista"
			elif report.fidelity_alert:
				reason = "fidelidade_baixa"
			elif report.language_alert:
				reason = "idioma_inconsistente"
			else:
				verdict = verify_draft(self.settings, question, documents, draft)
				report.details["verification"] = verdict
				if verdict not in {"ok", "ok_rechecked"}:
					reason = verdict
				elif "?" not in prose:
					reason = "formato_pista"
		if not reason:
			return None
		if reason in {"solution", "revelar_inicio_produto", "resultado_explicito", "codigo_solicitado"}:
			report.direct_solution_alert = True
			if reason == "solution":
				reason = "solucao_direta"
		if reason in {"incorrect", "unsupported"} or reason.startswith("revisar_"):
			report.fidelity_alert = True
		# Sem documentos ou com construção essencial ausente, não improvisar a explicação.
		gaps = set(report.details.get("missing_terms", []))
		if not documents or gaps - {"sem_termos_comuns"}:
			return reason, replacement("retrieval_baixa_confianca", language)
		if reason == "perguntas_multiplas" and re.search(r"padrão|default", question, re.I) and re.search(
				r"parâmetro|argument|parameter", question, re.I):
			return reason, replacement("revisar_parametro_padrao", language)
		hint = activity(topic, policy.level, language)
		if hint:
			report.details.update(strategy_retained=True, activity=topic)
			if reason in {"retrieval_baixa_confianca", "unsupported", "fidelidade_baixa"}:
				prefix = ("The excerpts do not confirm the explanation. " if language == "en"
				          else "Os trechos não confirmam a explicação. ")
				hint = prefix + hint
			return reason, hint
		return reason, replacement("solution" if reason == "solucao_direta" else reason, language)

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
