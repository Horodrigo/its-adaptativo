"""Guardrails do pipeline tutoral — etapa 5 do motor tutoral.

Implementa os cinco verificadores descritos na arquitetura:
  (i)   fidelidade ao contexto recuperado (similaridade resposta x trechos RAG);
  (ii)  detector de baixa confianca de retrieval (distancia minima acima do limiar);
  (iii) filtro de solucao direta de segunda camada (independente do pos-processamento);
  (iv)  validador linguistico do idioma configurado (portugues ou ingles);
  (v)   roteador IITL (Instructor-in-the-Loop): >= 2 alertas => revisao docente.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from backend.tutor.relevance import coverage_gaps

# Limiar de distancia cosseno (ChromaDB, hnsw:space=cosine): acima disso o
# trecho recuperado e considerado pouco relacionado a pergunta.
RETRIEVAL_DISTANCE_THRESHOLD = 0.65
# Similaridade cosseno minima entre resposta e melhor trecho RAG (fidelidade).
FIDELITY_MIN_SIMILARITY = 0.35
# Fallback lexical: fracao minima de palavras de conteudo da resposta presentes
# no contexto recuperado.
FIDELITY_MIN_LEXICAL_OVERLAP = 0.15

# Marcadores linguisticos simples para o validador de portugues tecnico.
_PT_MARKERS = {
    "que", "para", "uma", "não", "nao", "como", "você", "voce", "qual",
    "então", "entao", "código", "codigo", "função", "funcao", "isso",
    "está", "esta", "são", "sao", "mais", "pode", "quando", "cada",
}
_EN_MARKERS = {
    "the", "and", "you", "your", "this", "that", "with", "have",
    "would", "should", "here", "there", "what", "when", "code",
}

_DIRECT_CODE_PATTERNS = [
    re.compile(r"(?im)^\s*def\s+\w+\s*\("),
    re.compile(r"(?im)^\s*class\s+\w+\s*[:\(]"),
    re.compile(r"(?im)^\s*(from\s+\w+\s+import\s+|import\s+\w+)"),
]

_WORD_RE = re.compile(r"[a-zà-ÿ]{4,}", re.IGNORECASE)


@dataclass
class GuardrailReport:
    """Resultado consolidado dos cinco verificadores."""

    fidelity_alert: bool = False
    low_retrieval_confidence: bool = False
    direct_solution_alert: bool = False
    language_alert: bool = False
    needs_instructor_review: bool = False
    alerts: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "fidelity_alert": self.fidelity_alert,
            "low_retrieval_confidence": self.low_retrieval_confidence,
            "direct_solution_alert": self.direct_solution_alert,
            "language_alert": self.language_alert,
            "needs_instructor_review": self.needs_instructor_review,
            "alerts": list(self.alerts),
            "details": dict(self.details),
        }


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text)}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# Verificadores individuais
# ---------------------------------------------------------------------------

def check_retrieval_confidence(distances: Sequence[float]) -> tuple[bool, float | None]:
    """(ii) True (alerta) se nenhum trecho recuperado supera o limiar de similaridade."""
    if not distances:
        return True, None
    best = min(distances)
    return best > RETRIEVAL_DISTANCE_THRESHOLD, best


def check_fidelity(
    response_text: str,
    context_documents: Sequence[str],
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> tuple[bool, dict]:
    """(i) True (alerta) se a resposta se afasta semanticamente dos trechos RAG.

    Usa embeddings quando `embed_fn` esta disponivel (dentro do container, o
    proprio modelo de embeddings do RAG); caso contrario recorre a sobreposicao
    lexical de palavras de conteudo.
    """
    if not context_documents:
        # Sem contexto nao ha o que conferir; a etapa (ii) ja sinaliza o caso.
        return False, {"method": "skipped"}

    if embed_fn is not None:
        try:
            vectors = embed_fn([response_text, *context_documents])
            resp_vec, ctx_vecs = vectors[0], vectors[1:]
            best_sim = max(_cosine(resp_vec, v) for v in ctx_vecs)
            return best_sim < FIDELITY_MIN_SIMILARITY, {
                "method": "embedding",
                "best_similarity": round(best_sim, 4),
            }
        except Exception:
            pass  # cai no metodo lexical

    resp_words = _content_words(response_text)
    if not resp_words:
        return False, {"method": "lexical", "overlap": None}
    ctx_words: set[str] = set()
    for doc in context_documents:
        ctx_words |= _content_words(doc)
    overlap = len(resp_words & ctx_words) / len(resp_words)
    return overlap < FIDELITY_MIN_LEXICAL_OVERLAP, {
        "method": "lexical",
        "overlap": round(overlap, 4),
    }


def check_direct_solution(response_text: str) -> bool:
    """(iii) True (alerta) se a resposta contem codigo completo/solucao explicita."""
    if '```' in response_text or re.search(r"(?im)^\s*(?:return\s+|(?:for|while)\b[^\n:]+:\s*\S)", response_text):
        return True
    return any(p.search(response_text) for p in _DIRECT_CODE_PATTERNS)


def check_language(response_text: str, language: str = "pt") -> tuple[bool, dict]:
    """(iv) True (alerta) se a resposta diverge do idioma configurado.

    Heuristica leve: compara marcadores lexicais de portugues e ingles.
    """
    tokens = re.findall(r"[a-zà-ÿ]+", response_text.lower())
    if len(tokens) < 8:
        return False, {"pt_hits": None, "en_hits": None}
    pt_hits = sum(1 for t in tokens if t in _PT_MARKERS)
    en_hits = sum(1 for t in tokens if t in _EN_MARKERS)
    if language == "en":
        alert = en_hits == 0 or pt_hits > en_hits * 2
    else:
        alert = pt_hits == 0 or en_hits > pt_hits * 2
    return alert, {"pt_hits": pt_hits, "en_hits": en_hits}


# ---------------------------------------------------------------------------
# Orquestrador
# ---------------------------------------------------------------------------

def run_guardrails(
    *,
    response_text: str,
    context_documents: Sequence[str],
    context_distances: Sequence[float],
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    language: str = "pt",
    question: str = "",
) -> GuardrailReport:
    """Executa os verificadores (i)-(iv) e aplica o roteador IITL (v)."""
    report = GuardrailReport()

    report.fidelity_alert, fidelity_details = check_fidelity(
        response_text, context_documents, embed_fn=embed_fn
    )
    report.details["fidelity"] = fidelity_details
    if report.fidelity_alert:
        report.alerts.append("fidelidade_baixa")

    report.low_retrieval_confidence, best_distance = check_retrieval_confidence(
        context_distances
    )
    report.details["best_distance"] = best_distance
    gaps = coverage_gaps(question, list(context_documents)) if question else []
    if gaps:
        report.low_retrieval_confidence = True
        report.details["missing_terms"] = gaps
    if report.low_retrieval_confidence:
        report.alerts.append("retrieval_baixa_confianca")

    report.direct_solution_alert = check_direct_solution(response_text)
    if report.direct_solution_alert:
        report.alerts.append("solucao_direta")

    report.language_alert, lang_details = check_language(response_text, language)
    report.details["language"] = lang_details
    if report.language_alert:
        report.alerts.append("idioma_inconsistente")

    # (v) Roteador IITL: dois ou mais alertas => revisao docente assincrona.
    report.needs_instructor_review = len(report.alerts) >= 2
    return report


# Triagem de afirmações a conferir. Um sinal indica risco e não prova um erro.
def concept_review(module: str | None, answer: str, language: str) -> tuple[str, str] | None:
    text = " ".join(answer.casefold().split())
    if module == "vetores_strings" and re.search(r"\blen\b", text) and re.search(
        r"\binefficient\b|\bslow\b|linear time|o\(n\)|ineficiente|\blent[oa]\b|tempo linear", text
    ):
        return "revisar_custo_len", (
            "Check the list length at the point of access. How does the requested index compare with that length?"
            if language == "en" else
            "Confira o tamanho da lista no momento do acesso. Como o índice desejado se compara com esse tamanho?"
        )
    if module == "while" and re.search(
        r"(?:will|must|always|would this cause|guarantees?).{0,50}(?:one (?:time|iteration) too many|one (?:extra|more)|an extra iteration)"
        r"|(?:sempre|vai|irá|garante).{0,45}uma (?:vez|iteração) a mais"
        r"|(?:if not|caso contrário).{0,32}(?:always be true|sempre verdadeir[ao])", text
    ):
        return "revisar_parada_while", (
            "Trace the counter immediately before each test. When does the condition first become false?"
            if language == "en" else
            "Acompanhe o contador antes de cada teste. Quando a condição se torna falsa pela primeira vez?"
        )
    if module == "for":
        # Se o valor repetido tem sucessores distintos, perguntar pelo próximo sem dizer
        # a posição ou ocorrência permite mais de uma resposta.
        for values in re.findall(r"\[(-?\d+(?:\s*,\s*-?\d+)+)\]", text):
            items = [int(x) for x in values.split(",")]
            for q in re.finditer(r"(?:next (?:value|element|number) after|(?:valor|elemento) (?:após|depois de))\s*\x60?(-?\d+)\b", text):
                target = int(q[1])
                nxt = {items[i+1] if i+1 < len(items) else None for i,x in enumerate(items) if x == target}
                if len(nxt) > 1:
                    return "revisar_ocorrencia_for", (
                        "Trace the positions in order. Which element follows the first occurrence of the repeated value?"
                        if language == "en" else
                        "Percorra as posições em ordem. Qual elemento vem depois da primeira ocorrência do valor repetido?"
                    )
    return None
