"""Testes dos guardrails do pipeline tutoral (etapa 5, verificadores i-v)."""
from __future__ import annotations

from backend.tutor.guardrails import (
    RETRIEVAL_DISTANCE_THRESHOLD,
    check_direct_solution,
    check_fidelity,
    check_language,
    check_retrieval_confidence,
    run_guardrails,
)


# --- (ii) confiança de retrieval ------------------------------------------

def test_retrieval_confidence_ok():
    alert, best = check_retrieval_confidence([0.30, 0.55])
    assert alert is False
    assert best == 0.30


def test_retrieval_confidence_low():
    alert, _ = check_retrieval_confidence([RETRIEVAL_DISTANCE_THRESHOLD + 0.1])
    assert alert is True


def test_retrieval_confidence_empty_context():
    alert, best = check_retrieval_confidence([])
    assert alert is True
    assert best is None


# --- (i) fidelidade ---------------------------------------------------------

def test_fidelity_lexical_overlap_ok():
    context = ["Uma lista em Python armazena elementos ordenados e mutáveis."]
    response = "Como vimos, a lista armazena elementos ordenados; pense no que muda."
    alert, details = check_fidelity(response, context)
    assert alert is False
    assert details["method"] == "lexical"


def test_fidelity_lexical_overlap_low():
    context = ["Compreensões de lista criam listas de forma concisa."]
    response = "Bananas amarelas voam sobre montanhas geladas durante tempestades."
    alert, _ = check_fidelity(response, context)
    assert alert is True


def test_fidelity_with_embeddings():
    # embed_fn fake: resposta idêntica ao contexto => similaridade 1.0
    def fake_embed(texts):
        return [[1.0, 0.0] for _ in texts]

    alert, details = check_fidelity("qualquer", ["contexto"], embed_fn=fake_embed)
    assert alert is False
    assert details["method"] == "embedding"
    assert details["best_similarity"] == 1.0


def test_fidelity_skipped_without_context():
    alert, details = check_fidelity("resposta", [])
    assert alert is False
    assert details["method"] == "skipped"


# --- (iii) solução direta ---------------------------------------------------

def test_direct_solution_code_fence():
    assert check_direct_solution("Aqui está:\n```python\nprint(1)\n```") is True


def test_direct_solution_def():
    assert check_direct_solution("def resolver(x):\n    return x") is True


def test_direct_solution_clean():
    assert check_direct_solution("Pense: quais são os índices válidos da lista?") is False


# --- (iv) idioma ------------------------------------------------------------

def test_language_portuguese_ok():
    text = (
        "Vamos pensar juntos: o que acontece quando o índice ultrapassa o "
        "tamanho da lista? Qual valor a função range produz nesse caso?"
    )
    alert, _ = check_language(text)
    assert alert is False


def test_language_english_alert():
    text = (
        "The answer is that you should check the range of the list and "
        "then you would see that the index is out of bounds here."
    )
    alert, _ = check_language(text)
    assert alert is True


def test_language_short_text_no_alert():
    alert, _ = check_language("Ok!")
    assert alert is False


def test_language_english_configuration():
    english = "What would you expect the code to do with each item in your list?"
    portuguese = "O que você espera que o código faça com cada item da sua lista?"
    assert check_language(english, language="en")[0] is False
    assert check_language(portuguese, language="en")[0] is True
    report = run_guardrails(
        response_text=english, context_documents=[english],
        context_distances=[0.1], language="en",
    )
    assert report.language_alert is False


# --- (v) roteador IITL ------------------------------------------------------

def test_iitl_routes_with_two_alerts():
    # Resposta em inglês (alerta idioma) sem relação com o contexto (alerta fidelidade)
    report = run_guardrails(
        response_text=(
            "The quick brown fox jumps over the lazy dog and then you should "
            "always remember that the answer is within the range check."
        ),
        context_documents=["Compreensões de lista criam listas de forma concisa."],
        context_distances=[0.2],
    )
    assert report.needs_instructor_review is True
    assert len(report.alerts) >= 2


def test_iitl_not_routed_when_clean():
    report = run_guardrails(
        response_text=(
            "Como o material do curso explica, uma lista em Python armazena "
            "elementos ordenados. O que acontece quando o índice chega ao fim?"
        ),
        context_documents=[
            "Uma lista em Python armazena elementos ordenados e mutáveis. "
            "O índice começa em zero e vai até o tamanho menos um."
        ],
        context_distances=[0.25],
    )
    assert report.needs_instructor_review is False
    assert report.alerts == []
