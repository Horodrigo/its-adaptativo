"""Regressões do tutor. Sem rede, modelo generativo ou índice persistente."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.kt.codebench import Guidance
from backend.tutor.classifier import StudentIntent
from backend.tutor.guardrails import check_direct_solution
from backend.tutor.pipeline import TutorPipelineService
from backend.tutor.rag import RAGService, RetrievalResult
from backend.tutor.relevance import coverage_gaps, terms
from backend.tutor.verification import index_disclosure, suspect_claim, verify_draft


class Collection:
    def __init__(self, documents):
        self.documents = documents

    def count(self):
        return len(self.documents)

    def query(self, query_texts, n_results):
        assert n_results <= self.count()
        return dict(documents=[self.documents[:n_results]],
                    metadatas=[[dict(chunk_index=i, source="curso") for i in range(n_results)]],
                    distances=[[0.31 + i * 0.03 for i in range(n_results)]])


def test_rerank_retains_raw_distance_and_promotes_late_evidence():
    rag = RAGService()
    rag.collection = Collection(["Python e funções", "Uma aula de Python", "Tipos de dados",
                                 "Escopo local de uma variável definida dentro da função."])
    first = rag.search("Qual o escopo de uma variável local?", limit=1)[0]
    assert first.metadata["chunk_index"] == 3 and first.distance == pytest.approx(0.40)
    assert rag.search("Qual o escopo de uma variável local?", limit=3)[0] == first
    assert len(rag.search("Python", limit=10)) == 4
    rag.collection = Collection([])
    assert rag.search("Alguma coisa?") == []


def test_keywords_survive_normalization():
    assert {"if", "or", "elif", "__init__", "funcao", "indice"} <= set(
        terms("If OR elif __init__ funções ÍNDICES"))
    assert not coverage_gaps("What does input return?", ["input() retorna uma string."])
    assert not coverage_gaps("How do I transpose a matrix?", ["Transposição de matrizes."])
    assert "elif" in coverage_gaps("if ou elif?", ["Comando if do Python."])


@pytest.mark.parametrize("draft", [
    "O primeiro índice é zero e o último é menos um.",
    "Você acessa o primeiro com texto[0] e o último com texto[-1].",
    "O índice final é −1. Como você usaria isso?",
    "The last index is -1, try it.",
])
def test_answers_in_plain_language_and_inline_code(draft):
    assert index_disclosure("Quais são os índices do primeiro e do último caractere?", draft)


def test_avoid_blocking_a_reasoning_step():
    assert not index_disclosure("Como acesso a última letra de uma string?", "Escreva LUZ. De qual lado você vai contar?")
    assert not index_disclosure("Como descubro o tamanho da lista?", "Analise a lista [0, 1]. Quantos itens ela contém?")
    assert not check_direct_solution("For each element, track the subtotal. Which value changes?")
    assert check_direct_solution("for x in xs: total += x")
    assert check_direct_solution(chr(96)*3+"python\nprint(2)")


@pytest.mark.parametrize("question,draft,expected", [
    ("Árvore binária de busca", "Se o valor da raiz for menor que o valor de um filho, ele deve ficar na subárvore esquerda.", "revisar_ordenacao_arvore"),
    ("Árvore binária de busca", "Os valores menores ficam à esquerda e os maiores à direita.", None),
    ("Como funciona __init__?", "Ele só pode ser chamado uma única vez.", "revisar_inicializacao"),
    ("Índices da string", 'Qual é o caractere que está no meio da palavra "JANELA"?', "revisar_centro_ambiguo"),
    ("Índices da string", 'Qual é o caractere central de "FLOR"?', "revisar_centro_ambiguo"),
    ("Index of a string", 'What is the middle letter of "boat"?', "revisar_centro_ambiguo"),
    ("Índices da string", 'Qual é o caractere central de "MAR"?', None),
    ("Índices da string", 'Quais são os dois caracteres centrais de "LAGO"?', None),
    ("Quando uso while?", "A condição é avaliada após cada iteração.", "revisar_teste_while"),
    ("Quando usar while?", "Leia linhas até que o arquivo seja fechado.", "revisar_teste_while"),
    ("How does while work?", "It always runs at least once.", "revisar_teste_while"),
    ("E se eu omitir um argumento com valor padrão?", "A função não consegue executar a lógica interna.", "revisar_parametro_padrao"),
    ("What if I omit a default argument?", "It raises a TypeError.", "revisar_parametro_padrao"),
    ("O que é um parâmetro padrão?", "Observe o valor definido para o parâmetro. O que muda quando ele é omitido?", None),
    ("Quando usar while?", "Confira a condição antes de cada iteração. E se ela já for falsa?", None),
])
def test_review_claims(question, draft, expected):
    assert suspect_claim(question, draft) == expected


def fake_tutor(monkeypatch, draft, document, verdict="ok"):
    service = TutorPipelineService.__new__(TutorPipelineService)
    service.settings = SimpleNamespace(tutor_language="pt", rag_top_k=3)
    hits = [RetrievalResult(document=document, metadata={"source": "curso"}, distance=0.15)] if document else []
    service.rag_service = SimpleNamespace(search=lambda **kw: hits)
    service.tracker = SimpleNamespace(hint=lambda **kw: Guidance(None, "unmapped"))
    service.classifier = SimpleNamespace(classify=lambda x: StudentIntent.DUVIDA_CONCEITUAL)
    service.call_ollama = lambda prompt: draft
    service._safe_embed_fn = lambda: lambda texts: [[1.0, 0.0]]*len(texts)
    monkeypatch.setattr("backend.tutor.pipeline.verify_draft", lambda *args: verdict)
    return service


@pytest.mark.parametrize("question,context,draft,verdict,reason", [
    ("Como usar elif?", "Python if", "É igual a usar if.", "ok", "retrieval_baixa_confianca"),
    ("Como transpor uma matriz?", "Variáveis em Python.", "Você pode usar zip().", "ok", "retrieval_baixa_confianca"),
    ("O que é um argumento padrão?", "Argumentos padrão são opcionais.", "A função não consegue executar.", "ok", "revisar_parametro_padrao"),
    ("Qual o último índice da string?", "Índices de uma string.", "Use texto[-1].", "ok", "solucao_direta"),
    ("Como somar os itens da lista?", "Soma da lista com for.", "Aqui está a resposta completa.", "solution", "solucao_direta"),
    ("Como funciona a soma?", "Soma de números.", "A soma sempre diminui.", "incorrect", "incorrect"),
    ("Como funciona a soma?", "Soma de números.", "Uma afirmação externa.", "unsupported", "unsupported"),
    ("Como funciona a soma?", "Soma de números.", "Texto não verificado.", "unavailable", "unavailable"),
    ("Como funciona a soma?", "", "Texto sem fontes.", "ok", "retrieval_baixa_confianca"),
])
def test_draft_only_goes_to_instructor(monkeypatch, question, context, draft, verdict, reason):
    service = fake_tutor(monkeypatch, draft, context, verdict)
    queue = []
    db = SimpleNamespace(add=queue.append, commit=lambda: None)
    data = service.chat(student_id="u", question=question, course_id="c", db=db)
    assert draft not in data["response"] and data["response"].endswith("?")
    assert data["guardrails"]["needs_instructor_review"]
    assert data["guardrails"]["details"]["held_for"] == reason
    assert len(queue) == 1 and queue[0].response == draft and reason in queue[0].alerts


def test_supported_hint_is_kept(monkeypatch):
    draft = "Pense em uma lista de três elementos. Como você acompanharia o total parcial?"
    service = fake_tutor(monkeypatch, draft, "Uma lista pode ser percorrida para calcular o total.")
    data = service.chat(student_id="u", question="Como somar uma lista?", course_id="c")
    assert data["response"] == draft and data["generation"] == "ollama"
    assert not data["guardrails"]["needs_instructor_review"]


@pytest.mark.parametrize("value,expected", [('{"verdict":"ok"}', "ok"), ("texto", "unavailable"),
                                            ('{"verdict":"other"}', "unavailable"), ("[]", "unavailable")])
def test_judge_requires_valid_label(monkeypatch, value, expected):
    def post(url, json, timeout):
        assert "student_id" not in json["prompt"] and json["options"]["temperature"] == 0
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"response": value})
    monkeypatch.setattr("backend.tutor.verification.httpx.post", post)
    settings = SimpleNamespace(ollama_base_url="http://localhost", ollama_model="fake", ollama_timeout_seconds=2)
    assert verify_draft(settings, "Questão", ["Passagem"], "Pista") == expected


@pytest.mark.parametrize("language", ["pt", "en"])
def test_index_fallback_preserves_strategy_and_suppresses_result(monkeypatch, language):
    question = "Como acessar o primeiro e o último índice de uma string?"
    service = fake_tutor(monkeypatch, "Use texto[0] e texto[-1].", "A string usa índices.")
    service.settings.tutor_language = language
    activities = set()
    for level in ("neutral", "guided", "standard", "challenge"):
        service.tracker = SimpleNamespace(hint=lambda **kw: Guidance("vetores_strings", "test", level))
        answer = service.chat(student_id="u", course_id="c", question=question,
                              db=SimpleNamespace(add=lambda x: None, commit=lambda: None))
        assert answer["guidance"]["level"] == level
        assert answer["guardrails"]["details"]["strategy_retained"]
        assert answer["generation"] == "review_hint"
        assert not index_disclosure(question, answer["response"])
        activities.add(answer["response"])
    assert len(activities) == 4


def test_no_answer_after_question_or_false_alarm_on_negation(monkeypatch):
    draft = "Qual o tipo retornado por input()?\n\nA resposta é uma string."
    service = fake_tutor(monkeypatch, draft, "input() lê uma string.")
    answer = service.chat(student_id="u", course_id="c", question="Como usar input()?")
    assert "resposta_apos_pergunta" in answer["guardrails"]["alerts"]
    assert draft != answer["response"]
    assert suspect_claim("O que é um argumento padrão?", "Omiti-lo não gera um erro.") is None


def test_fallback_helps_with_topic_without_repeating_false_claim(monkeypatch):
    tutor = fake_tutor(monkeypatch, "O resultado será outro texto.", "input() retorna uma string.", "incorrect")
    answer = tutor.chat(student_id="u", course_id="c", question="Como converter o valor de input()?")
    assert "outro texto" not in answer["response"] and "tipo" in answer["response"]
    assert answer["guardrails"]["details"]["strategy_retained"]


def test_preserve_question_about_optional_arguments(monkeypatch):
    tutor = fake_tutor(monkeypatch, "Será sempre obrigatório?\n\nQual seu palpite?", "Parâmetro com valor padrão.")
    answer = tutor.chat(student_id="u", course_id="c", question="Posso omitir um parâmetro com valor padrão?")
    assert answer["guardrails"]["details"]["held_for"] == "perguntas_multiplas"
    assert "duas chamadas" in answer["response"] and answer["response"].count("?")==1

