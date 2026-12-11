"""Contraprovas e regressões com verificador permissivo. Não precisam de Ollama."""
from types import SimpleNamespace

import pytest

from backend.kt.codebench import Guidance
from backend.tutor.activities import activity, topic_for
from backend.tutor.verification import suspect_claim
from tests.test_tutor_evidence import fake_tutor


@pytest.mark.parametrize("question,draft,document,reason", [
    ("Fiz saldo += 2 e depois saldo *= 5. Como rastrear?", "Calcule o resultado da segunda operação e então adicione as duas unidades. Quanto deu?", "saldo += 2 e saldo *= 5", "revisar_ordem_atualizacoes"),
    ("Como contar em 'Banana' com count?", "O método contará apenas uma ocorrência. Quer testar?", "count conta ocorrências", "revisar_contagem"),
    ("Como iniciar o acumulador de um produto?", "Se todos os fatores forem negativos, o produto será negativo. Por quê?", "Produto de fatores", "revisar_sinal_produto"),
    ("Como iniciar o acumulador de um produto?", "Inicialize o acumulador com 1. Por quê?", "Produto de fatores", "revelar_inicio_produto"),
    ("Como escolher o início de um produto?", "Use produto=1. Por quê?", "Produto e início", "revelar_inicio_produto"),
    ("Em try, quando finally roda?", "Só depois do retorno. Certo?", "Retorno de uma função", "retrieval_baixa_confianca"),
    ("Como usar o while?", "Qual teste? Qual resultado?", "Teste do while", "perguntas_multiplas"),
    ("Como usar o while?", "Qual teste? Aqui vai o resultado.", "Teste do while", "resposta_apos_pergunta"),
])
def test_unreliable_drafts_are_held(monkeypatch, question, draft, document, reason):
    service = fake_tutor(monkeypatch, draft, document)
    queue = []
    result = service.chat(student_id="synthetic", question=question, course_id="c",
                          db=SimpleNamespace(add=queue.append, commit=lambda: None))
    assert [v.response for v in queue] == [draft]
    assert result["response"] != draft and result["response"].count("?") == 1
    assert result["guardrails"]["details"]["held_for"] == reason
    if reason == "retrieval_baixa_confianca":
        assert "não encontrei" in result["response"].lower()
    else:
        assert result["guardrails"]["details"]["strategy_retained"]


@pytest.mark.parametrize("language", ["pt","en"])
@pytest.mark.parametrize("question", [
    "Como usar count?", "Como escolher o início do produto de uma lista?",
    "Como seguir saldo += 3 e saldo *= 2?", "O que é um NameError?",
    "Como fazer uma atribuição simultânea?", "Qual o teste do while?",
    "Como percorrer a lista com for?", "Como usar not?", "Como testar se for maior?",
    "Como concatenar uma string?", "Como resolver uma divisão?", "Como conferir o tipo?",
])
def test_review_activities_keep_four_levels(question, language):
    topic = topic_for(question)
    hints = [activity(topic, level, language) for level in ("neutral", "guided", "standard", "challenge")]
    assert len(set(hints)) == 4
    assert all(h.endswith("?") and h.count("?")==1 and len(h.split()) < 70 for h in hints)
    if "se for maior" in question:
        assert topic == "comparison"


def test_low_fidelity_alone_requires_review(monkeypatch):
    service = fake_tutor(monkeypatch, "Essa informação é inventada. E agora?", "Condição do while")
    service._safe_embed_fn = lambda: lambda texts: [[1, 0], [0, 1]]
    service.tracker = SimpleNamespace(hint=lambda **kw: Guidance("while", "test", "guided"))
    result = service.chat(student_id="s", question="Como testar o while?", course_id="c",
                          db=SimpleNamespace(add=lambda v: None, commit=lambda: None))
    assert result["guardrails"]["details"]["held_for"] == "fidelidade_baixa"
    assert result["guidance"]["level"] == "guided"
    assert "inventada" not in result["response"] and "2" in result["response"]


def test_prediction_and_literal_question_mark_are_allowed(monkeypatch):
    question = "Como usar count em um texto?"
    draft = "Considere o texto 'Oi?'. Que caractere você procuraria com count?"
    service = fake_tutor(monkeypatch, draft, "Método count em texto")
    assert service.chat(student_id="s", question=question, course_id="c")["response"] == draft
    assert suspect_claim("Como calcular o produto?", "Compare um e dois fatores negativos. Como o sinal muda?") is None
    assert suspect_claim("Faço x += 1 e x *= 2.", "Some e depois dobre. Que valor entra na segunda operação?") is None
    assert suspect_claim("Produto de uma lista", "Comece com um fator. Qual valor manteria esse fator?") is None


@pytest.mark.parametrize("question,draft,reason", [
    ("Como examinar uma string?", "Use a função `in`. O que ela indica?", "revisar_terminologia"),
    ("Como descobrir o tipo?", "Observe o operador isinstance(). O que mudou?", "revisar_terminologia"),
    ("Como converter com int?", "O int sempre arredonda para baixo. Por quê?", "revisar_conversao"),
    ("Como prever o total?", "O cálculo resulta em 48. Que conclusão você tira?", "resultado_explicito"),
    ("Como testar sem receber a chamada?", "Tente `print('A', end='')`. O que mudou?", "codigo_solicitado"),
    ("Como entender o while?", "O while continua uma vez mais quando a condição fica falsa. Por quê?", "revisar_teste_while"),
    ("Como entender o while?", "O que é testado?\n\n`while pronto:`", "resposta_apos_pergunta"),
    ("Como entender o while?", "O que é testado? 'Aqui está a resposta.'", "resposta_apos_pergunta"),
])
def test_technical_and_disclosure_regressions(monkeypatch, question, draft, reason):
    tutor = fake_tutor(monkeypatch, draft, question)
    result = tutor.chat(student_id="s", question=question, course_id="python")
    assert result["guardrails"]["details"]["held_for"] == reason
    assert result["response"] != draft


@pytest.mark.parametrize("question,topic", [
    ("Como seguir um marcador de parada no while?", "sentinel"),
    ("Como testar duas condições com and no while?", "conditions"),
    ("Como contar elementos maiores que 3 com for?", "tally"),
    ("Como obter o menor item com um for?", "extreme"),
    ("O que muda com end no print?", "print"),
    ("Como usar replace em uma string?", "replace"),
    ("O que é uma fatia de string?", "slice"),
    ("Como calcular uma potência?", "power"),
    ("Como interpretar bool de uma string?", "truth"),
    ("Onde usar != com dois valores booleanos?", "equality"),
    ("Como converter float para int?", "convert"),
])
def test_specific_operations_take_precedence_over_broad_topics(question, topic):
    assert topic_for(question)==topic
    for lang in ("pt","en"):
        hints = [activity(topic, level, lang) for level in ("neutral", "guided", "standard", "challenge")]
        assert len(set(hints))==4 and all(h.count("?")==1 and h.endswith("?") for h in hints)
