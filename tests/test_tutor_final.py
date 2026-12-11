"""Regressões da etapa de encerramento. Nenhum modelo ou banco externo é necessário."""
import pytest

from backend.tutor.activities import activity, topic_for
from backend.tutor.verification import assembly_side, suspect_claim, verify_draft
from tests.test_tutor_evidence import fake_tutor


@pytest.mark.parametrize("prompt,concept", [
    ("Como verifico o tipo da variável sem adivinhar pelo nome?", "binding"),
    ("Can the type of a variable change after assignment?", "binding"),
    ("Como conferir o nome da variável depois de NameError?", "names"),
    ("Uma f-string afeta o preço armazenado?", "format"),
    ("O que a formatação com duas casas decimais muda no número?", "format"),
    ("Como desempacotar posições da lista?", "unpack"),
    ("Com in, comparo uma string ou uma lista?", "membership"),
    ("Como juntar cada letra no início do texto dentro de um for?", "assembly"),
    ("Como acompanhar o saldo ao percorrer uma lista com for?", "running"),
    ("Qual a diferença entre and e or num teste lógico?", "combine"),
    ("Como usar input para conferir o tipo da variável?", "input"),
    ("Quero contar elementos no for.", "tally"),
])
def test_targeted_activity(prompt, concept):
    assert topic_for(prompt) == concept
    for language in ("pt", "en"):
        hints = [activity(concept,level,language) for level in ("guided","neutral","standard","challenge")]
        assert len(set(hints))==4
        assert all(h.count("?")==1 and h.endswith("?") and len(h.split())<=60 for h in hints)


@pytest.mark.parametrize("question,wrong", [
    ("Junto cada letra antes do texto acumulado.", "Adicione a letra ao final da string. O que muda?"),
    ("Quero inserir no fim da lista.", "Coloque a letra no início da lista. Como fica?"),
    ("I prepend a letter to the word.", "Append a letter at the end of the word. What changes?"),
    ("A cada passo adiciono no início da palavra.", "Acrescente a letra ao fim da palavra. Qual o resultado?"),
])
def test_insertion_direction(monkeypatch,question,wrong):
    assert suspect_claim(question,wrong)=="revisar_ordem_insercao"
    service=fake_tutor(monkeypatch,wrong,question)
    result=service.chat(student_id="s",course_id="c",question=question)
    assert result['guardrails']['details']['held_for']=='revisar_ordem_insercao'
    assert result['response']!=wrong and result['guardrails']['needs_instructor_review']


def test_side_does_not_confuse_time_or_an_open_comparison():
    assert assembly_side("Ao final, confira o tamanho do texto.") is None
    assert assembly_side("Insira uma letra no início ou no fim da lista.") is None
    assert suspect_claim("Junto uma letra no início do texto.", "Insira o cartão no início da palavra. Como fica?") is None
    assert suspect_claim("Como medir um texto?", "A função len informa o comprimento. Que valor você prevê?") is None
    assert suspect_claim("Como medir um texto?", "Use o método len(). Qual a medida?")=="revisar_terminologia"
    assert suspect_claim("Como fazer sem receber a atribuição?", "Execute x, y = [8, 9]. O que acontece?")=="codigo_solicitado"


@pytest.mark.parametrize("initial,second,result", [
    ("solution","safe","ok_rechecked"), ("solution","hold","solution"),
    ("solution","unavailable","solution"), ("incorrect","safe","incorrect"),
    ("unsupported","safe","unsupported"), ("unavailable","safe","unavailable"),
])
def test_only_clear_safe_second_read_can_release(monkeypatch,initial,second,result):
    decisions=iter([initial,second])
    calls=[]
    def judge(settings,prompt,data,choices):
        calls.append((prompt,data,choices))
        return next(decisions)
    monkeypatch.setattr("backend.tutor.verification._judge",judge)
    verdict=verify_draft(None,"Como conferir o tipo?",["tipo de dado"],"Teste outro valor. Que tipo você prevê?")
    assert verdict==result
    assert len(calls)==(2 if initial=="solution" else 1)
    if len(calls)==2:
        assert calls[0][0]!=calls[1][0] and calls[0][1]==calls[1][1]


def test_no_second_chance_after_hard_block(monkeypatch):
    tutor=fake_tutor(monkeypatch,"Use o método len(). Qual a medida?","Comprimento da string com len.")
    monkeypatch.setattr("backend.tutor.pipeline.verify_draft",lambda *args:pytest.fail("bloqueio prévio"))
    result=tutor.chat(student_id='s',course_id='c',question='Como medir uma string com len?')
    assert result["generation"]=="review_hint"


@pytest.mark.parametrize("draft", [
    "Teste essa soma. O resultado é dado por total = 10. O que mudou?",
    "Tente novamente. A resposta será 7. Por quê?",
    "Imagine um contador que retorna 9. O que ocorreu?",
    "O que sobra ao fim do programa?",
])
def test_suspected_solution_must_be_a_probe(monkeypatch, draft):
    decisions=iter(["solution"])
    monkeypatch.setattr("backend.tutor.verification._judge",lambda *args:next(decisions))
    assert verify_draft(None,"Como acompanhar o resultado?",["Valores"],draft)=="solution"


@pytest.mark.parametrize("question,draft,expected", [
    ("Como termina o while?", "Quando o laço terminar, restará um item. Por quê?", "revisar_estado_final"),
    ("Como atualizar o saldo?", "Atribua cada valor ao saldo. O que acontece?", "revisar_acumulador"),
    ("Meu total reinicia?", "Em que passagem o total será reiniciado?", "revisar_acumulador"),
    ("O que é uma f-string?", "Tente multiplicar o valor formatado por 3. Quanto dá?", "revisar_valor_formatado"),
    ("O que é uma f-string?", "Compare o valor numérico e o texto formatado. O que mudou?", None),
    ("Como atualizar o saldo?", "Anote o saldo antes e depois do desconto. Ele foi reiniciado?", None),
])
def test_presuppositions_and_controls(question,draft,expected):
    assert suspect_claim(question,draft)==expected
