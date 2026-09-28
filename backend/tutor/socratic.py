from __future__ import annotations

from backend.tutor.classifier import StudentIntent
from backend.tutor.rag import RetrievalResult


_BASE_INSTRUCTIONS = (
    "Voce eh um tutor socratico de programacao para estudantes iniciantes e intermediarios.\n"
    "Responda em portugues brasileiro com clareza e em tom pedagogico.\n"
    "Nao forneca a solucao completa do exercicio.\n"
    "Use apenas informacoes coerentes com os trechos recuperados, se houver.\n"
)

_INTENT_GUIDANCE: dict[StudentIntent, str] = {
    StudentIntent.DUVIDA_CONCEITUAL: (
        "O aluno quer entender um conceito. "
        "Explique de forma gradual, use analogias simples e termine com uma pergunta "
        "que verifique a compreensao."
    ),
    StudentIntent.PEDIDO_DE_SOLUCAO: (
        "O aluno esta pedindo a solucao direta. "
        "Nao entregue a resposta final. "
        "Reconheca a dificuldade, divida o problema em partes menores e pergunte "
        "qual passo o aluno ja conseguiu resolver."
    ),
    StudentIntent.ERRO_DE_CODIGO: (
        "O aluno tem um erro ou comportamento inesperado no codigo. "
        "Ajude-o a diagnosticar a causa: pergunte o que o codigo deveria fazer, "
        "o que ele faz de fato e qual mensagem de erro apareceu. "
        "Sugira estrategias de depuracao como print de variaveis e leitura da traceback."
    ),
    StudentIntent.FORA_DE_ESCOPO: (
        "A mensagem nao esta relacionada ao conteudo do curso. "
        "Responda de forma breve e educada que so pode ajudar com topicos de programacao "
        "do curso e convide o aluno a fazer uma pergunta sobre o conteudo."
    ),
}


def build_prompt(
    *,
    student_id: str,
    course_id: str,
    question: str,
    context_items: list[RetrievalResult],
    intent: StudentIntent,
    mastery: float | None = None,
) -> str:
    """Constroi o prompt socratico adaptado a intencao detectada e ao contexto RAG."""
    context_blocks: list[str] = []
    for index, item in enumerate(context_items, start=1):
        context_blocks.append(
            f"[Trecho {index}]\n"
            f"Fonte: {item.metadata.get('source', 'desconhecida')}\n"
            f"Titulo: {item.metadata.get('title', 'sem_titulo')}\n"
            f"Conteudo: {item.document}"
        )
    context_text = "\n\n".join(context_blocks) if context_blocks else "Sem contexto recuperado."

    intent_guidance = _INTENT_GUIDANCE[intent]

    # Nota de maestria: orienta o LLM a calibrar a profundidade da explicação
    if mastery is None:
        mastery_note = ""
    elif mastery < 0.4:
        mastery_note = (
            f"\nNivel de dominio estimado do aluno nessa habilidade: {mastery:.0%} "
            "(iniciante) — use exemplos simples e muita scaffolding.\n"
        )
    elif mastery < 0.7:
        mastery_note = (
            f"\nNivel de dominio estimado do aluno nessa habilidade: {mastery:.0%} "
            "(intermediario) — pode assumir familiaridade basica com o conceito.\n"
        )
    else:
        mastery_note = (
            f"\nNivel de dominio estimado do aluno nessa habilidade: {mastery:.0%} "
            "(avancado) — pode usar terminologia tecnica e aprofundar o raciocinio.\n"
        )

    return (
        f"{_BASE_INSTRUCTIONS}{mastery_note}"
        f"Intencao detectada: {intent.value}\n"
        f"Orientacao pedagogica: {intent_guidance}\n\n"
        f"Aluno: {student_id}\n"
        f"Curso: {course_id}\n"
        f"Pergunta: {question}\n\n"
        "Contexto recuperado (RAG):\n"
        f"{context_text}\n\n"
        "Gere uma resposta didatica em ate 3 paragrafos e termine com uma pergunta "
        "que estimule o raciocinio do aluno."
    )
