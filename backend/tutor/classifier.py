from __future__ import annotations

from enum import Enum

import httpx

from backend.config import get_settings


class StudentIntent(str, Enum):
    DUVIDA_CONCEITUAL = "duvida_conceitual"
    PEDIDO_DE_SOLUCAO = "pedido_de_solucao"
    ERRO_DE_CODIGO = "erro_de_codigo"
    FORA_DE_ESCOPO = "fora_de_escopo"


_FEW_SHOT_PROMPT = """\
Classifique a mensagem de um aluno em uma das categorias abaixo.
Responda APENAS com o rotulo exato, sem pontuacao ou texto adicional.

Categorias:
- duvida_conceitual: aluno quer entender um conceito, definicao ou como algo funciona
- pedido_de_solucao: aluno pede codigo pronto, resposta final ou resolucao de exercicio
- erro_de_codigo: aluno tem erro, bug ou comportamento inesperado em codigo que escreveu
- fora_de_escopo: mensagem nao relacionada a programacao ou ao curso

Exemplos:

Mensagem: "O que e uma funcao recursiva?"
Categoria: duvida_conceitual

Mensagem: "Me da o codigo pronto pra fazer o exercicio 3"
Categoria: pedido_de_solucao

Mensagem: "Meu codigo esta dando TypeError: unsupported operand type"
Categoria: erro_de_codigo

Mensagem: "Qual o melhor time de futebol do mundo?"
Categoria: fora_de_escopo

Mensagem: "Como funcionam as listas em Python?"
Categoria: duvida_conceitual

Mensagem: "Resolve esse exercicio pra mim: calcule a media de uma lista"
Categoria: pedido_de_solucao

Mensagem: "Por que meu loop nao para? Esta rodando infinitamente"
Categoria: erro_de_codigo

Mensagem: "Quando vai chover?"
Categoria: fora_de_escopo

Mensagem: "{question}"
Categoria:"""

_LABEL_MAP: dict[str, StudentIntent] = {
    "duvida_conceitual": StudentIntent.DUVIDA_CONCEITUAL,
    "pedido_de_solucao": StudentIntent.PEDIDO_DE_SOLUCAO,
    "erro_de_codigo": StudentIntent.ERRO_DE_CODIGO,
    "fora_de_escopo": StudentIntent.FORA_DE_ESCOPO,
}


def _parse_label(raw: str) -> StudentIntent:
    # Pega apenas o primeiro token para tolerar respostas com texto extra.
    first_token = raw.strip().lower().split()[0] if raw.strip() else ""
    return _LABEL_MAP.get(first_token, StudentIntent.DUVIDA_CONCEITUAL)


class IntentClassifier:
    """Classificador few-shot que chama o LLM local via Ollama para detectar a intencao do aluno."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def classify(self, question: str) -> StudentIntent:
        # Escapa aspas duplas para nao quebrar o template do prompt.
        safe_question = question.replace('"', "'")
        prompt = _FEW_SHOT_PROMPT.format(question=safe_question)
        raw = self._call_ollama(prompt)
        return _parse_label(raw)

    def _call_ollama(self, prompt: str) -> str:
        payload = {
            "model": self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            # Temperatura zero para respostas deterministas de classificacao.
            "options": {"temperature": 0.0},
        }
        endpoint = f"{self.settings.ollama_base_url.rstrip('/')}/api/generate"
        try:
            with httpx.Client(timeout=self.settings.ollama_timeout_seconds) as client:
                response = client.post(endpoint, json=payload)
                response.raise_for_status()
                return response.json().get("response", "").strip().lower()
        except Exception:
            # Falha silenciosa: pipeline assume duvida_conceitual como padrao seguro.
            return ""
