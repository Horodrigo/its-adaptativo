"""Reordenação de candidatos vetoriais e cobertura lexical do assunto."""
from __future__ import annotations

from collections import Counter
import math
import re
import unicodedata

# Mantém palavras curtas de Python (if, or, in, ...) e identificadores com sublinhado.
_TOKEN = re.compile(r"[a-z_]\w*|(?:\*\*|//|[+*/%\-])=|//|==|!=|>=|<=|%", re.ASCII)
_IGNORE = set("""
a ao aos as com como da das de do dos e em entre essa esse esta este eu isso meu minha
na nas nao no nos o os ou para pela pelo por porque posso preciso qual quais quando que
se sem ser sobre um uma uns umas usar uso usa voce python codigo exemplo quero saber
me ajude ajuda fazer faz faco ocorre funciona consigo gostaria entender
a an are be by can do does how i is it my of on please should the this to use
using what when where why will with without would you code example
""".split())
_ALIASES = {
    "strings": "string", "lists": "lista", "list": "lista", "indices": "indice",
    "indexes": "indice", "index": "indice", "indexacao": "indice", "indexing": "indice",
    "character": "caractere", "characters": "caractere", "caracteres": "caractere",
    "function": "funcao", "functions": "funcao", "funcoes": "funcao", "argument": "argumento",
    "parameter": "parametro", "parameters": "parametro", "arguments": "argumento",
    "default": "padrao", "scope": "escopo", "variable": "variavel", "variaveis": "variavel",
    "division": "divisao", "remainder": "resto", "boolean": "booleano",
    "loop": "laco", "loops": "laco", "condicoes": "condicao", "condition": "condicao",
    "sum": "soma", "somar": "soma", "summing": "soma", "iterate": "iterar",
    "iteration": "iteracao", "iteracoes": "iteracao", "element": "elemento",
    "matrizes": "matriz", "matrix": "matriz", "matrices": "matriz",
    "transpose": "transposicao", "transpor": "transposicao", "recursion": "recursao",
    "decorator": "decorador", "polymorphism": "polimorfismo", "encapsulation": "encapsulamento",
    "inheritance": "heranca", "class": "classe", "classes": "classe", "object": "objeto",
    "method": "metodo", "tree": "arvore", "binary": "binaria", "search": "busca",
    "left": "esquerda", "right": "direita", "first": "primeiro", "last": "ultimo",
    "nameerror": "variavel", "identificadores": "identificador",
    "identifiers": "identificador", "identifier": "identificador",
    "product": "produto", "accumulator": "acumulador", "multiply": "multiplicar",
    "counting": "contagem", "occurrences": "ocorrencia", "ocorrencias": "ocorrencia",
    "maiusculas": "maiuscula", "minusculas": "minuscula",
}
# Uma menção genérica a Python não sustenta uma explicação de uma construção específica.
_ANCHORS = set("""
elif while __init__ super input lambda yield async await nonlocal zip enumerate
finally except try open count
matriz transposicao recursao decorador heranca polimorfismo encapsulamento
""".split())


def terms(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode()
    tokens = []
    for word in _TOKEN.findall(plain):
        if word in _IGNORE or len(word) == 1 and word != "%":
            continue
        if word in _ALIASES:
            word = _ALIASES[word]
        elif len(word) > 4 and word.endswith(("as", "os")):
            word = word[:-1]
        tokens.append(word)
    return tokens


def coverage_gaps(query: str, documents: list[str]) -> list[str]:
    """Termos essenciais ausentes, mesmo quando a distância vetorial é pequena."""
    asked = set(terms(query))
    found = set(terms(" ".join(documents)))
    missing = (asked & _ANCHORS) - found
    if asked and not asked & found:
        missing.add("sem_termos_comuns")
    return sorted(missing)


def rerank(query: str, candidates: list):
    """Combina cosseno e BM25 no mesmo conjunto, sem alterar a distância original."""
    wanted = set(terms(query))
    if not candidates or not wanted:
        return candidates
    counts = [Counter(terms(item.document)) for item in candidates]
    df = Counter(t for count in counts for t in wanted.intersection(count))
    if not df:
        return candidates
    n = len(counts)
    # Uma construção explícita é mais informativa que nomes e palavras da narrativa.
    important = _ANCHORS | {"for", "range", "and", "or", "not", "len", "indice",
                            "variavel", "print", "float", "int", "str"}
    weights = {t: math.log1p((n - f + 0.5) / (f + 0.5)) *
               (3 if t in important or t.endswith("=") else 1) for t, f in sorted(df.items())}
    mean_length = max(1.0, sum(c.total() for c in counts) / n)
    scores = []
    for item, count in zip(candidates, counts):
        norm = 1.2 * (0.25 + 0.75 * count.total() / mean_length)
        bm25 = sum(w * 2.2 * count[t] / (count[t] + norm) for t, w in weights.items())
        scores.append(bm25)
    peak = max(scores)
    def score(i):
        item = candidates[i]
        return (item.distance - 0.35 * scores[i] / peak, item.distance,
                item.metadata.get("source", ""), item.metadata.get("chunk_index", -1))
    return [candidates[i] for i in sorted(range(n), key=score)]

