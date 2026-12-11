"""Predição de primeiro envio. O DKT não é uma medida de domínio para credenciais."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import math
from pathlib import Path
import unicodedata

from backend.kt.model import DKTInference

logger = logging.getLogger(__name__)
MODULES = ("introducao", "sequencial", "condicionais", "encadeadas", "while",
           "vetores_strings", "for", "matrizes")
LABELS = ("Introduction", "Variables and expressions", "Conditionals",
          "Chained conditionals", "While loops", "Lists and strings", "For loops", "Matrices")
# Somente correspondências inequívocas. "loops", "python-basico", funções e POO são ambíguos ou externos.
ALIASES = {
    "primeiros_passos": "introducao", "variaveis": "sequencial",
    "operadores": "sequencial", "estrutura_sequencial": "sequencial",
    "if": "condicionais", "if_else": "condicionais", "elif": "encadeadas",
    "if_elif": "encadeadas", "condicionais_encadeadas": "encadeadas",
    "repeticao_por_condicao": "while", "listas": "vetores_strings",
    "strings": "vetores_strings", "vetores": "vetores_strings",
    "repeticao_por_contagem": "for", "matriz": "matrizes",
}
# Assinaturas do congelamento do CodeBench 1.81. Nunca misturar variantes ou sementes.
WEIGHTS = {
    42: "bbac95deef13be904bfc3ebefb2d9976a58b1023516ddb68295a61d313b9ef6c",
    43: "930c207f5fffce5682d3ea0ee5defff50c342709bb0c87768c7f1a353630dedc",
    44: "56a2a901d7b4d68370e9c4f4aa276870b2090acf011263396cff698b85cb6e4d",
}


def module_for(skill: str | None) -> str | None:
    normalized = unicodedata.normalize("NFKD", (skill or "").strip().casefold())
    key = "".join(c for c in normalized if not unicodedata.combining(c))
    key = "_".join(key.replace("-", " ").split()).removeprefix("python_")
    return key if key in MODULES else ALIASES.get(key)


class CodeBenchEnsemble:
    """A mesma média aritmética sem calibração do teste temporal."""
    def __init__(self, directory: Path, loader=DKTInference):
        self.available = False
        self.members = []
        try:
            mapping = directory / "mapa.json"
            if json.loads(mapping.read_text(encoding="utf8")) != dict(zip(MODULES, range(8))):
                raise ValueError("Mapa incompatível")
            for seed, expected in WEIGHTS.items():
                p = directory / f"dkt_{seed}.pt"
                if sha256(p.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Peso divergente para a semente {seed}")
                net = loader(weights_path=p, skill_map_path=mapping)
                if not net.available:
                    raise ValueError(f"Rede {seed} indisponível")
                self.members.append(net)
            self.available = True
        except (OSError, ValueError) as exc:
            self.members.clear()
            logger.warning("CodeBench indisponível. Orientação neutra. %s", exc)

    def predict(self, history: list[tuple[str, bool]]) -> dict[str, float]:
        if not self.available or not history or any(k not in MODULES for k, _ in history):
            return {}
        try:
            values = [model.predict(history) for model in self.members]
            if len(values) != 3 or any(set(v) != set(MODULES) for v in values):
                return {}
            if any(not (math.isfinite(p) and 0 <= p <= 1) for v in values for p in v.values()):
                return {}
            return {k: sum(v[k] for v in values) / 3 for k in MODULES}
        except (RuntimeError, ValueError, TypeError, KeyError):
            logger.exception("Falha de inferência. Orientação neutra.")
            return {}


@dataclass(frozen=True)
class Guidance:
    module: str | None
    reason: str
    level: str = "neutral"
    probability: float | None = None


def guidance(model, history: list[tuple[str, bool]], skill: str | None, enabled=True) -> Guidance:
    module = module_for(skill)
    if not enabled:
        return Guidance(module, "disabled")
    if module is None:
        return Guidance(None, "unmapped")
    if module == "matrizes":
        return Guidance(module, "no_temporal_evidence")
    if history and history[-1][0] != module:
        return Guidance(module, "module_change")
    if sum(k == module for k, _ in history) < 2:
        return Guidance(module, "insufficient_history")
    p = model.predict(history).get(module)
    if p is None:
        return Guidance(module, "unavailable")
    # Limites operacionais de apoio, sem interpretação como níveis de domínio.
    level = "guided" if p < 0.4 else "challenge" if p >= 0.7 else "standard"
    return Guidance(module, "codebench_dkt", level, p)

