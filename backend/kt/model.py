from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    logger.warning(
        "PyTorch nao encontrado — DKT indisponivel. "
        "Instale com: pip install torch --index-url https://download.pytorch.org/whl/cpu"
    )

# Hiperparâmetros padrão do DKT (Piech et al., 2015)
HIDDEN_SIZE = 200
NUM_LAYERS = 1

if _TORCH_AVAILABLE:
    class DKTModel(nn.Module):
        """LSTM para Deep Knowledge Tracing (Piech et al., 2015).

        Arquitetura:
        - Entrada: vetor one-hot de tamanho 2*num_skills
          (índice = skill_idx*2 + correto, onde correto ∈ {0,1})
        - LSTM com hidden_size neurônios
        - Camada linear + sigmoid → probabilidade de domínio por habilidade
        """

        def __init__(
            self,
            num_skills: int,
            hidden_size: int = HIDDEN_SIZE,
            num_layers: int = NUM_LAYERS,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.num_skills = num_skills
            self.hidden_size = hidden_size
            self.lstm = nn.LSTM(
                input_size=2 * num_skills,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                # dropout do nn.LSTM so atua entre camadas empilhadas
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.dropout = nn.Dropout(dropout)
            self.output_layer = nn.Linear(hidden_size, num_skills)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (batch, seq_len, 2*num_skills)
            lstm_out, _ = self.lstm(x)
            # lstm_out: (batch, seq_len, hidden_size)
            return torch.sigmoid(self.output_layer(self.dropout(lstm_out)))
            # retorno: (batch, seq_len, num_skills)


class DKTInference:
    """Carrega pesos treinados e expõe predições de domínio por habilidade.

    Se PyTorch não estiver instalado ou os arquivos de pesos/skill_map não
    existirem, `available` será False e o KnowledgeTracker usará a heurística
    de fallback automaticamente.
    """

    def __init__(self, weights_path: Path, skill_map_path: Path) -> None:
        self.available = False
        self._model = None
        self._skill_to_idx: dict[str, int] = {}
        self._idx_to_skill: dict[int, str] = {}

        if not _TORCH_AVAILABLE:
            return

        if not weights_path.exists() or not skill_map_path.exists():
            logger.info(
                "Pesos DKT nao encontrados em '%s' — tracker usara heuristicas.",
                weights_path,
            )
            return

        try:
            skill_map: dict[str, int] = json.loads(
                skill_map_path.read_text(encoding="utf-8")
            )
            self._skill_to_idx = skill_map
            self._idx_to_skill = {v: k for k, v in skill_map.items()}

            num_skills = len(skill_map)
            checkpoint = torch.load(
                weights_path, map_location="cpu", weights_only=True
            )
            hidden_size: int = checkpoint.get("hidden_size", HIDDEN_SIZE)
            num_layers: int = checkpoint.get("num_layers", NUM_LAYERS)

            model = DKTModel(
                num_skills=num_skills, hidden_size=hidden_size, num_layers=num_layers
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            self._model = model
            self.available = True
            logger.info("Modelo DKT carregado: %d habilidades.", num_skills)
        except Exception as exc:
            logger.warning("Falha ao carregar DKT ('%s') — usando heuristicas.", exc)

    def predict(self, interactions: list[tuple[str, bool]]) -> dict[str, float]:
        """Recebe sequência de (skill_id, correto) e retorna domínio por habilidade.

        Retorna dict vazio se o modelo não estiver disponível ou se a sequência
        for vazia, sinalizando ao tracker que deve usar a heurística.
        """
        if not self.available or not interactions or self._model is None:
            return {}

        num_skills = len(self._skill_to_idx)
        input_vectors: list[list[float]] = []

        for skill_id, correct in interactions:
            vec = [0.0] * (2 * num_skills)
            if skill_id in self._skill_to_idx:
                # one-hot: skill_idx*2 + 1 (correto) ou skill_idx*2 + 0 (errado)
                hot_idx = self._skill_to_idx[skill_id] * 2 + (1 if correct else 0)
                vec[hot_idx] = 1.0
            # Se skill desconhecido, mantém vetor zero (sem informação)
            input_vectors.append(vec)

        # (1, seq_len, 2*num_skills) — batch de tamanho 1
        x = torch.tensor([input_vectors], dtype=torch.float32)

        with torch.no_grad():
            output = self._model(x)  # (1, seq_len, num_skills)

        # Estado atual = predição no último passo da sequência
        last_step = output[0, -1, :]  # (num_skills,)
        return {
            self._idx_to_skill[i]: float(last_step[i].item())
            for i in range(num_skills)
        }
