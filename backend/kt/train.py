"""Script de treino do Deep Knowledge Tracing (DKT).

Uso:
    python -m backend.kt.train --csv data/skill_builder_data_corrected.csv

Dataset necessário: ASSISTments 2009–2010 Skill Builder
  Download: https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data
  Arquivo:  skill_builder_data_corrected.csv

Saídas geradas em data/:
    dkt_weights.pt       — checkpoint do modelo (state_dict + metadados)
    dkt_skill_map.json   — mapeamento skill_name → índice inteiro
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    logger.error(
        "PyTorch nao encontrado. "
        "Instale com: pip install torch --index-url https://download.pytorch.org/whl/cpu"
    )
    sys.exit(1)

try:
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    logger.warning(
        "scikit-learn nao encontrado — apenas a BCE (val_loss) sera reportada. "
        "Instale com: pip install scikit-learn"
    )

# Caminho raiz do projeto (dois níveis acima deste arquivo)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_DIR = _PROJECT_ROOT / "data"

# ---------------------------------------------------------------------------
# Hiperparâmetros (defaults; ajustáveis via CLI)
# ---------------------------------------------------------------------------
HIDDEN_SIZE = 200
NUM_LAYERS = 1
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 1e-3
DROPOUT = 0.5          # alinhado a Yeung & Yeung (2018) para ASSISTments 2009
WEIGHT_DECAY = 1e-5
PATIENCE = 20          # early stopping: épocas sem melhora antes de parar
GRAD_CLIP_NORM = 1.0  # norma máxima do gradiente (clipping)
SEED = 42
# Regularizadores DKT+ — 0.0 desativa (valores de Yeung & Yeung 2018, grid ótimo p/ ASSIST2009)
LAMBDA_R = 0.10        # reconstrução: consistência com a interação atual
LAMBDA_W1 = 0.003      # waviness L1: suaviza oscilações entre passos
LAMBDA_W2 = 3.0        # waviness L2
MAX_SEQ_LEN = 200   # Trunca sequências longas
MIN_SEQ_LEN = 2     # Descarta alunos com menos de 2 interações


# ---------------------------------------------------------------------------
# Dataset vetorizado
# ---------------------------------------------------------------------------

class DKTDataset(Dataset):
    """Sequências por aluno convertidas para tensores prontos para collate.

    Cada item retorna:
    - x         : (T, 2*num_skills)  float32 — one-hot da interação t
    - next_skill: (T,)               int64   — índice da habilidade em t+1
    - next_corr : (T,)               float32 — acerto em t+1
    - mask      : (T,)               bool    — True para t em [0, T-2]
    """

    def __init__(
        self,
        sequences: list[list[tuple[int, int]]],
        num_skills: int,
        max_len: int = MAX_SEQ_LEN,
    ) -> None:
        self.sequences = sequences
        self.num_skills = num_skills
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx][: self.max_len]
        T = len(seq)
        ns = self.num_skills

        skills  = torch.tensor([s for s, _ in seq], dtype=torch.long)
        corrects = torch.tensor([c for _, c in seq], dtype=torch.float32)

        # one-hot: índice = skill*2 + correct
        hot_idx = skills * 2 + corrects.long()
        x = torch.zeros(T, 2 * ns)
        x.scatter_(1, hot_idx.unsqueeze(1), 1.0)

        # Alvos: habilidade e acerto do passo seguinte
        next_skill = torch.cat([skills[1:],  torch.zeros(1, dtype=torch.long)])
        next_corr  = torch.cat([corrects[1:], torch.zeros(1)])
        mask = torch.zeros(T, dtype=torch.bool)
        if T > 1:
            mask[: T - 1] = True

        return x, next_skill, next_corr, mask


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Padeia as sequências do batch para o mesmo comprimento."""
    xs, next_skills, next_corrs, masks = zip(*batch)
    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    max_t = int(lengths.max().item())
    B = len(xs)
    ns2 = xs[0].shape[1]

    x_pad         = torch.zeros(B, max_t, ns2)
    next_skill_pad = torch.zeros(B, max_t, dtype=torch.long)
    next_corr_pad  = torch.zeros(B, max_t)
    mask_pad       = torch.zeros(B, max_t, dtype=torch.bool)

    for i, (x, ns, nc, m) in enumerate(zip(xs, next_skills, next_corrs, masks)):
        t = x.shape[0]
        x_pad[i, :t]          = x
        next_skill_pad[i, :t] = ns
        next_corr_pad[i, :t]  = nc
        mask_pad[i, :t]       = m

    return x_pad, next_skill_pad, next_corr_pad, mask_pad, lengths


# ---------------------------------------------------------------------------
# Loss vetorizada
# ---------------------------------------------------------------------------

def dkt_loss_vectorized(
    output: torch.Tensor,           # (B, T, num_skills)
    next_skill: torch.Tensor,       # (B, T) int64
    next_corr: torch.Tensor,        # (B, T) float32
    mask: torch.Tensor,             # (B, T) bool
) -> torch.Tensor:
    """BCELoss vetorizada: gather da habilidade-alvo e aplica máscara."""
    # Extrai a probabilidade predita para a habilidade do próximo passo
    # output: (B,T,K) → gather ao longo de K → (B,T,1) → squeeze → (B,T)
    pred = output.gather(2, next_skill.unsqueeze(2)).squeeze(2)  # (B, T)
    pred_masked   = pred[mask]
    target_masked = next_corr[mask]
    if pred_masked.numel() == 0:
        return torch.tensor(0.0, device=output.device, requires_grad=True)
    return nn.functional.binary_cross_entropy(pred_masked, target_masked)


def dkt_plus_regularizers(
    output: torch.Tensor,           # (B, T, num_skills)
    cur_skill: torch.Tensor,        # (B, T) int64 — habilidade da interação atual
    cur_corr: torch.Tensor,         # (B, T) float32 — acerto da interação atual
    mask: torch.Tensor,             # (B, T) bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Termos de regularização do DKT+.

    Retorna (r, w1, w2):
    - r : BCE de reconstrução — a predição no passo t deve ser consistente
          com a interação observada no próprio passo t;
    - w1: waviness L1 — média da variação absoluta da predição entre passos;
    - w2: waviness L2 — média da variação quadrática entre passos.
    """
    zero = torch.tensor(0.0, device=output.device)

    pred_cur = output.gather(2, cur_skill.unsqueeze(2)).squeeze(2)  # (B, T)
    if mask.any():
        r = nn.functional.binary_cross_entropy(pred_cur[mask], cur_corr[mask])
    else:
        r = zero

    if output.shape[1] > 1:
        diff = output[:, 1:, :] - output[:, :-1, :]   # (B, T-1, K)
        trans_mask = mask[:, 1:]                      # transições válidas
        if trans_mask.any():
            diff_valid = diff[trans_mask]             # (N, K)
            w1 = diff_valid.abs().mean()
            w2 = diff_valid.pow(2).mean()
        else:
            w1, w2 = zero, zero
    else:
        w1, w2 = zero, zero

    return r, w1, w2


# ---------------------------------------------------------------------------
# Metricas de avaliacao (AUC, Accuracy, Precision, Recall)
# ---------------------------------------------------------------------------

def evaluate_metrics(
    model: "nn.Module",
    dataloader: "DataLoader",
    device: "torch.device",
) -> dict[str, float]:
    """Avalia o modelo no dataloader e retorna BCE, AUC, Accuracy, Precision e Recall.

    As metricas de classificacao usam limiar 0,5 sobre a probabilidade prevista
    para a habilidade do proximo passo, considerando apenas posicoes validas (mask).
    """
    model.eval()
    all_probs: list[float] = []
    all_targets: list[float] = []
    bce_sum = 0.0
    legacy_bce_sum = 0.0
    n_predictions = 0
    n_batches = 0

    with torch.no_grad():
        for x, next_skill, next_corr, mask, _ in dataloader:
            x          = x.to(device)
            next_skill = next_skill.to(device)
            next_corr  = next_corr.to(device)
            mask       = mask.to(device)

            output = model(x)                                            # (B,T,K)
            batch_bce = dkt_loss_vectorized(output, next_skill, next_corr, mask).item()
            valid_count = int(mask.sum().item())
            bce_sum += batch_bce * valid_count
            legacy_bce_sum += batch_bce
            n_predictions += valid_count
            n_batches += 1

            pred = output.gather(2, next_skill.unsqueeze(2)).squeeze(2)  # (B,T)
            all_probs.extend(pred[mask].cpu().tolist())
            all_targets.extend(next_corr[mask].cpu().tolist())

    metrics: dict[str, float] = {
        "bce": bce_sum / max(n_predictions, 1),
        "bce_batch_mean_legacy": legacy_bce_sum / max(n_batches, 1),
        "n_predictions": n_predictions,
    }

    if _SKLEARN_AVAILABLE and all_targets:
        y_true = [int(t) for t in all_targets]
        y_prob = all_probs
        y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
        # AUC exige ambas as classes presentes
        if len(set(y_true)) > 1:
            metrics["auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["accuracy"]  = float(accuracy_score(y_true, y_pred))
        metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics["recall"]    = float(recall_score(y_true, y_pred, zero_division=0))

    return metrics


# ---------------------------------------------------------------------------
# Pré-processamento do CSV
# ---------------------------------------------------------------------------

def load_assistments(csv_path: Path) -> tuple[list[list[tuple[int, int]]], dict[str, int]]:
    """Lê o CSV do ASSISTments e retorna sequências por aluno + skill_map."""
    import csv

    required_cols = {"user_id", "skill_name", "correct", "order_id"}
    sequences_raw: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    skill_set: set[str] = set()

    logger.info("Lendo CSV: %s", csv_path)
    with csv_path.open(encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV vazio ou sem cabeçalho.")
        cols = {c.strip().lower() for c in reader.fieldnames}
        missing = required_cols - cols
        if missing:
            raise ValueError(f"Colunas ausentes no CSV: {missing}")

        for row in reader:
            user_id = row["user_id"].strip()
            skill_name = row["skill_name"].strip()
            correct_raw = row["correct"].strip()
            order_raw = row["order_id"].strip()

            if not skill_name or skill_name.lower() in {"", "nan", "none"}:
                continue
            try:
                correct = int(float(correct_raw))
                order = int(float(order_raw))
            except ValueError:
                continue
            if correct not in (0, 1):
                continue

            skill_set.add(skill_name)
            sequences_raw[user_id].append((order, skill_name, correct))

    if not skill_set:
        raise ValueError("Nenhuma habilidade valida encontrada no CSV.")

    skill_map: dict[str, int] = {
        skill: idx for idx, skill in enumerate(sorted(skill_set))
    }

    sequences: list[list[tuple[int, int]]] = []
    for user_id, events in sequences_raw.items():
        events.sort(key=lambda e: e[0])
        seq = [(skill_map[skill], correct) for _, skill, correct in events]
        if len(seq) >= MIN_SEQ_LEN:
            sequences.append(seq)

    logger.info(
        "Dataset: %d alunos, %d habilidades, min_seq=%d",
        len(sequences),
        len(skill_map),
        MIN_SEQ_LEN,
    )
    return sequences, skill_map


# ---------------------------------------------------------------------------
# Modelo (importado do mesmo pacote)
# ---------------------------------------------------------------------------

from backend.kt.model import DKTModel  # noqa: E402


# ---------------------------------------------------------------------------
# Treino
# ---------------------------------------------------------------------------

def train(
    csv_path: Path,
    output_dir: Path,
    *,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    hidden_size: int = HIDDEN_SIZE,
    num_layers: int = NUM_LAYERS,
    dropout: float = DROPOUT,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    lambda_r: float = LAMBDA_R,
    lambda_w1: float = LAMBDA_W1,
    lambda_w2: float = LAMBDA_W2,
    seed: int = SEED,
    select_metric: str = "auc",
    grad_clip_norm: float = GRAD_CLIP_NORM,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "dkt_weights.pt"
    skill_map_path = output_dir / "dkt_skill_map.json"

    sequences, skill_map = load_assistments(csv_path)
    num_skills = len(skill_map)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Dispositivo: %s", device)
    logger.info(
        "Hiperparâmetros: hidden=%d layers=%d dropout=%.2f wd=%.0e lr=%.0e "
        "patience=%d lambda_r=%.3f lambda_w1=%.3f lambda_w2=%.3f select=%s",
        hidden_size, num_layers, dropout, weight_decay, lr,
        patience, lambda_r, lambda_w1, lambda_w2, select_metric,
    )

    torch.manual_seed(seed)
    model = DKTModel(
        num_skills=num_skills,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(patience // 3, 2)
    )

    # Shuffle com semente fixa antes do split: evita viés de ordenação do CSV
    import random

    rng = random.Random(seed)
    rng.shuffle(sequences)
    split = int(len(sequences) * 0.8)
    train_seqs = sequences[:split]
    val_seqs   = sequences[split:]
    logger.info("Treino: %d | Validação: %d sequências", len(train_seqs), len(val_seqs))

    train_ds = DKTDataset(train_seqs, num_skills)
    val_ds   = DKTDataset(val_seqs,   num_skills)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    if select_metric == "auc" and not _SKLEARN_AVAILABLE:
        logger.warning("scikit-learn indisponível — seleção de checkpoint usará BCE.")
        select_metric = "bce"

    best_score = float("-inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        # --- Treino ---
        model.train()
        train_loss = 0.0
        for x, next_skill, next_corr, mask, _ in train_dl:
            x          = x.to(device)
            next_skill = next_skill.to(device)
            next_corr  = next_corr.to(device)
            mask       = mask.to(device)

            optimizer.zero_grad()
            output = model(x)                                              # (B,T,K)
            loss   = dkt_loss_vectorized(output, next_skill, next_corr, mask)

            if lambda_r > 0 or lambda_w1 > 0 or lambda_w2 > 0:
                # Interação atual recuperada do one-hot (índice = skill*2 + correto)
                hot_idx   = x.argmax(dim=2)
                cur_skill = hot_idx // 2
                cur_corr  = (hot_idx % 2).float()
                r, w1, w2 = dkt_plus_regularizers(output, cur_skill, cur_corr, mask)
                loss = loss + lambda_r * r + lambda_w1 * w1 + lambda_w2 * w2

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_dl)

        # --- Validação ---
        val_metrics = evaluate_metrics(model, val_dl, device)
        val_loss = val_metrics["bce"]
        scheduler.step(val_loss)

        pct = epoch * 100 // epochs
        logger.info(
            "Epoch %2d/%d (%3d%%) — train_loss=%.4f val_loss=%.4f "
            "AUC=%.4f Acc=%.4f Prec=%.4f Rec=%.4f lr=%.1e",
            epoch, epochs, pct, train_loss, val_loss,
            val_metrics.get("auc", float("nan")),
            val_metrics.get("accuracy", float("nan")),
            val_metrics.get("precision", float("nan")),
            val_metrics.get("recall", float("nan")),
            optimizer.param_groups[0]["lr"],
        )

        # Score de seleção: AUC (maior melhor) ou -BCE (maior melhor)
        if select_metric == "auc":
            score = val_metrics.get("auc", float("-inf"))
        else:
            score = -val_loss

        if score > best_score:
            best_score = score
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_skills": num_skills,
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
                    "dropout": dropout,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "metrics": val_metrics,
                    "select_metric": select_metric,
                },
                weights_path,
            )
            logger.info(
                "  -> Checkpoint salvo (%s=%.4f)",
                select_metric,
                score if select_metric == "auc" else val_loss,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.info(
                    "Early stopping na época %d (%d épocas sem melhora de %s).",
                    epoch, patience, select_metric,
                )
                break

    skill_map_path.write_text(json.dumps(skill_map, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Treino concluído. Artefatos em: %s", output_dir)
    logger.info("  Pesos:     %s", weights_path)
    logger.info("  Skill map: %s", skill_map_path)


# ---------------------------------------------------------------------------
# Avaliação isolada de um checkpoint existente
# ---------------------------------------------------------------------------

def evaluate_only(
    csv_path: Path, weights_path: Path, seed: int = SEED,
    report_path: Path | None = None,
) -> dict:
    """Carrega o checkpoint salvo e reporta as métricas no conjunto de validação.

    Reconstrói o mesmo particionamento determinístico (shuffle com semente +
    80/20) usado no treino, permitindo computar AUC, Accuracy, Precision e
    Recall do melhor checkpoint sem necessidade de retreinar.
    """
    if not weights_path.exists():
        logger.error("Checkpoint não encontrado: %s", weights_path)
        sys.exit(1)

    sequences, skill_map = load_assistments(csv_path)
    num_skills = len(skill_map)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    hidden_size = checkpoint.get("hidden_size", HIDDEN_SIZE)
    num_layers = checkpoint.get("num_layers", NUM_LAYERS)

    model = DKTModel(
        num_skills=num_skills, hidden_size=hidden_size, num_layers=num_layers,
        dropout=checkpoint.get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    import random

    rng = random.Random(seed)
    rng.shuffle(sequences)
    split = int(len(sequences) * 0.8)
    val_seqs = sequences[split:]
    val_ds = DKTDataset(val_seqs, num_skills)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    metrics = evaluate_metrics(model, val_dl, device)
    logger.info("Avaliação do checkpoint (época %s):", checkpoint.get("epoch", "?"))
    logger.info("  BCE (val_loss) = %.4f", metrics.get("bce", float("nan")))
    logger.info("  AUC            = %.4f", metrics.get("auc", float("nan")))
    logger.info("  Accuracy       = %.4f", metrics.get("accuracy", float("nan")))
    logger.info("  Precision      = %.4f", metrics.get("precision", float("nan")))
    logger.info("  Recall         = %.4f", metrics.get("recall", float("nan")))
    logger.info("  BCE legada (media por lote) = %.4f", metrics["bce_batch_mean_legacy"])
    logger.info("  Predicoes validas = %d", metrics["n_predictions"])

    from importlib.metadata import version
    report = {
        "checkpoint_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "checkpoint_metadata": {k: v for k, v in checkpoint.items() if k != "model_state_dict"},
        "evaluation": metrics,
        "protocol": {
            "split": "shuffle das sequencias por aluno com random.Random(seed); 80/20",
            "seed": seed, "seed_recorded_in_checkpoint": "seed" in checkpoint,
            "train_students": split, "validation_students": len(val_seqs),
            "num_skills": num_skills, "batch_size": BATCH_SIZE,
            "max_seq_len": MAX_SEQ_LEN, "min_seq_len": MIN_SEQ_LEN,
            "threshold": 0.5,
            "validation_sequence_sha256": hashlib.sha256(
                json.dumps(val_seqs, separators=(",", ":")).encode()
            ).hexdigest(),
            "note": "Validacao reconstruida; nao constitui conjunto de teste independente.",
        },
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "scikit_learn": version("scikit-learn") if _SKLEARN_AVAILABLE else None,
                     "device": str(device)},
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Relatorio salvo: %s", report_path)
    return report


# ---------------------------------------------------------------------------
# Ponto de entrada
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Treina o modelo DKT com o dataset ASSISTments 2009."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=_DATA_DIR / "skill_builder_data_corrected.csv",
        help="Caminho para o CSV do ASSISTments (padrão: data/skill_builder_data_corrected.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_DATA_DIR,
        help="Diretório onde salvar os artefatos treinados (padrão: data/)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Não treina; carrega o checkpoint salvo e reporta AUC/Accuracy/Precision/Recall.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--num-layers", type=int, default=NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument(
        "--patience", type=int, default=PATIENCE,
        help="Early stopping: épocas sem melhora antes de encerrar o treino.",
    )
    parser.add_argument(
        "--lambda-r", type=float, default=LAMBDA_R,
        help="Peso da regularização de reconstrução (DKT+); 0 desativa.",
    )
    parser.add_argument(
        "--lambda-w1", type=float, default=LAMBDA_W1,
        help="Peso da regularização de waviness L1 (DKT+); 0 desativa.",
    )
    parser.add_argument(
        "--lambda-w2", type=float, default=LAMBDA_W2,
        help="Peso da regularização de waviness L2 (DKT+); 0 desativa.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--report-json", type=Path, help="Relatorio reproduzivel de --eval-only.")
    parser.add_argument(
        "--select-metric", choices=["auc", "bce"], default="auc",
        help="Métrica de validação usada para selecionar o melhor checkpoint.",
    )
    parser.add_argument(
        "--grad-clip", type=float, default=GRAD_CLIP_NORM,
        help="Norma máxima do gradiente (clipping).",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        logger.error(
            "CSV nao encontrado: %s\n"
            "Baixe o dataset ASSISTments 2009 em:\n"
            "  https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data\n"
            "e coloque o arquivo skill_builder_data_corrected.csv em data/",
            args.csv,
        )
        sys.exit(1)

    if args.eval_only:
        evaluate_only(
            csv_path=args.csv,
            weights_path=args.output_dir / "dkt_weights.pt",
            seed=args.seed,
            report_path=args.report_json,
        )
    else:
        train(
            csv_path=args.csv,
            output_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            patience=args.patience,
            lambda_r=args.lambda_r,
            lambda_w1=args.lambda_w1,
            lambda_w2=args.lambda_w2,
            seed=args.seed,
            select_metric=args.select_metric,
            grad_clip_norm=args.grad_clip,
        )


if __name__ == "__main__":
    main()
