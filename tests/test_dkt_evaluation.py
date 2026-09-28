"""Regressao da BCE: cada predicao valida deve ter o mesmo peso.

Executar este arquivo isoladamente: outros testes legados substituem torch por stubs.
"""
import math
import torch
from backend.kt.train import evaluate_metrics


def batch(probabilities, targets, mask):
    x = torch.tensor(probabilities, dtype=torch.float32).reshape(1, -1, 1)
    return (x, torch.zeros(x.shape[:2], dtype=torch.long),
            torch.tensor([targets], dtype=torch.float32),
            torch.tensor([mask]), torch.tensor([len(targets)]))


def test_bce_independent_of_batch_partition_and_padding():
    model = torch.nn.Identity()
    device = torch.device("cpu")
    split = [batch([0.9, 0.8, 0.999], [1, 1, 0], [True, True, False]),
             batch([0.7], [0], [True])]
    together = [batch([0.9, 0.8, 0.7], [1, 1, 0], [True, True, True])]
    a = evaluate_metrics(model, split, device)
    b = evaluate_metrics(model, together, device)
    expected = torch.nn.functional.binary_cross_entropy(
        torch.tensor([0.9, 0.8, 0.7]), torch.tensor([1., 1., 0.])).item()
    assert a["n_predictions"] == b["n_predictions"] == 3
    assert math.isclose(a["bce"], expected, rel_tol=1e-6)
    assert math.isclose(a["bce"], b["bce"], rel_tol=1e-6)
    assert abs(a["bce_batch_mean_legacy"] - a["bce"]) > 0.1
    for key in ("auc", "accuracy", "precision", "recall"):
        if key in a:
            assert math.isclose(a[key], b[key], rel_tol=1e-6)


if __name__ == "__main__":
    test_bce_independent_of_batch_partition_and_padding()
    print("OK: BCE independente dos lotes; padding excluido; metricas preservadas.")
