"""Self-checks for sbert/train.py's metrics and frozen-target loss. Run: python sbert/test_sbert.py"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import retrieval_metrics  # noqa: E402
from train import FrozenTargetMNRL  # noqa: E402


class Passthrough(nn.Module):
    def forward(self, features):
        return {"sentence_embedding": features["x"]}


def test_retrieval_metrics():
    torch.manual_seed(0)
    d = F.normalize(torch.randn(200, 16), dim=-1)
    m = retrieval_metrics(d.clone(), d)
    assert m["top1_mean"] == 1.0 and m["mrr_mean"] == 1.0 and m["hit5_mean"] == 1.0
    assert m["grc_proxy_spearman"] > 0.999
    shuffled = retrieval_metrics(d[torch.randperm(200)], d)
    assert shuffled["top1_mean"] < 0.05 and shuffled["mrr_mean"] < m["mrr_mean"]


def test_frozen_target_mnrl():
    torch.manual_seed(0)
    t = F.normalize(torch.randn(8, 16), dim=-1)
    loss = FrozenTargetMNRL(Passthrough())
    aligned = loss([{"x": t.clone()}], t)
    random = loss([{"x": torch.randn(8, 16)}], t)
    assert aligned < random
    # Two batch-mates with identical targets: masking removes the false negative and lowers the loss.
    t_dup = t.clone()
    t_dup[1] = t_dup[0]
    unmasked = loss([{"x": t_dup.clone()}], t_dup)
    masked = FrozenTargetMNRL(Passthrough(), false_neg_threshold=0.99)([{"x": t_dup.clone()}], t_dup)
    assert torch.isfinite(masked) and masked < unmasked


def test_extra_negatives():
    torch.manual_seed(0)
    t = F.normalize(torch.randn(8, 16), dim=-1)
    # A bank made only of the batch's own targets: each row's copies of its target must be masked,
    # or an aligned student would be penalized for matching its own target (~log(#copies) loss).
    bank = t.repeat(100, 1)
    loss = FrozenTargetMNRL(Passthrough(), bank=bank, extra_negatives=512)
    aligned = loss([{"x": t.clone()}], t)
    assert torch.isfinite(aligned) and aligned < 0.5, aligned
    assert aligned < loss([{"x": torch.randn(8, 16)}], t)
    # Random negatives make the task harder than in-batch alone.
    noise = FrozenTargetMNRL(Passthrough(), bank=torch.randn(5000, 16), extra_negatives=2048)
    x = t + 0.5 * torch.randn(8, 16)
    assert noise([{"x": x}], t) > FrozenTargetMNRL(Passthrough())([{"x": x}], t)


def test_distill_weight():
    torch.manual_seed(0)
    t = F.normalize(torch.randn(8, 16), dim=-1)
    base, distill = FrozenTargetMNRL(Passthrough()), FrozenTargetMNRL(Passthrough(), distill_weight=5.0)
    # Aligned (at any norm): cos = 1, so the term adds nothing.
    assert torch.allclose(distill([{"x": 3 * t}], t), base([{"x": 3 * t}], t), atol=1e-5)
    # Off-target: the term adds weight * mean(1 - cos).
    x = t + 0.5 * torch.randn(8, 16)
    expected = 5.0 * (1 - F.cosine_similarity(x, t)).mean()
    assert torch.allclose(distill([{"x": x}], t) - base([{"x": x}], t), expected, atol=1e-5)


def test_krahn_retrieval_scores():
    from evaluate_krahn import retrieval_scores
    d = F.normalize(torch.randn(50, 16), dim=-1)
    perfect = retrieval_scores(d[:4].clone(), d, [{0}, {1}, {2}, {3}])
    assert perfect == {"sr_recall10": 100.0, "sr_map20": 100.0, "sr_mrr20": 100.0}, perfect
    # Two relevant passages, only one retrievable at rank 1: recall@10 = 50, AP@20 = (1/1) / 2 = 50.
    q = d[:1].clone()
    far = F.normalize(-d[0:1], dim=-1)  # the least similar possible vector: never in the top 20
    half = retrieval_scores(q, torch.cat([d, far]), [{0, 50}])
    assert abs(half["sr_recall10"] - 50) < 1e-9 and abs(half["sr_map20"] - 50) < 1e-9, half


if __name__ == "__main__":
    test_retrieval_metrics()
    test_frozen_target_mnrl()
    test_extra_negatives()
    test_distill_weight()
    test_krahn_retrieval_scores()
    print("ok")
