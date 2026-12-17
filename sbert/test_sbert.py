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


if __name__ == "__main__":
    test_retrieval_metrics()
    test_frozen_target_mnrl()
    print("ok")
