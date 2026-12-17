"""Translation-search metrics shared by sbert/train.py and sbert/evaluate_baselines.py.

Needs only torch + scipy (no sentence-transformers), so it also runs in the
transformers-4.x environment that kevinkrahn/shlm-grc-en requires.
"""

from __future__ import annotations

import torch


def retrieval_metrics(q: torch.Tensor, d: torch.Tensor, proxy_ref: torch.Tensor | None = None,
                      proxy_n: int = 2000) -> dict[str, float]:
    """q[i] (Greek) and d[i] (English) are a translation pair; all inputs L2-normalized.

    top1 / mrr / hit5 for Greek->English, English->Greek and their mean. With one relevant
    item, P@5 = hit5 / 5. grc_proxy_spearman correlates the Greek-Greek cosine similarities in q
    with the English-English ones in proxy_ref (default d), over the first proxy_n pairs.
    """
    sims = q @ d.T
    diag = sims.diagonal()
    out = {}
    # 0-based rank of the correct item; ties count in the model's favour.
    for name, rank in (("grc2en", (sims > diag[:, None]).sum(1)), ("en2grc", (sims > diag[None, :]).sum(0))):
        rank = rank.float()
        out[f"{name}_top1"] = (rank == 0).float().mean().item()
        out[f"{name}_mrr"] = (1 / (rank + 1)).mean().item()
        out[f"{name}_hit5"] = (rank < 5).float().mean().item()
    for m in ("top1", "mrr", "hit5"):
        out[f"{m}_mean"] = (out[f"grc2en_{m}"] + out[f"en2grc_{m}"]) / 2

    from scipy.stats import spearmanr
    ref = d if proxy_ref is None else proxy_ref.to(q.device)
    n = min(proxy_n, len(q))
    iu = torch.triu_indices(n, n, offset=1, device=q.device)
    student = (q[:n] @ q[:n].T)[iu[0], iu[1]]
    teacher = (ref[:n] @ ref[:n].T)[iu[0], iu[1]]
    out["grc_proxy_spearman"] = float(spearmanr(student.float().cpu().numpy(), teacher.float().cpu().numpy())[0])
    return out
