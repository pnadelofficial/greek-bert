#!/usr/bin/env python3
"""Score the external baseline sentence encoders on the Krahn eval set, with the
same metrics and data as sbert/train.py (see sbert/metrics.py).

Baselines:
  sphilberta   bowphs/SPhilBerta (Riemenschneider & Frank 2023). Mean pooling,
               distilled from an mpnet English teacher. Loads with sentence-transformers.
  shlm-grc-en  kevinkrahn/shlm-grc-en (Krahn et al.). CLS pooling, distilled from
               BAAI/bge-base-en-v1.5. Custom code written for transformers 4.x: run it
               in an env pinned to transformers==4.46.1 (slurm/sbert.sh STAGE=baselines).

English-side modes:
  self     the model also encodes the English. This is how each baseline is used,
           and what their papers report.
  teacher  the model's Greek vs. the precomputed teacher vectors: the protocol used for
           our own models. Only meaningful for a model distilled into that teacher's
           space, so it is run for SPhilBERTa (mpnet) but not shlm-grc-en (bge).

grc_proxy_spearman always uses the precomputed teacher's English vectors as the
reference, so it is on one scale for every model. That favours models distilled from
the same teacher (ours, SPhilBERTa) over shlm-grc-en.

Caveat: SPhilBERTa's training data (bowphs/latin-greek-english-parallel) may overlap
the Krahn eval set. That question is with its authors; read its numbers with this in mind.

Usage (from the project root):
  python sbert/evaluate_baselines.py --models sphilberta
  uv run --isolated --no-project --with transformers==4.46.1 --with torch --with datasets \\
      --with scipy python sbert/evaluate_baselines.py --models shlm-grc-en
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "scripts"))  # appended: scripts/train.py must not shadow sbert/
from metrics import retrieval_metrics  # noqa: E402
from paths import hf_model  # noqa: E402
from precompute_teacher import DEFAULT_TEACHER, teacher_data_path  # noqa: E402
from runs import record_result, record_run_provenance, write_metrics  # noqa: E402

# name -> (HF id, loader, English-side modes)
BASELINES = {
    "sphilberta": ("bowphs/SPhilBerta", "sentence_transformers", ("self", "teacher")),
    "shlm-grc-en": ("kevinkrahn/shlm-grc-en", "hlm", ("self",)),
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def st_encoder(repo_id: str, batch_size: int, max_seq_length: int | None = None):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(hf_model(repo_id), device=DEVICE)
    if max_seq_length:
        model.max_seq_length = max_seq_length
    return lambda texts: model.encode(texts, batch_size=batch_size, convert_to_tensor=True,
                                      normalize_embeddings=True, show_progress_bar=True).float()


def hlm_encoder(repo_id: str, batch_size: int):
    """CLS pooling via plain transformers, as the shlm-grc-en model card prescribes."""
    from transformers import AutoModel
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    path = hf_model(repo_id)
    # tokenizer_config.json names HLMTokenizer but has no auto_map, so AutoTokenizer can't find it.
    tok = get_class_from_dynamic_module("tokenization_hlm.HLMTokenizer", path).from_pretrained(path)
    model = AutoModel.from_pretrained(path, trust_remote_code=True).to(DEVICE).eval()

    @torch.no_grad()
    def encode(texts):
        out = []
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i:i + batch_size], padding=True, truncation=True,
                        max_length=model.config.max_seq_length, return_tensors="pt").to(DEVICE)
            out.append(F.normalize(model(**batch)[0][:, 0].float(), dim=-1))
        return torch.cat(out)

    return encode


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=",".join(BASELINES), help=f"Comma list from: {', '.join(BASELINES)}.")
    p.add_argument("--teacher", default=DEFAULT_TEACHER, help="Selects the precomputed data (teacher vectors).")
    p.add_argument("--data", default=None, help="Override the teacher-derived data path.")
    p.add_argument("--split", default="eval", help="eval = Krahn's held-out set.")
    p.add_argument("--batch-size", type=int, default=128)
    return p.parse_args(argv)


def main(argv=None) -> dict[str, dict[str, float]]:
    args = parse_args(argv)
    from datasets import load_from_disk

    names = [n.strip() for n in args.models.split(",") if n.strip()]
    unknown = set(names) - set(BASELINES)
    if unknown:
        sys.exit(f"Unknown baseline(s) {sorted(unknown)}; choose from {list(BASELINES)}")
    data_path = Path(args.data) if args.data else teacher_data_path(args.teacher)
    if not data_path.exists():
        sys.exit(f"{data_path} not found. Run: python sbert/precompute_teacher.py --teacher {args.teacher}")
    split = load_from_disk(str(data_path))[args.split]
    greek, english = split["non_english"], split["english"]
    teacher = F.normalize(torch.tensor(split["label"], dtype=torch.float32), dim=-1).to(DEVICE)

    stage = f"sbert-baselines-{'-'.join(names)}"  # one entry per invocation; the two envs run separately
    record_run_provenance(stage=stage, config_dict=vars(args),
                          extra={"data": str(data_path), "models": {n: BASELINES[n][0] for n in names}})
    results = {}
    for name in names:
        repo_id, loader, modes = BASELINES[name]
        encode = (st_encoder if loader == "sentence_transformers" else hlm_encoder)(repo_id, args.batch_size)
        q = encode(greek)
        for mode in modes:
            d = encode(english) if mode == "self" else teacher
            if d.shape[1] != q.shape[1]:
                sys.exit(f"{name} [{mode}]: Greek dim {q.shape[1]} != English dim {d.shape[1]}")
            m = retrieval_metrics(q, d, proxy_ref=teacher)
            label = f"{name}[{mode}]"
            results[label] = m
            for metric in ("top1_mean", "grc2en_top1", "en2grc_top1", "mrr_mean", "hit5_mean", "grc_proxy_spearman"):
                record_result(stage="sbert", model=label, metric=metric, value=m[metric], split=f"krahn-{args.split}")
            print(label, {k: round(v, 4) for k, v in m.items()})
    write_metrics(results, stage=stage)
    return results


if __name__ == "__main__":
    main()
