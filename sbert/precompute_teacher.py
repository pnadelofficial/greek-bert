#!/usr/bin/env python3
"""Precompute frozen English-teacher embeddings for SBERT training.

Run once per teacher, before any sbert/train.py run. Both training arms (MSE
distillation and frozen-target MNRL) read the same output, so the teacher side
is identical across the whole grid.

Input:  the DatasetDict from scripts/prepare_parallel_corpus.py
        (splits train / eval; columns english, non_english, source_language, source)
Output: the same data plus a `label` column (L2-normalized teacher embedding of
        `english`), saved to data/grc_en_parallel_pairs__<teacher-name>/ with splits:
          train  training pairs
          dev    seeded hold-out from train, for checkpoint selection
          eval   Krahn et al.'s held-out set, untouched: final scoring only

The dev split is carved with a fixed seed, so every teacher gets the same dev
rows. Its default size is close to eval's (5,264), because top-1 accuracy
depends on the candidate-pool size and the two should be on the same scale.

Usage (from the project root):
  python sbert/precompute_teacher.py                                   # all-mpnet-base-v2
  python sbert/precompute_teacher.py --teacher <hf-id-of-other-teacher>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT / "scripts"))  # appended: scripts/train.py must not shadow sbert/train.py
from paths import hf_model  # noqa: E402
DEFAULT_TEACHER = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_SOURCE = REPO_ROOT / "data" / "grc_en_parallel_pairs"


def teacher_data_path(teacher: str) -> Path:
    """Where the labelled data for `teacher` lives. Shared with train.py."""
    return REPO_ROOT / "data" / f"grc_en_parallel_pairs__{teacher.rstrip('/').split('/')[-1]}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default=DEFAULT_TEACHER, help="HF id of the frozen English teacher.")
    p.add_argument("--source", default=str(DEFAULT_SOURCE), help="Output of scripts/prepare_parallel_corpus.py.")
    p.add_argument("--out", default=None, help="Default: data/grc_en_parallel_pairs__<teacher-name>.")
    p.add_argument("--dev-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=256)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from datasets import DatasetDict, load_from_disk
    from sentence_transformers import SentenceTransformer

    out = Path(args.out) if args.out else teacher_data_path(args.teacher)
    src = load_from_disk(args.source)
    split = src["train"].train_test_split(test_size=args.dev_size, seed=args.seed)
    dsd = DatasetDict({"train": split["train"], "dev": split["test"], "eval": src["eval"]})

    teacher = SentenceTransformer(hf_model(args.teacher))
    print(f"Teacher {args.teacher}: dim {teacher.get_embedding_dimension()}")

    def embed(batch):
        # Normalized so MSE on these targets is 2 - 2*cos, i.e. no capacity spent matching vector length.
        return {"label": teacher.encode(batch["english"], batch_size=args.batch_size,
                                        normalize_embeddings=True, convert_to_numpy=True)}

    dsd = dsd.map(embed, batched=True, batch_size=10_000, desc="teacher-encode")
    dsd.save_to_disk(str(out))
    (out / "teacher.json").write_text(json.dumps({
        "teacher": args.teacher, "source": str(args.source), "dev_size": args.dev_size,
        "seed": args.seed, "dim": teacher.get_embedding_dimension(),
        "rows": {k: len(v) for k, v in dsd.items()},
    }, indent=2))
    print(f"Saved -> {out}: " + ", ".join(f"{k} {len(v)}" for k, v in dsd.items()))


if __name__ == "__main__":
    main()
