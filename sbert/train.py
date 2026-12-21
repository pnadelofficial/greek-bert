#!/usr/bin/env python3
"""Train a Greek sentence encoder against a frozen English teacher.

The student only ever encodes Greek. The English side is the teacher's
precomputed, normalized embedding (sbert/precompute_teacher.py), so the two
arms differ only in the loss:

  --loss mse    distillation (Reimers & Gurevych 2020): put f(greek) on teacher(english).
  --loss mnrl   frozen-target contrastive: f(greek) must rank teacher(its english)
                first among the batch's teacher vectors, in both directions.

Model selection uses the `dev` split. The Krahn `eval` split is scored once,
at the end, and recorded via scripts/runs.py.

Metrics (Greek -> English and English -> Greek, plus their mean):
  top1   translation-search accuracy (the metric SPhilBERTa and Krahn report)
  mrr    mean reciprocal rank
  hit5   correct item in the top 5. With exactly one relevant item, P@5 = hit5 / 5.
  grc_proxy_spearman  Spearman correlation of student Greek-Greek cosine similarity
                      with teacher English-English cosine similarity. Caveat: this
                      proxy is defined by the teacher, so it favours the MSE arm.

Usage (from the project root):
  python sbert/train.py --base pnadel/palimpsestBERT --loss mse
  python sbert/train.py --base pnadel/palimpsest-modernbert --loss mnrl --false-neg-threshold 0.95
  python sbert/train.py --base pnadel/palimpsestBERT --loss mnrl --extra-negatives 65536
  python sbert/train.py --base pnadel/palimpsestBERT --loss mnrl --teacher Qwen/Qwen3-Embedding-8B --truncate-dim 1024
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "scripts"))  # appended: scripts/train.py must not shadow this file
from metrics import retrieval_metrics  # noqa: E402
from precompute_teacher import DEFAULT_TEACHER, teacher_data_path  # noqa: E402
from paths import hf_model  # noqa: E402
from runs import record_result, record_run_provenance, run_dir, write_metrics  # noqa: E402

from sentence_transformers import (  # noqa: E402
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.evaluation import SentenceEvaluator  # noqa: E402
from sentence_transformers.sentence_transformer.losses import MSELoss  # noqa: E402
from sentence_transformers.sentence_transformer.modules import Dense, Pooling, Transformer  # noqa: E402


class FrozenTargetMNRL(nn.Module):
    """InfoNCE between student(Greek) and precomputed, frozen teacher(English) vectors.

    Same inputs as MSELoss (one text column + a `label` column of teacher vectors),
    so both arms train on an identical dataset.

    With `bank` and `extra_negatives` > 0, each step also samples that many frozen teacher
    vectors from `bank` as extra Greek->English negatives. They need no forward pass, so
    they cost one matrix multiply. English->Greek stays in-batch (Greek needs the student).

    `distill_weight` > 0 adds that weight times mean(1 - cos(student, teacher)): it pulls each
    Greek vector onto its teacher vector, not just above its batch-mates. Unlike MSE it acts on
    unit vectors, so it cannot be lowered by shrinking norms toward the mean teacher vector.
    """

    def __init__(self, model: SentenceTransformer, scale: float = 20.0, false_neg_threshold: float | None = None,
                 bank: torch.Tensor | None = None, extra_negatives: int = 0, distill_weight: float = 0.0):
        super().__init__()
        self.model, self.scale, self.thr, self.distill = model, scale, false_neg_threshold, distill_weight
        # Kept fp32: the duplicate mask below compares cosines against 0.999, finer than bf16 resolves.
        self.bank = None if bank is None else F.normalize(bank.float(), dim=-1)
        self.k = extra_negatives if bank is not None else 0

    def forward(self, sentence_features, labels: torch.Tensor) -> torch.Tensor:
        g = F.normalize(self.model(sentence_features[0])["sentence_embedding"], dim=-1)
        t = F.normalize(labels.detach().to(g.dtype), dim=-1)
        scores = self.scale * g @ t.T
        if self.thr is not None:
            # Batch-mates whose English targets are near-identical (formulae) are not true negatives.
            same = (t @ t.T > self.thr) & ~torch.eye(len(t), dtype=torch.bool, device=t.device)
            scores = scores.masked_fill(same, float("-inf"))
        target = torch.arange(len(g), device=g.device)
        en2grc = F.cross_entropy(scores.T, target)
        if self.k:
            if self.bank.device != g.device:
                self.bank = self.bank.to(g.device)
            b = self.bank[torch.randint(len(self.bank), (self.k,), device=g.device)]
            extra = self.scale * g @ b.to(g.dtype).T
            # The sample can contain a row's own target or a near-duplicate of it: never a negative.
            dup = F.normalize(labels.detach().float(), dim=-1) @ b.T > (self.thr if self.thr is not None else 0.999)
            scores = torch.cat([scores, extra.masked_fill(dup, float("-inf"))], dim=1)
        loss = (F.cross_entropy(scores, target) + en2grc) / 2
        if self.distill:
            loss = loss + self.distill * (1 - (g * t).sum(-1)).mean()
        return loss


class TeacherRetrievalEvaluator(SentenceEvaluator):
    """Translation search with the student on Greek and frozen teacher vectors on English."""

    def __init__(self, greek: list[str], teacher_emb, name: str, batch_size: int = 256):
        super().__init__()
        self.greek, self.name, self.batch_size = greek, name, batch_size
        self.teacher_emb = F.normalize(torch.as_tensor(teacher_emb, dtype=torch.float32), dim=-1)
        self.primary_metric = "top1_mean"

    def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> dict[str, float]:
        q = model.encode(self.greek, batch_size=self.batch_size, convert_to_tensor=True,
                         normalize_embeddings=True, show_progress_bar=False).float()
        metrics = retrieval_metrics(q, self.teacher_emb.to(q.device))
        return self.prefix_name_to_metrics(metrics, self.name)


def build_student(base: str, teacher_dim: int, max_seq_length: int) -> SentenceTransformer:
    tr = Transformer(hf_model(base), max_seq_length=max_seq_length)
    dim = tr.get_embedding_dimension()
    mods = [tr, Pooling(dim, "mean")]
    if dim != teacher_dim:  # learned projection into the teacher's space, saved with the model
        mods.append(Dense(dim, teacher_dim, activation_function=nn.Identity()))
    return SentenceTransformer(modules=mods)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="HF id of the Greek base model.")
    p.add_argument("--loss", required=True, choices=["mse", "mnrl"])
    p.add_argument("--teacher", default=DEFAULT_TEACHER, help="Selects the precomputed data; see precompute_teacher.py.")
    p.add_argument("--data", default=None, help="Override the teacher-derived data path.")
    p.add_argument("--output", default=None, help="Default: runs/<RUN_NAME>/sbert/<base>-<loss>-<teacher>.")
    p.add_argument("--epochs", type=float, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-seq-length", type=int, default=128)
    p.add_argument("--scale", type=float, default=20.0, help="MNRL only: softmax scale (1/temperature).")
    p.add_argument("--false-neg-threshold", type=float, default=None,
                   help="MNRL only: mask batch-mates whose teacher vectors exceed this cosine.")
    p.add_argument("--extra-negatives", type=int, default=0,
                   help="MNRL only: frozen teacher vectors sampled from train per step as extra "
                        "Greek->English negatives (e.g. 65536). 0 = in-batch only.")
    p.add_argument("--distill-weight", type=float, default=0.0,
                   help="MNRL only: add this weight times mean(1 - cos(student, teacher)). 0 = off.")
    p.add_argument("--truncate-dim", type=int, default=None,
                   help="Selects data precomputed with this --truncate-dim (see precompute_teacher.py).")
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-rows", type=int, default=None, help="Subsample train (smoke tests).")
    return p.parse_args(argv)


def main(argv=None) -> dict[str, float]:
    args = parse_args(argv)
    from datasets import load_from_disk

    if (args.extra_negatives or args.distill_weight) and args.loss != "mnrl":
        sys.exit("--extra-negatives and --distill-weight only apply to --loss mnrl")
    data_path = Path(args.data) if args.data else teacher_data_path(args.teacher, args.truncate_dim)
    if not data_path.exists():
        trunc = f" --truncate-dim {args.truncate_dim}" if args.truncate_dim else ""
        sys.exit(f"{data_path} not found. Run: python sbert/precompute_teacher.py --teacher {args.teacher}{trunc}")
    dsd = load_from_disk(str(data_path))
    teacher_dim = len(dsd["dev"][0]["label"])
    meta = json.loads((data_path / "teacher.json").read_text())  # what the labels really came from
    teacher = meta["teacher"] + (f"-d{meta['truncate_dim']}" if meta.get("truncate_dim") else "")

    label = f"{args.base.split('/')[-1]}-{args.loss}-{teacher.split('/')[-1]}"
    output = Path(args.output) if args.output else run_dir() / "sbert" / label
    record_run_provenance(stage=f"sbert-{label}", config_dict=vars(args),
                          extra={"data": str(data_path), "teacher": teacher})

    train = dsd["train"].shuffle(seed=args.seed)
    if args.max_train_rows:
        train = train.select(range(min(args.max_train_rows, len(train))))
    train = train.select_columns(["non_english", "label"])  # input column first, then label

    model = build_student(args.base, teacher_dim, args.max_seq_length)
    bank = None
    if args.extra_negatives:
        bank = train.with_format("torch")[:]["label"]  # a slice returns one stacked tensor
        assert bank.ndim == 2, f"expected an (N, dim) label tensor, got {tuple(bank.shape)}"
    loss = MSELoss(model) if args.loss == "mse" else FrozenTargetMNRL(
        model, args.scale, args.false_neg_threshold, bank=bank, extra_negatives=args.extra_negatives,
        distill_weight=args.distill_weight)
    dev_eval = TeacherRetrievalEvaluator(dsd["dev"]["non_english"], dsd["dev"]["label"], "dev", args.batch_size)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup_ratio,  # a float < 1 is read as a ratio in Transformers v5
        bf16=use_bf16,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_dev_top1_mean",
        greater_is_better=True,
        logging_steps=50,
        seed=args.seed,
        report_to="tensorboard" if torch.cuda.is_available() else "none",
    )
    # shortcut: single-process only. Under DDP each GPU would see only its own batch as negatives;
    # for multi-GPU, gather teacher/student vectors across devices first.
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=train, loss=loss, evaluator=dev_eval)
    trainer.train()
    model.save(str(output / "final"))
    # The English side of every later eval must use this teacher; bge and mpnet are both 768-d, so a mix-up is silent.
    (output / "final" / "teacher.json").write_text(json.dumps(meta, indent=2))

    test = TeacherRetrievalEvaluator(dsd["eval"]["non_english"], dsd["eval"]["label"], "krahn_eval", args.batch_size)
    results = test(model)
    dev_best = dev_eval(model)
    write_metrics({**results, **dev_best, "output": str(output / "final")}, stage=f"sbert-{label}")
    for metric in ("top1_mean", "grc2en_top1", "en2grc_top1", "mrr_mean", "hit5_mean", "grc_proxy_spearman"):
        record_result(stage="sbert", model=label, metric=metric, value=results[f"krahn_eval_{metric}"],
                      split="krahn-eval", seed=args.seed)
    print({k: round(v, 4) for k, v in results.items()})
    return results


if __name__ == "__main__":
    main()
