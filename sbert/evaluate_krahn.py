#!/usr/bin/env python3
"""Score sentence encoders on Krahn et al. (2023)'s STS and semantic-retrieval sets.

Files (kevinkrahn/ancient-greek-datasets, cached in data/krahn_raw/):
  sts.txt        5-line blocks: Greek A, English A, Greek B, English B, gold score in [0, 1].
                 Gold = an English cross-encoder on expert-checked literal translations (paper sec. 4.2).
  sr_search.txt  one or more "Q: <English query>" lines, then the relevant passage(s), each as
                 3 lines: "<Author, Work, tlgXXXX.tlgYYY>", Greek, English.
  sr_corpus.txt  3-line blocks (citation, Greek, English): the passages searched.

Metrics:
  STS  Spearman(cosine, gold) x 100, as in the paper's Table 4, for GRC-GRC (the Greek-to-Greek
       number), GRC-EN (both cross pairings) and EN-EN. GRC-GRC gets a bootstrap 95% CI and,
       between the models of one invocation, P(model A > model B) over the same resamples:
       165 pairs cannot separate models a couple of points apart.
  SR   English query -> Greek passages: recall@10 and mAP@20 (the paper's metrics) plus MRR.
       Every "Q:" line is one query; queries listed together share their relevant passages.

Who encodes the English:
  baselines (sphilberta, shlm-grc-en)  the model itself, as in their papers.
  our students                         the teacher they were trained against (read from
                                       <model>/teacher.json, which sbert/train.py writes), since
                                       they only read Greek. SR queries use the teacher's "query"
                                       prompt if it has one (Qwen3/Yuan); English passages/targets
                                       never get a prompt, matching precompute_teacher.py.

Overlap: with the parallel corpus present, also reports how much of the STS sentences and SR
passages already occur in our training Greek (exact match after normalization), so contamination
can be stated rather than guessed.

Usage (from the project root):
  python sbert/evaluate_krahn.py --models runs/sbert-palimpsestBERT-mnrl/sbert/palimpsestBERT-mnrl-all-mpnet-base-v2/final,sphilberta
  python sbert/evaluate_krahn.py --models <old-model-dir> --teacher sentence-transformers/all-mpnet-base-v2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "scripts"))  # appended: scripts/train.py must not shadow sbert/
from evaluate_baselines import BASELINES, DEVICE, hlm_encoder, st_encoder  # noqa: E402
from paths import REPO_ROOT, hf_model  # noqa: E402
from precompute_teacher import DEFAULT_SOURCE  # noqa: E402
from runs import record_result, record_run_provenance, run_dir, write_metrics  # noqa: E402

KRAHN_DIR = REPO_ROOT / "data" / "krahn_raw"
CITATION = re.compile(r"tlg\d{4}\.tlg\d{3}[a-z]?\s*$")  # some works carry a suffix, e.g. tlg0007.tlg084a


def _lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_sts(path: Path):
    lines = _lines(path)
    if len(lines) % 5:
        sys.exit(f"{path}: {len(lines)} non-blank lines, not a multiple of 5")
    blocks = [lines[i:i + 5] for i in range(0, len(lines), 5)]
    ga, ea, gb, eb, gold = (list(col) for col in zip(*blocks))
    return ga, ea, gb, eb, np.array([float(g) for g in gold])  # float() fails loudly if the layout is off


def load_sr(search: Path, corpus: Path):
    """Returns queries, per-query sets of relevant corpus indices, the corpus Greek, and #passages added."""
    lines = _lines(corpus)
    if len(lines) % 3 or not all(CITATION.search(lines[i]) for i in range(0, len(lines), 3)):
        sys.exit(f"{corpus}: expected 3-line blocks starting with a '..., tlgXXXX.tlgYYY' citation")
    passages = [lines[i + 1] for i in range(0, len(lines), 3)]
    index = {g: i for i, g in enumerate(passages)}

    groups, lines, i = [], _lines(search), 0  # groups: (queries, relevant Greek passages)
    while i < len(lines):
        queries = []
        while i < len(lines) and lines[i].startswith("Q:"):
            queries.append(lines[i][2:].strip()); i += 1
        relevant = []
        while i < len(lines) and not lines[i].startswith("Q:"):
            if not CITATION.search(lines[i]) or i + 2 >= len(lines):
                sys.exit(f"{search}: line {lines[i][:60]!r} is neither a query nor a citation")
            relevant.append(lines[i + 1]); i += 3
        if not queries or not relevant:
            sys.exit(f"{search}: a query group without queries or relevant passages near {lines[min(i, len(lines) - 1)][:60]!r}")
        groups.append((queries, relevant))

    added = 0
    for _, relevant in groups:  # a relevant passage missing from the corpus is added, or it could never be found
        for g in relevant:
            if g not in index:
                index[g] = len(passages); passages.append(g); added += 1
    queries = [q for qs, _ in groups for q in qs]
    rel = [{index[g] for g in relevant} for qs, relevant in groups for _ in qs]
    return queries, rel, passages, len(groups), added


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(x, y)[0]) * 100


def retrieval_scores(q: torch.Tensor, d: torch.Tensor, rel: list[set[int]]) -> dict[str, float]:
    top = (q @ d.T).topk(20, dim=1).indices.cpu().tolist()
    recall, ap, rr = [], [], []
    for ranked, r in zip(top, rel):
        hits = [doc in r for doc in ranked]
        recall.append(sum(hits[:10]) / len(r))
        precisions = [sum(hits[:k + 1]) / (k + 1) for k in range(20) if hits[k]]
        ap.append(sum(precisions) / min(len(r), 20))
        rr.append(next((1 / (k + 1) for k, h in enumerate(hits) if h), 0.0))
    return {"sr_recall10": float(100 * np.mean(recall)), "sr_map20": float(100 * np.mean(ap)),
            "sr_mrr20": float(100 * np.mean(rr))}


def normalize_greek(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def overlap_report(train_greek, sts_greek, sr_greek) -> dict[str, float]:
    seen = {normalize_greek(g) for g in train_greek}
    sts_hit = [normalize_greek(g) in seen for g in sts_greek]
    fractions = []
    for passage in sr_greek:  # passages are multi-sentence; training rows are sentences or clauses
        segs = [normalize_greek(s) for s in re.split(r"[.;·:]", passage)]
        segs = [s for s in segs if len(s.split()) >= 4]
        if segs:
            fractions.append(sum(s in seen for s in segs) / len(segs))
    return {"sts_sentences_in_train": float(np.mean(sts_hit)),
            "sr_passage_mean_segments_in_train": float(np.mean(fractions)) if fractions else 0.0,
            "sr_passages_half_or_more_in_train": float(np.mean([f >= 0.5 for f in fractions])) if fractions else 0.0}


def teacher_encoder(teacher: str, truncate_dim: int | None, batch_size: int):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(hf_model(teacher), device=DEVICE, model_kwargs={"dtype": "auto"})
    model.max_seq_length = min(model.max_seq_length or 512, 512)  # same cap as precompute_teacher.py
    query_prompt = "query" if (model.prompts or {}).get("query") else None  # ST 6 defaults to an empty one

    def encode(texts, query=False):
        e = model.encode(texts, batch_size=batch_size, convert_to_tensor=True, show_progress_bar=True,
                         prompt_name=query_prompt if query else None).float()
        return F.normalize(e[:, :truncate_dim] if truncate_dim else e, dim=-1)

    return encode, query_prompt


def resolve(spec: str, args) -> tuple[str, dict]:
    """A baseline name, or a trained model directory -> (label, info)."""
    if spec in BASELINES:
        return spec, {"kind": "baseline", "repo": BASELINES[spec][0], "loader": BASELINES[spec][1]}
    path = Path(spec)
    if not path.exists():
        sys.exit(f"{spec}: neither a baseline ({', '.join(BASELINES)}) nor an existing model directory")
    meta_file = path / "teacher.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        teacher, trunc = meta["teacher"], meta.get("truncate_dim")
    else:  # models trained before train.py saved teacher.json
        if not args.teacher:
            sys.exit(f"{spec} has no teacher.json: pass --teacher (and --truncate-dim if used in training)")
        teacher, trunc = args.teacher, args.truncate_dim
        if teacher.rstrip("/").split("/")[-1] not in str(path.absolute()):
            sys.exit(f"{spec}: its path does not name teacher {teacher}; refusing to guess the English side")
    # runs/<RUN>/sbert/<label>/final -> RUN, so two runs of one config (e.g. a 10-epoch rerun) stay distinct
    p = path.absolute()
    if p.name == "final":
        p = p.parent.parent.parent if p.parent.parent.name == "sbert" else p.parent
    label = p.name
    return label, {"kind": "student", "path": str(path), "teacher": teacher, "truncate_dim": trunc}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", required=True, help="Comma list of trained model dirs and/or baseline names.")
    p.add_argument("--teacher", default=None, help="English side for model dirs without teacher.json.")
    p.add_argument("--truncate-dim", type=int, default=None, help="With --teacher, if training used it.")
    p.add_argument("--krahn-dir", default=str(KRAHN_DIR))
    p.add_argument("--train-data", default=str(DEFAULT_SOURCE), help="Parallel corpus for the overlap report.")
    p.add_argument("--max-seq-length", type=int, default=None,
                   help="Override the students' Greek token limit (default: as trained, 128). SR passages are long.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    kdir = Path(args.krahn_dir)
    ga, ea, gb, eb, gold = load_sts(kdir / "sts.txt")
    queries, rel, passages, n_groups, added = load_sr(kdir / "sr_search.txt", kdir / "sr_corpus.txt")
    print(f"STS: {len(gold)} pairs | SR: {len(queries)} queries in {n_groups} groups, {len(passages)} passages"
          f" ({added} relevant passages added to the corpus)")

    models = dict(resolve(s.strip(), args) for s in args.models.split(",") if s.strip())
    stage = "sbert-krahn-" + "-".join(models)[:150]
    record_run_provenance(stage=stage, config_dict=vars(args), extra={"models": models})
    out: dict = {"data": {"sts_pairs": len(gold), "sr_queries": len(queries), "sr_groups": n_groups,
                    "sr_passages": len(passages), "sr_relevant_added": added}}

    if Path(args.train_data).exists():
        from datasets import load_from_disk
        out["overlap"] = overlap_report(load_from_disk(args.train_data)["train"]["non_english"], ga + gb,
                                        sorted({passages[i] for r in rel for i in r}))
        print("overlap with training Greek:", {k: round(v, 3) for k, v in out["overlap"].items()})

    teachers: dict[tuple, tuple] = {}  # (teacher, truncate_dim) -> (encode, prompt, cached English)
    rng = np.random.default_rng(args.seed)
    boot = rng.integers(0, len(gold), size=(args.bootstrap, len(gold)))
    sts_sims, results = {}, {}
    for label, info in models.items():
        if info["kind"] == "baseline":
            enc = (st_encoder(info["repo"], args.batch_size, args.max_seq_length) if info["loader"] == "sentence_transformers"
                   else hlm_encoder(info["repo"], args.batch_size))
            e_a, e_b, q = enc(ea), enc(eb), enc(queries)
            greek_enc, prompt = enc, None
        else:
            key = (info["teacher"], info["truncate_dim"])
            if key not in teachers:
                t_enc, prompt = teacher_encoder(*key, args.batch_size)
                teachers[key] = (prompt, t_enc(ea), t_enc(eb), t_enc(queries, query=True))
                del t_enc  # free the teacher (up to 8B) before the student loads
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            prompt, e_a, e_b, q = teachers[key]
            greek_enc = st_encoder(info["path"], args.batch_size, args.max_seq_length)
        g_a, g_b, docs = greek_enc(ga), greek_enc(gb), greek_enc(passages)
        if docs.shape[1] != q.shape[1]:
            sys.exit(f"{label}: Greek dim {docs.shape[1]} != English dim {q.shape[1]}")

        cos = lambda x, y: (x * y).sum(-1).cpu().numpy()  # noqa: E731
        grc = cos(g_a, g_b)
        boots = np.array([spearman(grc[b], gold[b]) for b in boot])
        m = {"sts_grc_grc": spearman(grc, gold),
             "sts_grc_grc_ci_low": float(np.percentile(boots, 2.5)), "sts_grc_grc_ci_high": float(np.percentile(boots, 97.5)),
             "sts_grc_en": spearman(np.concatenate([cos(g_a, e_b), cos(e_a, g_b)]), np.concatenate([gold, gold])),
             "sts_en_en": spearman(cos(e_a, e_b), gold),
             **retrieval_scores(q, docs, rel), "sr_query_prompt": prompt or ""}
        results[label], sts_sims[label] = m, (grc, boots)
        for metric in ("sts_grc_grc", "sts_grc_en", "sts_en_en", "sr_recall10", "sr_map20", "sr_mrr20"):
            record_result(stage="sbert-krahn", model=label, metric=metric, value=float(m[metric]),
                          split="krahn-sts" if metric.startswith("sts") else "krahn-sr")
        print(label, {k: round(v, 2) if isinstance(v, float) else v for k, v in m.items()})
        del greek_enc

    # Per-pair similarities accumulate in one file per run, so models scored by separate invocations
    # (shlm-grc-en runs in its own env) still enter the paired comparison. The resamples come from a
    # fixed seed, so they are identical across invocations.
    sims_file = run_dir() / "krahn_sts_grc_sims.json"
    stored = json.loads(sims_file.read_text()) if sims_file.exists() else {}
    if stored and (stored.get("gold") != gold.tolist() or stored.get("seed") != args.seed):
        stored = {}  # different data or resamples: start over rather than compare incomparable runs
    stored.update({"gold": gold.tolist(), "seed": args.seed, **{k: v[0].tolist() for k, v in sts_sims.items()}})
    sims_file.write_text(json.dumps(stored))
    all_boots = {k: np.array([spearman(np.asarray(v)[b], gold[b]) for b in boot])
                 for k, v in stored.items() if k not in ("gold", "seed")}
    # Paired comparison on the same resamples: how often A's GRC-GRC Spearman beats B's.
    labels = list(all_boots)
    out["sts_grc_grc_p_a_beats_b"] = {f"{a} > {b}": float(np.mean(all_boots[a] > all_boots[b]))
                                      for i, a in enumerate(labels) for b in labels[i + 1:]}
    out["models"] = results
    write_metrics(out, stage=stage)
    for k, v in out["sts_grc_grc_p_a_beats_b"].items():
        print(f"P({k}) = {v:.2f}")
    return out


if __name__ == "__main__":
    main()
