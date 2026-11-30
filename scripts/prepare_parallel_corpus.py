#!/usr/bin/env python3
"""Build a combined Greek-English parallel-sentence corpus for the Palimpsest
sentence-transformer work, from the two released datasets behind the two
external "gold standard" baselines (SPhilBERTa and kevinkrahn/shlm-grc-en):

  1. bowphs/latin-greek-english-parallel (HF) -- the parallel data
     SPhilBERTa (Riemenschneider & Frank 2023) was trained on. Filtered here
     to source_language == "greek" AND source == "perseus" (drops the Latin
     rows and the Bible/OPUS/Rosenthal rows, per the plan to compare against
     SPhilBERTa using only its Perseus-derived Greek-English pairs).
  2. kevinkrahn/ancient-greek-datasets (GitHub) -- the parallel data behind
     kevinkrahn/shlm-grc-en (Krahn, Tate & Lamicela 2023), a SEPARATE,
     Greek-English-only sentence-embedding model/paper (not SPhilBERTa,
     despite both using Reimers & Gurevych 2020 knowledge distillation).
     translation_pairs_a.txt / translation_pairs_b.txt are their ~380k
     training pairs (tab-separated: greek<TAB>english per line);
     translation_pairs_eval.txt is their OWN 5k held-out translation-search
     eval set -- kept as a separate "eval" split here, never merged into
     "train" (see the leak-protection step below).

IMPORTANT -- this is NOT a clean, independent eval set. It is training data
for both of the external models we eventually want to compare against.
Evaluating SPhilBERTa or shlm-grc-en on samples drawn from their own training
data would overstate their performance. Legitimate uses of this output:
  * extra training data for OUR OWN models (they never saw either source).
  * a basis to build a genuinely held-out eval set from, by further checking
    for work/TLG-level overlap against this project's own pretraining corpus
    (data/*.parquet) and genre/period treebank splits -- NOT just the
    exact-string dedup this script does.
Do not evaluate SPhilBERTa / shlm-grc-en on the "eval" split this script
writes without first confirming it has no overlap with THEIR OWN released
training data beyond what's already caught here.

Output: a HuggingFace DatasetDict saved with save_to_disk at --out:
  - "train": deduplicated union of the bowphs-Perseus-Greek rows and Krahn's
    translation_pairs_{a,b}.txt rows, with any row that exact-matches
    (normalized) a sentence in "eval" removed (eval-leak protection).
  - "eval": Krahn et al.'s own translation_pairs_eval.txt, untouched.
Columns: english, non_english, source_language, source -- the same schema as
bowphs/latin-greek-english-parallel. NOTE "source" means two slightly
different things depending on provenance: "perseus" (the original bowphs
corpus tag) for rows from source 1, and "krahn" (a project/pipeline tag, the
most granular label their release gives us) for rows from source 2. Krahn's
own data also draws partly from Perseus/Bible/Josephus, but their released
txt files don't sub-tag by corpus, so we can't split it further than that.

The exact-string dedup/leak-protection here only catches identical sentence
strings. It will NOT catch the same underlying passage sliced into different
sentence boundaries by a different alignment pipeline (bowphs's vs Krahn's
Bertalign run very likely re-split some of the same Perseus passages
differently) -- that requires a work/TLG-level check, not done here.

Usage (submit from the project root):

  python scripts/prepare_parallel_corpus.py \\
      --out data/grc_en_parallel_pairs

  # re-download Krahn's txt files even if already cached locally
  python scripts/prepare_parallel_corpus.py --force-redownload
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

KRAHN_RAW_BASE = "https://raw.githubusercontent.com/kevinkrahn/ancient-greek-datasets/master"
KRAHN_FILES = {
    "train_a": "translation_pairs_a.txt",
    "train_b": "translation_pairs_b.txt",
    "eval": "translation_pairs_eval.txt",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bowphs-dataset", default="bowphs/latin-greek-english-parallel",
                   help="HF dataset id for SPhilBERTa's released parallel training data.")
    p.add_argument("--krahn-cache-dir", default=str(REPO_ROOT / "data" / "krahn_raw"),
                   help="Local cache dir for kevinkrahn/ancient-greek-datasets' raw txt files.")
    p.add_argument("--out", default=str(REPO_ROOT / "data" / "grc_en_parallel_pairs"),
                   help="Where to save_to_disk the combined train/eval DatasetDict.")
    p.add_argument("--force-redownload", action="store_true",
                   help="Re-download Krahn's txt files even if already cached.")
    return p.parse_args()


def download_krahn_file(filename: str, cache_dir: Path, force: bool) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / filename
    if dest.exists() and not force:
        print(f"  (cached) {dest} ({dest.stat().st_size:,} bytes)")
        return dest
    url = f"{KRAHN_RAW_BASE}/{filename}"
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "palimpsest-sentence-transformer-prep"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
        f.write(resp.read())
    print(f"    -> {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def parse_pairs_file(path: Path) -> list[dict]:
    """Each line is 'greek<TAB>english'. Returns rows without a 'source' key
    (the caller tags that, since the same parser serves train and eval)."""
    rows = []
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                skipped += 1
                continue
            grc, eng = parts
            rows.append({"english": eng, "non_english": grc, "source_language": "greek"})
    if skipped:
        print(f"  skipped {skipped} malformed line(s) in {path.name}")
    return rows


def normalize_for_dedup(text: str) -> str:
    return " ".join(text.casefold().split())


def main() -> int:
    args = parse_args()
    from datasets import Dataset, DatasetDict, load_dataset

    out_path = Path(args.out)
    cache_dir = Path(args.krahn_cache_dir)

    print(f"Loading {args.bowphs_dataset} ...")
    bowphs = load_dataset(args.bowphs_dataset, split="train")
    print(f"  {len(bowphs)} total rows")
    bowphs_perseus = bowphs.filter(
        lambda r: r["source_language"] == "greek" and r["source"] == "perseus"
    )
    print(f"  {len(bowphs_perseus)} rows after filtering to "
          f"source_language=='greek' AND source=='perseus'")
    bowphs_rows = [
        {"english": r["english"], "non_english": r["non_english"],
         "source_language": "greek", "source": "perseus"}
        for r in bowphs_perseus
    ]

    print("\nFetching kevinkrahn/ancient-greek-datasets translation pairs ...")
    krahn_train_rows: list[dict] = []
    for key in ("train_a", "train_b"):
        path = download_krahn_file(KRAHN_FILES[key], cache_dir, args.force_redownload)
        rows = parse_pairs_file(path)
        for r in rows:
            r["source"] = "krahn"
        krahn_train_rows.extend(rows)
        print(f"  {KRAHN_FILES[key]}: {len(rows)} pairs")

    eval_path = download_krahn_file(KRAHN_FILES["eval"], cache_dir, args.force_redownload)
    krahn_eval_rows = parse_pairs_file(eval_path)
    for r in krahn_eval_rows:
        r["source"] = "krahn"
    print(f"  {KRAHN_FILES['eval']}: {len(krahn_eval_rows)} pairs "
          f"(Krahn et al.'s own held-out translation-search eval set)")

    train_rows = bowphs_rows + krahn_train_rows

    # bowphs's Perseus rows and Krahn's Perseus-derived rows very likely
    # overlap at the sentence level (same ultimate source texts).
    seen: set[str] = set()
    deduped_train = []
    dup_count = 0
    for r in train_rows:
        key = normalize_for_dedup(r["non_english"])
        if key in seen:
            dup_count += 1
            continue
        seen.add(key)
        deduped_train.append(r)
    print(f"\nDeduplicated train: removed {dup_count} duplicate Greek sentences "
          f"({len(train_rows)} -> {len(deduped_train)})")

    # Eval-leak protection: drop any train row whose Greek text exact-matches
    # a row in Krahn's own held-out eval set, so this script never silently
    # reintroduces their test sentences via the bowphs/Perseus side.
    eval_keys = {normalize_for_dedup(r["non_english"]) for r in krahn_eval_rows}
    before = len(deduped_train)
    final_train = [r for r in deduped_train if normalize_for_dedup(r["non_english"]) not in eval_keys]
    leaked = before - len(final_train)
    if leaked:
        print(f"Removed {leaked} train row(s) that exact-matched a Krahn eval "
              f"sentence (prevented eval leakage)")

    train_ds = Dataset.from_list(final_train)
    eval_ds = Dataset.from_list(krahn_eval_rows)
    dsd = DatasetDict({"train": train_ds, "eval": eval_ds})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dsd.save_to_disk(str(out_path))

    n_perseus = sum(1 for r in final_train if r["source"] == "perseus")
    n_krahn = sum(1 for r in final_train if r["source"] == "krahn")
    print(f"\nSaved DatasetDict -> {out_path}")
    print(f"  train: {len(train_ds)} rows ({n_perseus} perseus/bowphs, {n_krahn} krahn)")
    print(f"  eval:  {len(eval_ds)} rows (all krahn)")
    print("\nReminder: 'eval' here is Krahn et al.'s own held-out set, not yet "
          "verified clean against SPhilBERTa's or shlm-grc-en's OWN training "
          "data, or against this project's pretraining corpus. Do the "
          "work/TLG-level overlap check before using it to score either "
          "external model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
