#!/usr/bin/env bash
# =============================================================================
# Greek sentence encoder (SBERT) against a frozen English teacher.
# See sbert/train.py for the two arms (mse = distillation, mnrl = frozen-target
# contrastive).
#
# 1. Once per teacher: precompute teacher embeddings + the dev split
#      RUN_NAME=sbert-prep STAGE=precompute sbatch slurm/sbert.sh
#      RUN_NAME=sbert-prep STAGE=precompute TEACHER=<hf-id> sbatch slurm/sbert.sh
#    Matryoshka teachers can be cut to fewer dims; pass the same TRUNCATE_DIM to training:
#      RUN_NAME=sbert-prep STAGE=precompute TEACHER=Qwen/Qwen3-Embedding-8B TRUNCATE_DIM=1024 sbatch slurm/sbert.sh
#
# 2. One job per (base, loss) cell of the grid:
#      for b in pnadel/palimpsestBERT pnadel/palimpsest-modernbert pnadel/palimpsest-greberta-continuation; do
#        for l in mse mnrl; do
#          RUN_NAME=sbert-$(basename $b)-$l BASE=$b LOSS=$l sbatch slurm/sbert.sh
#        done
#      done
#    Extra train.py flags go in SBERT_ARGS, e.g. SBERT_ARGS="--false-neg-threshold 0.95"
#    or SBERT_ARGS="--extra-negatives 65536" or SBERT_ARGS="--scale 10 --distill-weight 1".
#
# 3. Score the external baselines (SPhilBERTa, shlm-grc-en) on the same eval set:
#      RUN_NAME=sbert-baselines STAGE=baselines sbatch slurm/sbert.sh
#
# 4. Krahn's STS (Greek-Greek) + English->Greek semantic retrieval (sbert/evaluate_krahn.py).
#    MODELS = comma list of trained model dirs (.../final) and/or "sphilberta"; shlm-grc-en is
#    run separately in its pinned env unless SHLM=0:
#      RUN_NAME=sbert-krahn STAGE=krahn MODELS=runs/sbert-palimpsestBERT-mnrl/sbert/palimpsestBERT-mnrl-all-mpnet-base-v2/final,sphilberta sbatch slurm/sbert.sh
#    Models trained before train.py saved final/teacher.json: copy the teacher.json from their
#    data/grc_en_parallel_pairs__<teacher> dir into final/.
#
# Single GPU on purpose: the MNRL arm's in-batch negatives are per-process.
# Submit from the project root so logs land in logs/.
# =============================================================================
#SBATCH -J GreekSBERT
#SBATCH -p gpu
#SBATCH --gres=gpu:h200:1
#SBATCH -n 16
#SBATCH --mem=64g
#SBATCH --time=02-00:00:00
#SBATCH --output=logs/GreekSBERT.%j.%N.out
#SBATCH --error=logs/GreekSBERT.%j.%N.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=peter.nadel@tufts.edu

set -euo pipefail

source "slurm/env.sh"

STAGE="${STAGE:-train}"
TEACHER="${TEACHER:-sentence-transformers/all-mpnet-base-v2}"
TRUNC_ARGS="${TRUNCATE_DIM:+--truncate-dim $TRUNCATE_DIM}"  # word-split on use, like SBERT_ARGS

echo "Host    : $(hostname) (SLURMD_NODENAME=${SLURMD_NODENAME:-n/a})"
echo "Job     : ${SLURM_JOB_ID:-<not under SLURM; running interactively>}"
echo "Run name: $RUN_NAME"
echo "Stage   : $STAGE"
echo "Teacher : $TEACHER${TRUNCATE_DIM:+ (truncated to $TRUNCATE_DIM)}"

load_env wsd   # root uv project (sentence-transformers is a root dependency)

case "$STAGE" in
  precompute)
    stage "SBERT teacher precompute ($TEACHER)"
    # shellcheck disable=SC2086
    py_run wsd "$PROJECT_ROOT" python sbert/precompute_teacher.py --teacher "$TEACHER" $TRUNC_ARGS
    stage_done "teacher embeddings"
    ;;
  train)
    : "${BASE:?BASE must be set (HF id of the Greek base model)}" "${LOSS:?LOSS must be mse or mnrl}"
    echo "Base    : $BASE"
    echo "Loss    : $LOSS"
    stage "SBERT train ($BASE, $LOSS)"
    # shellcheck disable=SC2086  # TRUNC_ARGS and SBERT_ARGS are intentionally word-split
    py_run wsd "$PROJECT_ROOT" python sbert/train.py --base "$BASE" --loss "$LOSS" --teacher "$TEACHER" $TRUNC_ARGS ${SBERT_ARGS:-}
    stage_done "SBERT -> $RUN_DIR/sbert"
    ;;
  baselines)
    stage "SBERT baselines: SPhilBERTa"
    py_run wsd "$PROJECT_ROOT" python sbert/evaluate_baselines.py --models sphilberta --teacher "$TEACHER"
    stage_done "SPhilBERTa"
    # shlm-grc-en's custom code was written for transformers 4.x, so it runs in a throwaway
    # env pinned to the version it was saved with, not in the root project (transformers 5).
    stage "SBERT baselines: shlm-grc-en (transformers==4.46.1)"
    (cd "$PROJECT_ROOT" && uv run --isolated --no-project -p 3.13 \
        --with "transformers==4.46.1" --with torch --with datasets --with scipy \
        python sbert/evaluate_baselines.py --models shlm-grc-en --teacher "$TEACHER")
    stage_done "shlm-grc-en"
    ;;
  krahn)
    : "${MODELS:?MODELS must be set: comma list of trained model dirs and/or sphilberta}"
    stage "Krahn STS + semantic retrieval: $MODELS"
    # shellcheck disable=SC2086
    py_run wsd "$PROJECT_ROOT" python sbert/evaluate_krahn.py --models "$MODELS" ${SBERT_ARGS:-}
    stage_done "Krahn eval"
    if [[ "${SHLM:-1}" == 1 ]]; then
      stage "Krahn STS + semantic retrieval: shlm-grc-en (transformers==4.46.1)"
      (cd "$PROJECT_ROOT" && uv run --isolated --no-project -p 3.13 \
          --with "transformers==4.46.1" --with torch --with datasets --with scipy \
          python sbert/evaluate_krahn.py --models shlm-grc-en)
      stage_done "shlm-grc-en"
    fi
    ;;
  *) echo "STAGE must be precompute, train, baselines or krahn, got '$STAGE'" >&2; exit 1 ;;
esac
