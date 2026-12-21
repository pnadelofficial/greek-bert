# Results table

Auto-maintained by `scripts/runs.py::record_result`.
One row per (run, stage, model, metric, split, seed). Re-running a stage updates its row.

| run | stage | model | metric | value | split | seed | config_hash | git_sha | updated |
|---|---|---|---|---|---|---|---|---|---|
| sbert-palimpsest-greberta-continuation-mse | sbert | palimpsest-greberta-continuation-mse-all-mpnet-base-v2 | grc2en_top1 | 0 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:11:25Z |
| sbert-palimpsest-greberta-continuation-mse | sbert | palimpsest-greberta-continuation-mse-all-mpnet-base-v2 | en2grc_top1 | 0.00113982 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:11:25Z |
| sbert-palimpsest-greberta-continuation-mse | sbert | palimpsest-greberta-continuation-mse-all-mpnet-base-v2 | mrr_mean | 0.00388771 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:11:25Z |
| sbert-palimpsest-greberta-continuation-mse | sbert | palimpsest-greberta-continuation-mse-all-mpnet-base-v2 | hit5_mean | 0.00294453 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:11:25Z |
| sbert-palimpsest-greberta-continuation-mse | sbert | palimpsest-greberta-continuation-mse-all-mpnet-base-v2 | grc_proxy_spearman | 0.119155 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:11:25Z |
| sbert-palimpsest-modernbert-mnrl | sbert | palimpsest-modernbert-mnrl-all-mpnet-base-v2 | top1_mean | 0.856953 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:20:57Z |
| sbert-palimpsest-modernbert-mnrl | sbert | palimpsest-modernbert-mnrl-all-mpnet-base-v2 | grc2en_top1 | 0.834157 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:20:57Z |
| sbert-palimpsest-modernbert-mnrl | sbert | palimpsest-modernbert-mnrl-all-mpnet-base-v2 | en2grc_top1 | 0.879749 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:20:57Z |
| sbert-palimpsest-modernbert-mnrl | sbert | palimpsest-modernbert-mnrl-all-mpnet-base-v2 | mrr_mean | 0.895277 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:20:57Z |
| sbert-palimpsest-modernbert-mnrl | sbert | palimpsest-modernbert-mnrl-all-mpnet-base-v2 | hit5_mean | 0.940919 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:20:57Z |
| sbert-palimpsest-modernbert-mnrl | sbert | palimpsest-modernbert-mnrl-all-mpnet-base-v2 | grc_proxy_spearman | 0.437898 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:20:57Z |
| sbert-palimpsest-modernbert-mse | sbert | palimpsest-modernbert-mse-all-mpnet-base-v2 | top1_mean | 0.00294453 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:21:20Z |
| sbert-palimpsest-modernbert-mse | sbert | palimpsest-modernbert-mse-all-mpnet-base-v2 | grc2en_top1 | 0.000949848 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:21:20Z |
| sbert-palimpsest-modernbert-mse | sbert | palimpsest-modernbert-mse-all-mpnet-base-v2 | en2grc_top1 | 0.00493921 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:21:20Z |
| sbert-palimpsest-modernbert-mse | sbert | palimpsest-modernbert-mse-all-mpnet-base-v2 | mrr_mean | 0.0119385 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:21:20Z |
| sbert-palimpsest-modernbert-mse | sbert | palimpsest-modernbert-mse-all-mpnet-base-v2 | hit5_mean | 0.0140578 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:21:20Z |
| sbert-palimpsest-modernbert-mse | sbert | palimpsest-modernbert-mse-all-mpnet-base-v2 | grc_proxy_spearman | 0.312237 | krahn-eval | 42 |  | 0534e81-dirty | 2026-12-17T15:21:20Z |
