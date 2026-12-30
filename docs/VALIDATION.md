# Submission validation

Checked on **27 December 2026**. These are packaging and reproducibility checks, not additional model-training results.

The report was updated on **30 December 2026** to include explicit Ollama installation, pull/create/run, and 5/200-sentence test commands on content page 3 (PDF page 4). The updated PDF still has seven pages; its links, command extraction, shell syntax, footnotes, and unchanged result tables were checked. No new Ollama model download or inference was performed for this document edit.

| Check | Observed result | Evidence |
|---|---|---|
| CPU environment | Python 3.12 virtual environment; pinned replay packages installed; `pip check` passed | `logs/verification/cpu-freeze.log`, `cpu-packages.log` |
| Archive integrity | All 936 included archived files match their SHA-256 records | `logs/verification/verify.log` |
| Fold separation | Training, validation, and test meetings are pairwise disjoint in all five grouped folds | `logs/verification/verify.log` |
| Data reconstruction | Matching, context, labels, and split columns rebuilt from raw inputs match the archived sentence table | `logs/verification/prepare.log` |
| Exact metric replay | 4B: 151/200 correct, macro-F1 0.6582402410; 12B: 154/200 correct, macro-F1 0.6923594681 | `logs/verification/replay.log` |
| Portable regression tests | 9 tests passed, including invalid-answer handling and mocked Ollama request construction | `logs/verification/portable-tests.log` |
| Original inference tests | 5 tests passed in the original research environment; no new GPU model loaded | `logs/verification/original-tests.log` |
| Experiment plan | All 230 sequential primary repeated-CV jobs generated; execution disabled | `logs/verification/training-plan.log` |
| 12B command routing | Read/k1/seed2 dry-run generates the expected trainer arguments | `logs/verification/training-dry-run.log` |
| Model download plan | All five immutable model snapshots resolve in the downloader plan; no weights downloaded | `logs/verification/model-download-plan.log` |
| Setup shell syntax | Both setup scripts passed `bash -n` | `logs/verification/shell-syntax.log` |
| Report | 7 pages; native cover hyperlink points to the repository; eight native footnotes; all pages rendered and visually reviewed | `logs/verification/report.json` |

The final repository export is also checked through a temporary local Git commit and clean clone. That temporary commit is validation infrastructure, not a submission commit or publication to GitHub. The clean-clone transcript is `logs/verification/clean-clone.log`.

## Checks not claimed

- No fresh multi-epoch GPU training or full 76-package CUDA environment installation was performed during packaging. The original environment and actual experiment records are retained; the new CLI was checked through dry runs and regression tests.
- No new `gemma3:4b` Ollama inference score is claimed. The base model was not installed on the packaging machine. Its official registry manifest and the requested runtime version are pinned; API-boundary tests use mocks. Run the documented setup and evaluation commands to produce genuine new Ollama responses.
- No upload, repository visibility change, commit, or push to the user's GitHub repository is included in these checks. The PDF's repository link must be accessible to the lecturer when submitted.
- Exact future ChatGPT/Claude web-interface outputs and bitwise-identical GPU retraining are not guaranteed.

Original study logs under `deneyler/loglar/` are separate from these packaging checks. Their historical paths and failed runs are preserved without rewriting the evidence.
