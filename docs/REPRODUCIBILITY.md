# Reproducibility guide

## What is reproduced, and how

1. **Exact metric replay:** `python run.py verify` validates the data/results checksums and fold separation. `python run.py replay --quiet` recomputes every reported k0 metric from the archived prediction CSVs. No model, GPU, login, or network is used.
2. **Data reconstruction:** `python run.py prepare` rebuilds sentence matching and grouped splits from the included 105 raw summaries and three labeled WCB partitions. It checks all reconstructed sentence-table columns against the archived table. Rebuilt files go to `outputs/prepared/`.
3. **Fresh trained inference:** install `requirements.txt`, accept the Gemma model terms, download the pinned snapshot, train with `python run.py train`, and evaluate with `python run.py evaluate`. Model weights are downloaded by revision; trained adapters are created locally.
4. **Ollama control:** install Ollama 0.35.0, start the server, run `bash scripts/setup_ollama.sh`, and use `ollama-predict` or `ollama-evaluate`. This is a new zero-shot baseline, not the archived PEFT inference route. Server version and base-model manifest digest are checked.

The small CPU dependency lock has 11 pinned direct/transitive packages. The full Linux research lock has 76 pinned direct/transitive runtime packages. `config/environment-original.json` also records the complete original environment, including optional notebook packages; it is provenance, not an additional installation file.

## Hardware and software

Original research environment: Python 3.12, PyTorch 2.14.1 with CUDA 13.0, transformers 5.18.0, PEFT 0.21.2, bitsandbytes 0.50.2, and RTX 5060 Ti 16 GB. Install the matching NVIDIA driver before using the CUDA route. Do not mix CPU-only torch wheels with the training requirements.

Use Python 3.12 because the pinned wheels and versions were selected for it. The scripts use the active Python executable and resolve paths from the repository location. Absolute `/home/tan/...` strings in raw logs are retained historical evidence, not code dependencies.

Fresh GPU training can differ slightly with GPU architecture, CUDA kernels, and libraries. Fixed seeds and snapshots make the procedure reproducible; they do not promise bitwise-identical floating-point weights on all hardware. The CPU metric replay is the check for the exact published numbers. The original training evaluation sometimes used fp32 non-quantized weights, whereas the later command-line inference kept them in bf16. The report explicitly distinguishes the later 200-sentence scores from the cross-validation tables.

## Model snapshots and licensing

`config/models.json` records immutable commits from the original local model caches. `model_revisions.py` enforces these commits when loading research models. `scripts/download_models.py --dry-run` prints the exact downloads without fetching weights.

Gemma requires accepting its terms on Hugging Face. Authentication is performed with `hf auth login` or an externally set `HF_TOKEN`; never put a token into this repository. The generic Ollama tag is also checked against the exact recorded manifest hash, because tags can change. If the check fails, do not silently update the pin and compare the result with the old run.

The archived data are sufficient to run CPU verification from a clean clone. No private file path or unpublished adapter URL is required. Model weights are deliberately excluded; training recreates adapters using the submitted source code and public, license-gated base models.

## Preserving evidence and new outputs

- Original input data: `wcb_tcmb/`, `deneyler/veri/`.
- Original training/stress results: `deneyler/sonuclar/`.
- Original raw logs: `deneyler/loglar/`.
- Original command-line k0 predictions: `deneyler/degerlendirme/`.
- New outputs: `outputs/`, ignored by Git.
- New `run.py` commands: timestamped `.log` plus `.json` environment/seed/model-lock records under `outputs/logs/`.

The archive includes failed or superseded runs as well as successful runs. Presence of a log is not a success claim; the corresponding `ozet.json` and recorded arguments identify completed results. No transcript has been manufactured for a new backend.

## Rebuilding the context sources

The prepared retrieval and Qwen3 continuation files are included so that classifier retraining can use the same context. Regeneration uses the source models and can be expensive:

```bash
# Rebuild source matching and grouped folds first.
python run.py prepare
# Regenerate historical retrieval into the new prepared-data directory.
CBRT_DATA_DIR=outputs/prepared python -u deneyler/src/getir.py
# Regenerate neutral and directional continuations sequentially.
CBRT_DATA_DIR=outputs/prepared python -u deneyler/src/uret.py --mod devam --model Qwen/Qwen3-8B
CBRT_DATA_DIR=outputs/prepared python -u deneyler/src/uret.py --mod yonlu --model Qwen/Qwen3-8B
CBRT_DATA_DIR=outputs/prepared python -u deneyler/src/ezber.py
```

These commands print live. To retain these optional regeneration logs, use Bash `set -o pipefail` and `2>&1 | tee outputs/<descriptive-run-name>.log`. The main `run.py` routes already record logs automatically.

## Replaying broader analyses

The default source analysis reads the included archived results:

```bash
python -u deneyler/src/analiz.py
python -u deneyler/src/tohum_boot.py
python -u deneyler/src/llm_analiz.py
```

These write/update the derived markdown summaries. If working on newly trained outputs, set `CBRT_RESULTS_DIR=outputs/training` for the analysis modules that use `ortak.SONUC`. The historical LLM-label analysis has its own archive paths and is intended for the included label records.

Stress tests require the matching newly trained adapters for all four conditions:

```bash
CBRT_RESULTS_DIR=outputs/training python -u deneyler/src/stres.py --ayar k0
```

For regime-shift, zero-shot, or the original WCB splits, use the original trainer with its recorded options, for example:

```bash
CBRT_RESULTS_DIR=outputs/training python -u deneyler/src/egit_qlora.py --kosul yok --ayar rejim --model google/gemma-3-4b-it --tohum 0
CBRT_RESULTS_DIR=outputs/training python -u deneyler/src/egit_qlora.py --kosul yok --ayar k0 --model google/gemma-3-4b-it --zero-shot --tohum 0
```

## Historical LLM annotations

`deneyler/insan/llm/` contains the original ChatGPT/Claude text responses and the labeling instructions; `deneyler/insan/gizli/anahtar.csv` is the code-to-sentence mapping, not a credential. Their numerical analysis is reproducible from these records. The web interfaces were external annotators, so reproducing identical future responses is not claimed. Independent human submissions were excluded from validation because they were not independent; those personal workbooks are not needed to reproduce this submission's conclusions.

## Validation status

See `docs/VALIDATION.md` for the checks actually completed for this submission. Do not interpret a dry-run plan, mocked API test, or archived score as a new training/inference run.
