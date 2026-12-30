# Large Language Models — Final Project

**Muhammet Tan · Student No. 250109003**  
**Lecturer:** Prof. Dr. Metin Zontul  
**Graduate Lecture · 2026–2027 Fall · December 2026**

This project classifies the monetary policy stance of 1,000 English CBRT meeting-summary sentences as **hawkish, dovish, neutral, or irrelevant**. It asks whether actual neighboring sentences, retrieved past sentences, or generated continuations improve a fine-tuned Gemma classifier.

**Submission:** [Seven-page final report, PDF](reports/final_report.pdf) · [Editable Word report](reports/final_report.docx). The PDF cover contains a clickable link to this repository.

## What an instructor can reproduce

| Route | What it does | Needs |
|---|---|---|
| **A. Verify and replay** | Checks the included data and recomputes accuracy, precision, recall, F1, and confusion matrices from saved predictions. | Python 3.12; CPU; no model download |
| **B. Fresh QLoRA training** | Downloads an immutable Gemma snapshot, trains a new adapter, then classifies held-out sentences one at a time. | Hugging Face access; NVIDIA CUDA GPU; full requirements |
| **C. Ollama baseline** | Creates the submitted Modelfile and runs an additional zero-shot Gemma 3 control. | Pinned Ollama; model download; Python CPU requirements |

**The report's fine-tuned scores came from Hugging Face/PEFT, not Ollama.** The Ollama route is clearly labeled as a separate base-model control. A Modelfile that only says `FROM gemma3:4b` does not contain our trained adapter. No scores from one backend are presented as results of another.

Assignment materials: source code in `deneyler/src/`, pinned packages in `requirements.txt`, the root `Modelfile`, random seeds in `config/seeds.json`, raw logs in `deneyler/loglar/`, and the single submission PDF in `reports/`. [Validation status](docs/VALIDATION.md) distinguishes completed checks from commands that still require a model download or GPU.

## 1. Clone the repository

Recommended environment: Linux x86-64, Python **3.12**, and an NVIDIA GPU for training. The original experiments used an RTX 5060 Ti with 16 GB VRAM. On Windows, use WSL2 for the CUDA training commands.

```bash
git clone https://github.com/muhammettan28/llm_lecture.git
cd llm_lecture
```

If necessary on Ubuntu 24.04, install the command-line prerequisites:

```bash
sudo apt update
sudo apt install -y git curl python3.12 python3.12-venv
```

All following commands run from the repository root. No `/home/...` path or existing `tcmb` environment is required.

## 2. Fast CPU verification from a clean clone

```bash
bash scripts/setup_python.sh --replay-only
source .venv/bin/activate
python run.py verify
python -u run.py replay --model both
```

`replay` displays every archived sentence, true label, prediction, and correct/wrong status. To see just the summary tables:

```bash
python run.py replay --model both --quiet
```

Expected **k0 / None / 200 held-out sentences**:

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| Gemma 3 4B | 75.50% | 0.7230 | 0.6332 | 0.6582 | 0.7442 |
| Gemma 3 12B | 77.00% | 0.6866 | 0.6996 | 0.6924 | 0.7713 |

Replay recomputes metrics; **it does not run new model inference**. Outputs go to `outputs/replay/`. True labels are used for scoring only. There are 91 hawkish, 52 dovish, 51 neutral, and 6 irrelevant test sentences. Confusion-matrix rows are true labels; columns are predictions.

To reconstruct source matching and the meeting-grouped folds from included raw files:

```bash
python run.py prepare
```

The rebuilt data go to `outputs/prepared/` and are checked against the archived data. The original inputs are left untouched.

## 3. Install the training/inference packages

Install an NVIDIA driver compatible with the CUDA 13.0 PyTorch wheel and confirm the GPU is visible:

```bash
nvidia-smi
bash scripts/setup_python.sh
source .venv/bin/activate
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

`requirements.txt` pins the direct and transitive research dependencies. `requirements-replay.txt` is the small CPU route. The setup script installs `torch==2.14.1` from the CUDA 13.0 wheel index before installing the remaining requirements. See [the environment notes](docs/REPRODUCIBILITY.md) for the recorded package versions and limitations.

### Download the exact base model

The classifiers are **`google/gemma-3-4b-it`** and **`google/gemma-3-12b-it`**. On Hugging Face, accept the Gemma terms for the requested model, then authenticate locally:

```bash
hf auth login
python scripts/download_models.py --models gemma4b
```

For the larger comparison:

```bash
python scripts/download_models.py --models gemma12b
```

Model revisions are fixed in [`config/models.json`](config/models.json); the loading code also enforces them. For the full study, the other models are `Qwen/Qwen3-8B`, `BAAI/bge-base-en-v1.5`, and `FacebookAI/roberta-large`:

```bash
python scripts/download_models.py --models qwen8b bge roberta
```

Model weights and access tokens are **not committed**. The trained adapters are reproducible by training; there is no missing private adapter-download URL. Original adapters totaled about 30 GB, so this repository includes their training records and predictions, not their weights.

### Train, then evaluate 4B

Close or unload other GPU models you are not using. The project does not stop other people's processes.

```bash
python -u run.py train --model 4b --condition none --fold 0 --seed 0
python -u run.py evaluate --model 4b --condition none --fold 0 --seed 0
```

Training uses 5 epochs, batch size 8, learning rate 0.0002, and LoRA rank 16. The adapter is selected using **validation macro-F1**, never the test score. Newly trained adapters are written to `outputs/training/`; evaluation results go to `outputs/evaluation/`.

A single-sentence prediction after training:

```bash
python -u run.py predict --model 4b --sentence "Inflation expectations have increased."
```

### Run the 12B comparison

```bash
python scripts/download_models.py --models gemma12b
python -u run.py train --model 12b --condition none --fold 0 --seed 0
python -u run.py evaluate --model 12b --condition none --fold 0 --seed 0
```

For actual neighboring context, train and evaluate with `--condition read`. Pass `--previous` and `--following` to `predict`. The original source uses Turkish directory names: `yok=none`, `oku=read`, `getir=retrieve`, `uret=generate`.

## 4. Install Ollama and create the submitted Modelfile

This route is a **separate zero-shot control**, not the source of the fine-tuned scores above.

Pinned Ollama version: **0.35.0**. On Linux, the official installer supports a version variable:

```bash
curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.35.0 sh
ollama --version
```

If the installer has already started a service, use it. Otherwise, start the server in a separate terminal and leave it running:

```bash
ollama serve
```

In the project terminal, with the Python environment active:

```bash
bash scripts/setup_ollama.sh
ollama show --modelfile cbrt-gemma3-baseline
python -u run.py ollama-predict --sentence "Inflation expectations have increased."
```

The setup script downloads **`gemma3:4b`** (about 3.4 GB), verifies its recorded manifest digest, and creates **`cbrt-gemma3-baseline`** from the root [`Modelfile`](Modelfile). It checks the server version, not just the CLI version. The model uses seed 0, temperature 0, top-k 1, and a 2,048-token context.

Start with five held-out sentences, then run the full 200-sentence control if desired:

```bash
python -u run.py ollama-evaluate --limit 5
python -u run.py ollama-evaluate
```

Each run saves raw JSON responses, the server version, model digests, predictions, class metrics, and confusion matrices under `outputs/ollama/`. Invalid answers are retained as errors, not silently converted to a valid class. The script unloads its model when it finishes. You can also unload it manually:

```bash
ollama stop cbrt-gemma3-baseline
```

Official references: [Linux installation](https://docs.ollama.com/linux), [Modelfile instructions](https://docs.ollama.com/modelfile), [chat API](https://docs.ollama.com/api/chat), and [Gemma 3 4B](https://ollama.com/library/gemma3:4b).

## 5. Reproduce the broader experiments

The original code for data matching, folds, retrieval, continuation generation, QLoRA, RoBERTa, stress tests, regime shift, bootstrap analysis, and LLM-label analysis is included under `deneyler/src/`. The prepared contexts are included, so the primary classifier runs do not depend on rerunning an expensive generator first.

Print the full 4B plan (100 training runs; does not start training):

```bash
python scripts/reproduce.py --suite 4b
```

Execute it sequentially:

```bash
python scripts/reproduce.py --suite 4b --execute
```

Suites `12b`, `roberta`, `multi-task`, and `all` are also available. They can take many GPU-hours. [Experiment details and exact seeds](docs/EXPERIMENTS.md) explain which archived results support each report claim. A single k0 score must not be confused with a five-fold, five-seed average.

## Repository layout

```text
README.md                    Instructor-facing installation and commands
requirements*.txt            Pinned Python dependencies
Modelfile                    Reproducible Ollama base-model control
run.py                       English CLI, live progress, automatic logs
config/                      Model revisions, seeds, artifact checksums
project/                     Metric, provenance, and Ollama helpers
scripts/                     Setup, model download, experiment plan, report build
reports/final_report.pdf      The single PDF to upload to the course system
reports/final_report.docx     Editable report
wcb_tcmb/                    Labeled data and 105 raw meeting summaries
deneyler/veri/                Prepared data, fixed folds, cached contexts
deneyler/src/                 Research source code
deneyler/sonuclar/            Original predictions and 255 run summaries
deneyler/loglar/              Original raw experiment logs
deneyler/degerlendirme/       Raw k0 command-line predictions and metrics
tests/                       Portable regression tests
outputs/                     New logs, adapters, and metrics (gitignored)
```


## Logs, seeds, and integrity

Original raw logs are under [`deneyler/loglar/`](deneyler/loglar/); they retain the author's original path strings because they are historical evidence, not executable setup paths. All new `run.py` commands print live and write a timestamped log and an environment/seed/model-revision JSON record to `outputs/logs/`.

[`config/seeds.json`](config/seeds.json) records the grouped split seed, training seeds, bootstrap seed, and Ollama settings. [`config/artifact-manifest.json`](config/artifact-manifest.json) contains SHA-256 checksums for the included data and recorded results.

Run the portable regression tests:

```bash
python -m unittest discover -s tests -v
```

With the full research environment, the original inference tests are also available:

```bash
python -m unittest discover -s deneyler/tests -v
```

## Report and data provenance

To rebuild the report, use a separate environment with `requirements-report.txt`; see [`reports/README.md`](reports/README.md). The resulting PDF contains the public repository link required by the assignment.

WCB labeled data and meeting texts are attributed in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md). The labeled dataset is CC BY-NC-SA 4.0; model weights remain subject to their upstream licenses. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

The repository supports exact metric replay and documented retraining. Fresh GPU training may differ slightly across hardware/software despite fixed seeds. Historical web-interface ChatGPT/Claude labels are archived observations; their analysis can be replayed, but identical future web outputs are not guaranteed. See the validation status in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Publish and submit

After reviewing the local files, publish them from the repository root:

```bash
git add .
git commit -m "Add reproducible Large Language Models final project"
git push -u origin main
```

Make the repository public or grant the lecturer access. Confirm that the PDF's cover link opens the populated repository, then upload **only `reports/final_report.pdf`** to the course management system. The editable Word file remains in the repository.
