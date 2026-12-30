# Data provenance and attribution

## WCB labeled CBRT sentences

- Dataset: [gtfintechlab/central_bank_republic_of_turkey](https://huggingface.co/datasets/gtfintechlab/central_bank_republic_of_turkey).
- Paper: Shah et al., *Words That Unite The World: A Unified Framework for Deciphering Central Bank Communications Globally*, NeurIPS 2025 Datasets and Benchmarks, [arXiv:2505.17048](https://arxiv.org/abs/2505.17048).
- The included dataset card records **CC BY-NC-SA 4.0**. See `wcb_tcmb/etiketli/huggingface_dataset_card.md` and the [license](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- Three released splits, seeds 5768, 78516, and 944601, redistribute the same 1,000 sentences into train/validation/test partitions of 700/150/150.
- Original columns include sentence, stance, time, certainty, year, and original sentence index.

## Raw meeting summaries

Source: [gtfintechlab/WorldCentralBanks](https://github.com/gtfintechlab/WorldCentralBanks), `cleaned_data/central_bank_republic_of_turkey`. The original English summaries are attributable to the Central Bank of the Republic of Türkiye. The project archive was downloaded on 1 December 2026. Spaces in filenames were replaced with underscores.

Only the source files needed to reconstruct this experiment are included: 105 text summaries and the three labeled dataset partitions. The 228-page paper PDF and unrelated downloaded literature are omitted.

## Transformations performed here

The source code lowercases/normalizes text for matching, splits raw summaries into sentences, recovers neighbors, assigns each labeled sentence to a meeting, creates grouped CV roles, computes retrieval context, and generates optional Qwen3 continuations. Where a sentence occurs in several meetings, the first match in the label year is used. Seven sentences require approximate matching because dates were removed in the labeled release.

These changes are documented in `deneyler/src/veri_hazirla.py` and `bolunme.py`. Derived dataset artifacts retain the same noncommercial/share-alike terms as the labeled source. The prepared files and archived predictions are identified by SHA-256 in `config/artifact-manifest.json`.

## Other materials

The ChatGPT/Claude annotation records are historical project outputs, not independent human annotations. The cover emblem comes from Sivas University of Science and Technology; the original artwork URL is retained in the report image's alternative description. No university endorsement is implied.
