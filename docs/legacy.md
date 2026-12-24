# Older and exploratory code

Nothing here is part of the supported pipeline. It is kept for reference and targeted experiments.

## Notebooks

- [`ctgan_hpo_hepatitis.ipynb`](../notebooks/ctgan_hpo_hepatitis.ipynb) and [`test_hepatitis_data.ipynb`](../notebooks/test_hepatitis_data.ipynb): earlier Hepatitis synthesis, imputation, HPO and evaluation work.
- [`tabpfn_demo.ipynb`](../notebooks/tabpfn_demo.ipynb): TabPFN classification and synthesis. Set `TABPFN_TOKEN` (and optionally `HF_TOKEN`) in `.env` when the API is required.
- [`classification_metrics.py`](../notebooks/classification_metrics.py): interactive guide to classification metrics on an imbalanced target (`uv run marimo edit notebooks/classification_metrics.py`).

## Imputation benchmark

`synthdata-imputation-benchmark` ([`benchmark.py`](../synthdata/imputation/benchmark.py)) is a masked-cell benchmark for RefiDiff settings (`uv sync --extra refidiff`). It has not been validated since its first implementation. Its options (`imputation.benchmark`) are documented in [`synthdata/config.py`](../synthdata/config.py).

## Deleted code

Version 0.8.2 removed the Presidio PII app (`apps/presidio/`, the `presidio` extra), the document-parsing scripts (`scripts/document_pipeline/`) and the ydata-synthetic notebook (`notebooks/ydata-test.py`, the `ydata` extra). None was part of the pipeline, they were no longer maintained, and their old pinned dependencies caused most of the repository's security alerts. The tag `legacy-archive` points at the last commit that has them: run `git checkout legacy-archive -- <path>` (or browse the tag on GitHub), and update the dependencies before running anything.
