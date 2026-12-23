"""``model_cards/<model>.md``: one model card per candidate model of a run.

The layout follows Model Cards (Mitchell et al., FAT* 2019), cut down to what a
synthetic-data release needs: what the model is and how it was built, what it
is for, its primary metrics against the two baselines, fidelity, utility,
privacy and fairness evidence, the output checks it warned on, and caveats. Every value is read from
the run's own outputs, so a card says nothing the report does not, except for the
terms of a differentially private model's guarantee (from its privacy record). The section
headings are those of ``docs/model-card-template.md`` (a unit test keeps the
two in step).
"""

import json
import re
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from synthdata import layout
from synthdata.evaluation import sizes
from synthdata.evaluation.baselines import is_baseline
from synthdata.evaluation.catalog import HOLDOUT_CORRELATION_METRIC, METRIC_TYPES
from synthdata.evaluation.checks import without_error_text
from synthdata.evaluation.primary import BEST_ANCHOR, COPY, MARGINALS, pareto_dims
from synthdata.utils import (
    archive_superseded,
    get_logger,
    split_replicate_name,
    versioned_write,
)

logger = get_logger(__name__)

CARDS_DIRNAME = "model_cards"
#: Section headings, in order (docs/model-card-template.md uses the same).
SECTIONS = (
    "Model details",
    "Intended use",
    "Ranking",
    "Primary metrics",
    "Fidelity",
    "Utility",
    "Privacy",
    "Fairness",
    "Known issues",
    "Caveats",
)

_INTENDED_USE = [
    "- **For**: comparing generators on this dataset, developing and testing analysis code, "
    "and teaching, where rows that look like the real data but are not real patients are enough.",
    "- **Not for**: clinical decisions about any person, estimates that will be reported as "
    "facts about the real population without checking them on the real data, or release "
    "outside the team before a privacy review of this card and the report.",
]

#: The privacy caveat of every model without a formal guarantee, see :func:`_privacy_caveats`.
_NO_GUARANTEE = (
    "- The privacy evidence is a set of attacks that failed or succeeded on this holdout. "
    "It is not a formal guarantee (no differential privacy), and a stronger attack may find "
    "more."
)

_CAVEATS_BEFORE_PRIVACY = [
    "- Scores are relative to this run: anchored scores place the model between "
    "`baseline_marginals` and `baseline_train_copy` on the same holdout, so they move when "
    "the data, the split or the metric set changes.",
]
_CAVEATS_AFTER_PRIVACY = [
    "- Intervals cover seed replicates and holdout resampling only (see report.md, Ranking). "
    "A small holdout leaves wide intervals, so read small gaps between models as ties.",
    "- The synthetic data inherits the real data's biases; the fairness gaps say whether they "
    "are kept, not whether they are acceptable.",
]


def _package_version() -> str:
    try:
        return version("synthdata")
    except PackageNotFoundError:
        return "unknown"


def _fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _base(name) -> str:
    return split_replicate_name(str(name))[0]


def _read(path: Path, **kwargs) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except (ValueError, pd.errors.ParserError) as exc:
        logger.warning("[model cards] could not read %s: %s", path, exc)
        return None


def _model_means(table: pd.DataFrame | None, columns: list) -> pd.DataFrame:
    """Mean of ``columns`` per model, over its replicates (``model`` holds replicate names)."""
    if table is None or "model" not in table.columns:
        return pd.DataFrame(columns=columns)
    present = [c for c in columns if c in table.columns]
    numeric = table[present].apply(pd.to_numeric, errors="coerce")
    return numeric.groupby(table["model"].map(_base)).mean()


def _generation_provenance(manifest_path: Path | None) -> dict:
    if manifest_path is None or not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("[model cards] could not read %s: %s", manifest_path, exc)
        return {}
    runs = [r for r in manifest.get("runs", []) if r.get("stage") == "generation"]
    run = runs[-1] if runs else {}
    return {"config_sha256": run.get("config_sha256"), **(run.get("provenance") or {})}


#: The setting that holds the training length, by backend (synthcity, ARF, and
#: TabPFGen in experiments made before 0.59.0).
_LENGTH_SETTINGS = ("n_iter", "max_iters", "n_sgld_steps")


def _hyperparameters(
    best_params: dict,
    model: str,
    epoch_ranges: dict | None = None,
    final_n_iter: int | None = None,
) -> tuple[str, dict | None]:
    """How the model's settings were chosen, and the tuned settings when there are any.

    The settings are those of the best-params file. One above the model's
    ``epoch_ranges`` top is pointed out, because the fit did not use it.
    ``final_n_iter`` is ``generation.hpo.final_n_iter_override``.
    """
    if not model.endswith("_hpo"):
        return (
            "untuned: library defaults plus the settings in the config, its training "
            "length held to the top of its search range where it has one",
            None,
        )
    base = model.removesuffix("_hpo")
    for framework in best_params.values():
        if isinstance(framework, dict) and base in framework:
            params = framework[base]
            if not params:
                return (
                    "tuned model fitted with the untuned settings: no search trial passed "
                    "the screens, so it repeats the untuned model",
                    None,
                )
            how = "tuned by the hyperparameter search (best trial below)"
            top = (epoch_ranges or {}).get(base, (None, float("inf")))[1]
            for key in _LENGTH_SETTINGS:
                if params.get(key, 0) > top:
                    fitted = final_n_iter if key == "n_iter" and final_n_iter else top
                    how += (
                        f"; its {key} is above the {top} that generation.hpo.epoch_ranges "
                        f"allows, so datasets made since version 0.57.0 were trained for {fitted}"
                    )
            return how, params
    return "tuned; the search result is not in the best-params file", None


def _source(dataset_sizes: pd.DataFrame | None, model: str) -> str:
    """Where the model's datasets came from (``sizes.GENERATED`` when not stated)."""
    if dataset_sizes is None or dataset_sizes.empty:
        return sizes.GENERATED
    own = dataset_sizes[dataset_sizes["model"].map(_base) == model]
    return str(own["source"].iloc[0]) if len(own) else sizes.GENERATED


def _rows_text(dataset_sizes: pd.DataFrame | None, model: str, reference: int) -> str:
    """Rows per replicate: the reference, or what was supplied and what was scored."""
    if dataset_sizes is None or dataset_sizes.empty:
        return str(reference)
    own = dataset_sizes[dataset_sizes["model"].map(_base) == model]
    if own.empty or (own["rows_supplied"] == own["reference_rows"]).all():
        return str(reference)

    def spread(column: str) -> str:
        low, high = int(own[column].min()), int(own[column].max())
        return str(low) if low == high else f"{low} to {high}"

    return (
        f"{spread('rows_supplied')} supplied, {spread('rows_scored')} scored (reference "
        f"{reference}; "
        + "; ".join(sorted({str(n) for n in own["note"] if isinstance(n, str) and n}))
        + ")"
    )


def _details(
    model, cfg, dataset, experiment, summary_row, best_params, provenance, rows, source
) -> list:
    how, params = _hyperparameters(
        best_params,
        model,
        cfg.generation.hpo.epoch_ranges,
        cfg.generation.hpo.final_n_iter_override,
    )
    replicates = summary_row.get("n_replicates") if summary_row is not None else None
    commit = provenance.get("git_commit")
    data = f"the train split of `{dataset.name}`" + (
        f" (version `{dataset.version}`)" if dataset.version else ""
    )
    if source == sizes.EXTERNAL:
        params = None
        lines = [
            "- **Dataset**: made outside this experiment and supplied through "
            "`evaluation.external_datasets` (file and SHA-256 in the experiment's "
            "`manifest.json`). How it was generated and with which settings is not recorded "
            "here.",
            f"- **Replicates**: {_fmt(replicates, 0)}; **synthetic rows per replicate**: {rows}.",
            f"- **Trained on**: stated by whoever supplied it to come from {data}, target "
            f"`{dataset.target_column}`. The pipeline cannot check this: if the file was made "
            "from other rows, or from rows of the holdout, every score below is wrong.",
        ]
        provenance = {}
    elif source == sizes.UNRECORDED:
        lines = [
            f"- **Dataset**: `{model}`, a CSV found in a generation folder that has no "
            "verified `generation_record.json`. The pipeline cannot tell which run or tool wrote it, "
            "nor with which data and settings.",
            f"- **Replicates**: {_fmt(replicates, 0)}; **synthetic rows per replicate**: {rows}.",
            f"- **Trained on**: assumed to be {data}, target `{dataset.target_column}`; "
            "not checked.",
        ]
    else:
        from synthdata.generation.dp_backend import is_dp_model, learned_population_or_failure

        bound = ""
        learned = failure = None
        if is_dp_model(model):
            learned, failure = learned_population_or_failure(cfg, dataset)
        if failure is not None:
            bound = (
                " Whether a limit on the rows used per patient "
                "(`generation.dp.max_rows_per_patient`) changed the class shares could not be "
                "worked out "
                f"({failure}; see the log)."
            )
        if learned is not None and model in learned.models:
            bound = (
                f" At most {learned.max_rows_per_patient} row(s) per patient were used, so "
                "patients with many rows count for less than in the train split"
            )
            if learned.class_share_gap is not None and not learned.few_left_out(
                cfg.disclosure.min_cell_count
            ):
                bound += (
                    ", which moves the share of a target class by up to "
                    f"{100 * learned.class_share_gap:.1f} percentage points"
                )
            bound += "."
        lines = [
            f"- **Generator**: `{model.removesuffix('_hpo')}`; {how}.",
            f"- **Seed replicates**: {_fmt(replicates, 0)} (base seed `{cfg.seed}`); "
            f"**synthetic rows per replicate**: {rows}.",
            f"- **Trained on**: {data}, target `{dataset.target_column}`.{bound}",
        ]
    if experiment is not None:
        lines.append(f"- **Experiment**: `{experiment.id}`.")
    if provenance:
        packages = provenance.get("packages") or {}
        lines.append(
            "- **Provenance**: "
            + ", ".join(
                part
                for part in (
                    f"commit `{commit[:12]}`" if commit else "",
                    "with uncommitted changes" if provenance.get("git_dirty") else "",
                    f"uv.lock sha256 `{str(provenance.get('lockfile_sha256'))[:12]}`"
                    if provenance.get("lockfile_sha256")
                    else "",
                    f"config sha256 `{str(provenance.get('config_sha256'))[:12]}`"
                    if provenance.get("config_sha256")
                    else "",
                    ", ".join(f"{k} {v}" for k, v in sorted(packages.items())),
                )
                if part
            )
            + " (full record in the experiment's `manifest.json`)."
        )
    if params:
        lines += ["", "```json", json.dumps(params, indent=2, sort_keys=True, default=str), "```"]
    return lines


def _ranking(summary_row) -> list:
    if summary_row is None:
        return ["Not in `ranking_summary.csv`."]
    lines = [
        f"- **Rank**: {_fmt(summary_row.get('rank'), 0)}; **overall score** "
        f"{_fmt(summary_row.get('overall_mean'))} (95% interval "
        f"{_fmt(summary_row.get('overall_ci_low'))} to {_fmt(summary_row.get('overall_ci_high'))}).",
    ]
    dims = [
        f"{dim} {_fmt(summary_row.get(f'{dim}_mean'))}"
        for dim in METRIC_TYPES
        if pd.notna(summary_row.get(f"{dim}_mean"))
    ]
    if dims:
        lines.append("- **Type scores**: " + ", ".join(dims) + ".")
    if pd.notna(summary_row.get("diff_vs_best")):
        lines.append(
            f"- **Gap to the best model**: {_fmt(summary_row.get('diff_vs_best'))} (95% interval "
            f"{_fmt(summary_row.get('diff_ci_low'))} to {_fmt(summary_row.get('diff_ci_high'))}); "
            + (
                "tied with the best within noise."
                if str(summary_row.get("tied_with_best")).lower() == "true"
                else "below the best."
            )
        )
    if "pareto_front" in summary_row.index:
        front = ", ".join(
            pareto_dims(d for d in METRIC_TYPES if pd.notna(summary_row.get(f"{d}_mean")))
        )
        on_front = str(summary_row.get("pareto_front")).lower() == "true"
        lines.append(
            f"- **Pareto front ({front})**: "
            + ("yes" if on_front else "no")
            + (
                f" (on the front in {_fmt(summary_row.get('pareto_share'), 2)} of the bootstrap draws)"
                if pd.notna(summary_row.get("pareto_share"))
                else ""
            )
            + "."
        )
    return lines


def _primary(primary: pd.DataFrame | None, model: str) -> list:
    if primary is None or primary.empty:
        return ["No primary metric set in this run (`evaluation.primary_metrics: []`)."]
    rows = primary[primary["model"] == model]
    if rows.empty:
        return ["No primary metric for this model."]
    lines = [
        "Anchored score: 0 at the worse baseline, 1 at the better one, so it is the share of "
        "the gap between them this model covers (it can leave [0, 1]).",
        "",
        "| Metric | Type | Value | 0 at | 1 at | Anchored score |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for (metric, kind), group in rows.groupby(["metric", "type"], sort=False):
        best = BEST_ANCHOR.get(str(kind), COPY)
        worst = MARGINALS if best == COPY else COPY
        lines.append(
            f"| `{metric}` | {kind} | {_fmt(group['raw'].mean())} | "
            f"`{worst}` {_fmt(group['anchor_0'].mean())} | `{best}` {_fmt(group['anchor_1'].mean())} | "
            f"{_fmt(group['anchored'].mean())} |"
        )
    return lines


def _comparison(
    means: pd.DataFrame, model: str, columns: list, labels: dict, header: str = "Metric"
) -> list:
    """Table of ``columns`` for the model and both baselines."""
    present = [c for c in columns if c in means.columns]
    if model not in means.index or not present:
        return []
    names = [model] + [b for b in (MARGINALS, COPY) if b in means.index]
    lines = [
        f"| {header} | " + " | ".join(f"`{n}`" for n in names) + " |",
        "| --- |" + " --- |" * len(names),
    ]
    for column in present:
        lines.append(
            f"| {labels.get(column, f'`{column}`')} | "
            + " | ".join(_fmt(means.loc[n, column]) for n in names)
            + " |"
        )
    return lines


def _fidelity(combined: pd.DataFrame, model: str) -> list:
    # By metric name: a table written before 0.50.0 files both under utility.
    labels = {
        HOLDOUT_CORRELATION_METRIC: "Correlation difference against the holdout (lower is "
        "better; the train copy's value is what two real samples reach by chance)",
        "corr_mat_diff": "Correlation difference against the train split (a copy of train "
        "scores 0)",
    }
    columns = {
        c[2]: c for c in combined.columns if c[2] in labels and c[0] in ("custom", "syntheval")
    }
    table = pd.DataFrame(
        {name: pd.to_numeric(combined[columns[name]], errors="coerce") for name in columns}
    )
    means = table.groupby([_base(str(m)) for m in table.index]).mean()
    lines = _comparison(means, model, [n for n in labels if n in means.columns], labels)
    return lines or ["No correlation difference in this run."]


def _utility(tstr: pd.DataFrame | None, model: str) -> list:
    means = _model_means(tstr, ["tstr_macro_auprc", "tstr_kappa", "tsts_macro_auprc", "tsts_kappa"])
    lines = _comparison(
        means,
        model,
        list(means.columns),
        {
            "tstr_macro_auprc": "TSTR macro AUPRC (train on synthetic, test on real)",
            "tstr_kappa": "TSTR Cohen's kappa",
            "tsts_macro_auprc": "TSTS macro AUPRC (train and test on synthetic)",
            "tsts_kappa": "TSTS Cohen's kappa",
        },
    )
    if not lines:
        return ["No holdout TSTR table in this run."]
    if {"tstr_macro_auprc", "tsts_macro_auprc"} <= set(means.columns):
        gap = means.loc[model, "tsts_macro_auprc"] - means.loc[model, "tstr_macro_auprc"]
        lines += [
            "",
            f"TSTS minus TSTR macro AUPRC: {_fmt(gap)}. A large positive gap means the "
            "synthetic data holds patterns the real data does not, so a model trained on it "
            "looks better on synthetic data than it is on real patients.",
        ]
    return lines


def _privacy(attacks: pd.DataFrame | None, model: str) -> list:
    if attacks is None or attacks.empty:
        return ["No Anonymeter attack in this run."]
    attacks = attacks.assign(
        name=attacks["attack"].astype(str)
        + attacks.get("secret", pd.Series("", index=attacks.index))
        .fillna("")
        .map(lambda s: f" ({s})" if str(s) else "")
    )
    wide = (
        attacks.assign(model=attacks["model"].map(_base))
        .groupby(["model", "name"])["risk"]
        .mean()
        .unstack("name")
    )
    lines = _comparison(wide, model, sorted(wide.columns), {}, header="Attack")
    if not lines:
        return ["No Anonymeter attack for this model."]
    return [
        "Anonymeter risk per attack (0 = the attacker does no better than on unseen "
        "patients), mean over replicates; intervals in `privacy_attacks.csv`. The "
        "`inference_full_record` attacker knows every column but the one in brackets, a "
        "worst case.",
        "",
        *lines,
    ]


def _fairness(gaps: pd.DataFrame | None, model: str) -> list:
    columns = [
        "demographic_parity_gap_error",
        "equalized_odds_gap_error",
        "equal_opportunity_gap_error",
        "holdout_balanced_accuracy",
    ]
    lines = _comparison(_model_means(gaps, columns), model, columns, {})
    if not lines:
        return ["No holdout fairness gaps in this run."]
    return [
        "Gap errors: how far the protected-group gaps of a classifier trained on synthetic "
        "data are from those of one trained on real data (0 = the real data's gaps kept).",
        "",
        *lines,
    ]


def _issues(checks: pd.DataFrame | None, combined: pd.DataFrame, model: str, how: str) -> list:
    issues = []
    if "untuned settings" in how:
        issues.append("The search found no trial passing the screens (see Model details).")
    if checks is not None and not checks.empty:
        own = checks[(checks["model"].map(_base) == model) & (checks["status"] == "warn")]
        for row in own.itertuples():
            issues.append(
                f"Check `{row.check}` on `{row.model}`: {_fmt(row.value)} (limit "
                f"{_fmt(row.limit)})"
                + (f"; {row.detail}" if pd.notna(row.detail) and row.detail else "")
                + "."
            )
    raw = combined[
        [c for c in combined.columns if c[0] not in ("__all__", "legacy") and c[2] != "rank"]
    ]
    rows = raw[[_base(n) == model for n in raw.index]]
    missing = sorted({c[2] for c in rows.columns[rows.isna().any() & raw.notna().any()]})
    if missing:
        issues.append(
            f"{len(missing)} metric(s) missing for at least one replicate (failed or skipped): "
            + ", ".join(f"`{m}`" for m in missing[:10])
            + (" ..." if len(missing) > 10 else "")
            + "."
        )
    if not issues:
        return ["None found: every output check passed and every metric was computed."]
    return [f"- {issue}" for issue in issues]


def _privacy_records(generation_dir: Path, names) -> dict:
    """``{dataset: its released/<dataset>_privacy.json}`` for the DP models among ``names``.

    Every released set of these models counts, also a replicate that was not
    evaluated: it spends its epsilon all the same (``released/`` holds the
    sets of the latest run only). None for a record that is missing or
    unreadable.
    """
    from synthdata.generation.dp_backend import is_dp_model
    from synthdata.generation.pipeline import PRIVACY_RECORD_SUFFIX

    released = layout.released_dir(generation_dir)
    evaluated = {str(name) for name in names if is_dp_model(_base(name))}
    models = {_base(name) for name in evaluated}
    files = {path.name.removesuffix(PRIVACY_RECORD_SUFFIX) for path in released.glob("*.json")}
    files |= {path.stem for path in released.glob("*.csv")}
    records = {}
    for name in sorted(evaluated | {file for file in files if _base(file) in models}):
        path = released / f"{name}{PRIVACY_RECORD_SUFFIX}"
        records[name] = None
        try:
            records[name] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("[model cards] could not read %s: %s", path, exc)
    return records


def _generated_n_samples(cfg, generation_dir: Path) -> int | None:
    """``generation.n_samples`` the sets were made with; the config may have been edited since."""
    from synthdata.generation.record import read_record

    try:
        record = read_record(generation_dir) or {}
    except (OSError, ValueError) as exc:
        logger.warning("[model cards] could not read the generation record: %s", exc)
        record = {}
    return (record.get("settings") or {}).get("n_samples", cfg.generation.n_samples)


def _stated_guarantee(record) -> dict | None:
    """The fields of a privacy record a card states; None when any is missing or malformed."""
    try:
        stated = {
            "epsilon": float(record["epsilon"]),
            "delta": float(record["delta"]),
            "unit": str(record["privacy_unit"]),
            "max_rows": int(record["max_rows_per_unit"]),
            "holds": record["end_to_end_guarantee"],
            "caveats": [str(c) for c in record["caveats"]],
        }
    except (KeyError, TypeError, ValueError):
        return None
    valid = (
        isinstance(stated["holds"], bool)
        and stated["unit"] in ("patient", "row")
        and np.isfinite(stated["epsilon"])
        and np.isfinite(stated["delta"])
    )
    return stated if valid else None


def _budget(record: dict) -> str:
    """The guarantee's terms: epsilon, delta, what one unit is, and how many rows it may hold."""
    unit = f"per patient, from at most {record['max_rows']} row(s) of each patient"
    if record["unit"] == "row":
        unit = "per row, not per patient: a patient with several rows is protected less"
    return f"epsilon {record['epsilon']:g}, delta {record['delta']:g}, {unit}"


def _privacy_caveats(
    model: str, names: list, records: dict, source: str, scored_size_is_real: bool
) -> list:
    """What the card may say about a formal privacy guarantee.

    Only a differentially private model of this experiment can have one, and
    only as the privacy records of its released files state it. Anything
    missing or unreadable means that no guarantee is claimed.
    """
    from synthdata.generation.dp_backend import is_dp_model

    if not is_dp_model(model):
        return [_NO_GUARANTEE]
    title = "- **Differential privacy**: "
    attacks = (
        "- The attack results above are empirical: attacks on the copy scored here that failed or "
        "succeeded on this holdout. A stronger attack may find more."
    )
    if source != sizes.GENERATED:
        return [
            f"{title}no guarantee can be confirmed, because this experiment has no verified record "
            "of how the dataset was made.",
            attacks,
        ]
    stated = {name: _stated_guarantee(records.get(name)) for name in names}
    unknown = [f"`released/{n}_privacy.json`" for n, record in stated.items() if record is None]
    known = [record for record in stated.values() if record is not None]
    broken = [record for record in known if not record["holds"]]
    lines = []
    if unknown:
        lines.append(
            f"{title}no guarantee can be confirmed, because the privacy record is missing or "
            f"unreadable: {', '.join(unknown)}."
        )
    if broken:
        reasons = list(dict.fromkeys(c for record in broken for c in record["caveats"]))
        lines.append(
            f"{title}the end-to-end guarantee does **not** hold for this model's released files, "
            f"although the mechanism ran at {'; or '.join(dict.fromkeys(map(_budget, broken)))}. "
            + " ".join(reasons or ["The privacy record gives no reason."])
        )
    if lines or not known:
        return [*lines, attacks]

    epsilon, delta = (sum(record[key] for record in known) for key in ("epsilon", "delta"))
    spent = (
        f" This model has {len(known)} released files: releasing all {len(known)} spends "
        f"epsilon {epsilon:g}, delta {delta:g}."
        if len(known) > 1
        else ""
    )
    real_size = ", whose row count is the real one" if scored_size_is_real else ""
    return [
        f"{title}this model's released files have a formal guarantee, each with "
        f"{'; or '.join(dict.fromkeys(map(_budget, known)))} (`released/<name>_privacy.json`). It covers the "
        f"files in `released/`, not the scored copy in `generation/`{real_size}. The figures on this card are "
        "computed from real rows without noise, so the guarantee does not cover them, nor a choice "
        "of model or replicate made from them.",
        "- Epsilons and deltas add up over every released file, of this model and of every other "
        f"differentially private model fitted on the same patients.{spent}",
        f"{attacks} They are not part of the guarantee.",
    ]


def build_model_card(
    model: str,
    cfg,
    dataset,
    combined: pd.DataFrame,
    tables: dict,
    experiment=None,
    report_link: str = "../report.md",
) -> str:
    """The Markdown card of one candidate model; ``tables`` holds the run's outputs.

    ``report_link`` is the report's path relative to the folder the card is written to.
    """
    summary = tables.get("ranking_summary")
    summary_row = summary.loc[model] if summary is not None and model in summary.index else None
    how, _ = _hyperparameters(tables.get("best_params", {}), model)
    reference = cfg.generation.rows_for(len(dataset.train_df))
    rows = _rows_text(tables.get("dataset_sizes"), model, reference)
    source = _source(tables.get("dataset_sizes"), model)
    privacy_records = tables.get("privacy_records") or {}
    body = {
        "Model details": _details(
            model,
            cfg,
            dataset,
            experiment,
            summary_row,
            tables.get("best_params", {}),
            tables.get("provenance", {}),
            rows,
            source,
        ),
        "Intended use": _INTENDED_USE,
        "Ranking": _ranking(summary_row),
        "Primary metrics": _primary(tables.get("primary"), model),
        "Fidelity": _fidelity(combined, model),
        "Utility": _utility(tables.get("tstr"), model),
        "Privacy": _privacy(tables.get("attacks"), model),
        "Fairness": _fairness(tables.get("fairness_gaps"), model),
        "Known issues": _issues(tables.get("checks"), combined, model, how),
        "Caveats": [
            *_CAVEATS_BEFORE_PRIVACY,
            *_privacy_caveats(
                model,
                sorted({str(n) for n in [*combined.index, *privacy_records] if _base(n) == model}),
                privacy_records,
                source,
                scored_size_is_real=tables.get("n_samples", cfg.generation.n_samples) is None,
            ),
            *_CAVEATS_AFTER_PRIVACY,
        ],
    }
    lines = [
        f"# Model card: `{model}`",
        "",
        f"Written by synthdata {_package_version()} on "
        f"{datetime.now(UTC).strftime('%Y-%m-%d')}, from this run's outputs. "
        f"The evidence behind every number is in [report.md]({report_link}).",
    ]
    for heading in SECTIONS:
        lines += ["", f"## {heading}", "", *body[heading]]
    return "\n".join(lines) + "\n"


#: Why a report or card went to ``superseded/``: it was written again and came out different.
_REWRITTEN = "written again from the same evaluation tables with other content"


def _undated(card: str) -> str:
    """``card`` without the day in its "Written by synthdata <version> on <day>" line."""
    return re.sub(r"(Written by synthdata \S+ on )\d{4}-\d{2}-\d{2}", r"\1", card, count=1)


def write_model_cards(
    cfg,
    dataset,
    combined: pd.DataFrame,
    evaluation_dir: Path,
    generation_dir: Path,
    manifest_path: Path | None = None,
    experiment=None,
    report_path: Path | None = None,
) -> list[Path]:
    """Write ``model_cards/<model>.md`` for every candidate model; returns the paths.

    ``report_path`` is the report the cards point to (default: the one of
    ``evaluation_dir``, see :func:`synthdata.layout.report_path`).
    """
    from synthdata.generation.hpo import default_best_params_path
    from synthdata.utils import load_json

    evaluation_dir = Path(evaluation_dir)
    summary = _read(evaluation_dir / "ranking_summary.csv", index_col=0)
    best_path = cfg.generation.hpo.best_params_path or default_best_params_path(generation_dir)
    tables = {
        "ranking_summary": summary,
        "primary": _read(evaluation_dir / "primary_metrics.csv"),
        "tstr": _read(evaluation_dir / "tstr_holdout.csv"),
        "attacks": _read(evaluation_dir / "privacy_attacks.csv"),
        "fairness_gaps": _read(evaluation_dir / "fairness_gaps.csv"),
        "checks": without_error_text(_read(evaluation_dir / "checks.csv")),
        "dataset_sizes": _read(evaluation_dir / sizes.SIZES_FILENAME),
        "best_params": load_json(Path(best_path), default={}),
        "provenance": _generation_provenance(manifest_path),
        "privacy_records": _privacy_records(generation_dir, combined.index),
        "n_samples": _generated_n_samples(cfg, generation_dir),
    }
    models = sorted({_base(m) for m in combined.index if not is_baseline(_base(m))})
    folder = evaluation_dir / CARDS_DIRNAME
    folder.mkdir(parents=True, exist_ok=True)
    report_link = layout.link_target(report_path or layout.report_path(evaluation_dir), folder)
    paths = []
    for model in models:
        path = folder / f"{model}.md"
        # Redrawing the report (synthdata-plot) writes the cards again: one that
        # comes out different from the one on disk does not overwrite it.
        card = build_model_card(model, cfg, dataset, combined, tables, experiment, report_link)
        paths.append(path)
        # The same card but for the day it was written is the same card: it
        # keeps the date of the run that first wrote it.
        if path.exists() and _undated(path.read_text()) == _undated(card):
            continue
        with versioned_write(path, evaluation_dir, _REWRITTEN) as draft:
            draft.write_text(card)
    # A card describes this evaluation: one left for a model that is no longer
    # ranked would show scores this run does not stand behind. It is evidence
    # of that earlier evaluation, so it is archived, not deleted.
    archive_superseded(
        sorted(set(folder.glob("*.md")) - set(paths)),
        evaluation_dir,
        "the model is not ranked in this evaluation",
    )
    logger.info("[model cards] wrote %d model cards to %s", len(paths), folder)
    return paths
