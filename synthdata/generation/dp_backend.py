"""AIM and MST, the differentially private generators, run in their own environment.

The mechanisms are the OpenDP Library's ``dp.mbi.AIM`` and ``dp.mbi.MST``
(``opendp.extras.mbi``), run by ``envs/opendp/run_opendp.py`` (plumbing in
:mod:`synthdata.generation.sidecar`). OpenDP makes every private measurement,
scales the noise to the number of rows a patient may hold and keeps the
budget's accounts. This module only prepares what it reads and turns what it
returns into the pipeline's frames:

1. The model frame is the train split *before imputation*, with the columns
   the pipeline derived from it taken out (the ``__missing`` flags) and the
   columns it set aside put back (those that keep only their flag), so every
   original column is modelled once, with "missing" as one of its levels.
2. Under ``privacy_unit: patient`` at most ``max_rows_per_patient`` rows of a
   patient are kept, drawn at random by a rule that reads only that patient's
   rows, so two tables that differ in one patient differ in at most that many
   rows.
3. Rows become integer codes over the public domain
   (:mod:`synthdata.generation.dp_domain`), one row at a time.
4. The runner fits the mechanism once and draws two samples from the fitted
   model: the *release* (as many rows as the model's own noisy estimate of
   the row count) and the *scored* set (as many rows as every other model's,
   so the evaluation compares like with like).
5. OpenDP gives every column a cell for "missing", also a column the schema
   declares complete, and noise can put a few rows there. Such a cell is
   redrawn from the same sample's values of that column.
6. Codes are decoded. The release keeps the missing values of the columns
   that may hold them. The scored set gets the pipeline's missing flags,
   computed from its own missing cells, and each missing cell is then filled
   with a random value of the same synthetic column, because the metrics
   need complete rows.

Steps 3 to 6 read nothing but the mechanism's output and the public domain,
so the release is covered by the mechanism's guarantee (post-processing). The
scored set is too, except for its row count, which is the real train row
count; it is an evaluation input and is not released.
"""

import dataclasses
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from synthdata.config import Config, GenerationConfig
from synthdata.data import Dataset, file_fingerprint
from synthdata.generation import dp_domain, sidecar
from synthdata.generation.generator import PATH_KEYS, Generator, RunContext, SidecarEnv
from synthdata.utils import get_logger

logger = get_logger(__name__)

RUNNER = "run_opendp.py"
#: Written by the runner next to its output: what the mechanism did.
REPORT_FILENAME = "report.json"
#: Column of the runner's output that tells the two samples apart.
SET_COLUMN = "__set"
RELEASE, SCORED = 0, 1


def model_frame(dataset: Dataset) -> pd.DataFrame:
    """The train rows as the mechanisms model them: every original column, no derived flag."""
    flags = list(dataset.missing_indicator_columns) + list(dataset.missing_block_columns)
    frame = dataset.train_df.drop(columns=[c for c in flags if c in dataset.train_df.columns])
    set_aside = dataset.indicator_only_values
    if not set_aside.empty and len(set_aside.columns):
        frame = pd.concat([frame, set_aside.loc[frame.index]], axis=1)
    return frame


def bound_contributions(
    frame: pd.DataFrame, patient_ids: pd.Series | None, max_rows: int, seed: int
) -> pd.DataFrame:
    """At most ``max_rows`` rows per patient, chosen at random within each patient.

    Every row gets a number that depends only on the seed, its patient's
    identifier and its place among that patient's rows (a keyed hash), and a
    patient keeps its ``max_rows`` rows with the smallest ones. Which of a
    patient's rows are kept therefore depends on that patient alone: adding
    or removing a patient changes at most ``max_rows`` rows of the result and
    no other patient's rows, which is what the mechanism's noise is scaled
    to. (One random draw per row of the frame would not do: taking a patient
    out would shift every later row's draw.) Without patient identifiers
    every row is its own patient and all rows are kept.
    """
    if patient_ids is None:
        return frame
    ids = patient_ids.loc[frame.index]
    place = ids.groupby(ids.to_numpy()).cumcount().to_numpy()
    draws = pd.Series(
        [
            int.from_bytes(
                hashlib.blake2b(f"{seed}|{pid!r}|{k}".encode(), digest_size=8).digest(), "big"
            )
            for pid, k in zip(ids.to_numpy().tolist(), place.tolist(), strict=True)
        ],
        index=frame.index,
        dtype="uint64",
    )
    rank = draws.groupby(ids.to_numpy()).rank(method="first")
    return frame.loc[rank <= max_rows]


@dataclasses.dataclass
class LearnedPopulation:
    """The train rows the mechanisms learn from, when a patient's rows are bounded."""

    #: Generated models this applies to (``generation.dp`` names, without replicate suffix).
    models: list[str]
    max_rows_per_patient: int
    #: Rows used (the same number in every fit) and rows in the train split.
    rows_used: int
    rows_total: int
    #: Expected share of each target class among the rows used; None for a numeric target.
    class_shares: pd.Series | None
    #: Largest difference between those shares and the train split's; None as above.
    class_share_gap: float | None

    def few_left_out(self, min_cell_count: int) -> bool:
        """Whether fewer than ``min_cell_count`` rows were left out.

        A shareable file then gives neither the rows used nor the class-share
        gap: each, with the total, would give that number away.
        """
        return self.rows_total - self.rows_used < min_cell_count


def _bound_in_use(cfg) -> tuple[list[str], str, int]:
    """DP model names, privacy unit and rows per patient of the datasets being evaluated.

    From the generation record of the latest run when there is one, because an
    evaluation can be run again after ``generation.dp`` was edited. All DP
    models of one run share these settings. Otherwise from the config.
    """
    from synthdata.generation.record import read_record

    dp = cfg.generation.dp
    record = read_record(cfg.generation.output_dir) if cfg.generation.output_dir else None
    if not record or "latest" not in record:
        return dp.model_names() if dp.enabled else [], dp.privacy_unit, int(dp.max_rows_per_patient)
    units = record.get("units", {})
    fitted = {name: units.get(name, {}).get("model", {}) for name in record["latest"]["units"]}
    fitted = {name: model for name, model in fitted.items() if model.get("family") == "dp"}
    if not fitted:
        return [], dp.privacy_unit, int(dp.max_rows_per_patient)
    model = next(iter(fitted.values()))
    return list(fitted), model["privacy_unit"], int(model["max_rows_per_patient"])


def learned_population(cfg, dataset: Dataset) -> LearnedPopulation | None:
    """What :func:`bound_contributions` leaves the DP models of this run to learn from.

    Keeping at most ``k`` rows per patient gives patients with many rows less
    weight than they have in the train split, so the DP models learn, and
    should reproduce, other class shares than every other model. Each of a
    patient's ``m`` rows is kept with probability ``min(k, m) / m``, so the
    expected shares are the train rows' shares under those weights: no draw
    is involved, and they hold for every replicate. None when the DP models
    use every train row (or do not run), so nothing differs.
    """
    models, privacy_unit, max_rows = _bound_in_use(cfg)
    if not models or privacy_unit != "patient" or dataset.patient_ids is None:
        return None
    train = dataset.train_df
    ids = dataset.patient_ids.loc[train.index]
    per_patient = ids.groupby(ids.to_numpy()).transform("size").to_numpy()
    kept = np.minimum(max_rows, per_patient)
    if (kept == per_patient).all():
        return None
    shares = gap = None
    if dataset.target_is_categorical:
        target = train[dataset.target_column]
        weights = pd.Series(kept / per_patient, index=train.index)[target.notna()]
        shares = weights.groupby(target.dropna().to_numpy()).sum() / weights.sum()
        gap = float((shares - target.value_counts(normalize=True)).abs().max())
    return LearnedPopulation(
        models=models,
        max_rows_per_patient=max_rows,
        rows_used=int(round(float((kept / per_patient).sum()))),
        rows_total=len(train),
        class_shares=shares,
        class_share_gap=gap,
    )


def is_dp_model(name: str) -> bool:
    """Whether a model's name is one ``generation.dp`` gives (``config.model_names``).

    For when neither the generation record nor the config can be relied on.
    """
    return re.match(r"(mst|aim)_eps\d", name) is not None


def learned_population_or_failure(
    cfg, dataset: Dataset
) -> tuple[LearnedPopulation | None, str | None]:
    """:func:`learned_population`, or None and what went wrong; it never raises.

    For the evaluation's checks, report and model cards, which must not stop
    on it. A caller that gets a failure says so for the DP models
    (:func:`is_dp_model`) instead of treating them like the others. The
    failure is only the error's type: those files can be shared, and an
    error's text can quote a patient identifier. The log has the text.
    """
    try:
        return learned_population(cfg, dataset), None
    except Exception as exc:  # noqa: BLE001 -- a check or a note must never stop the evaluation
        logger.warning(
            "[dp] could not work out which rows the differentially private models learn from: %s: %s",
            type(exc).__name__,
            exc,
        )
        return None, type(exc).__name__


def domain_path(cfg) -> str | None:
    """The CSV that declares the public domain: its own file, or the variable schema."""
    return cfg.generation.dp.domain_path or cfg.data.variable_schema_path


def build_domain(cfg, dataset: Dataset, frame: pd.DataFrame | None = None) -> dict:
    """The domain of the model frame's columns, from the schema or (no guarantee) the rows."""
    dp = cfg.generation.dp
    frame = model_frame(dataset) if frame is None else frame
    if dp.domain == "schema":
        return dp_domain.schema_domain(
            list(frame.columns), dataset.variable_schema, domain_path(cfg), int(dp.n_bins)
        )
    return dp_domain.data_domain(frame, dataset.variable_schema, int(dp.n_bins))


def scored_frame(raw: pd.DataFrame, dataset: Dataset, domain: dict, seed: int) -> pd.DataFrame:
    """The complete frame evaluation scores, with ``train_df``'s columns, from decoded rows."""
    out = raw.copy()
    covered = pd.DataFrame(False, index=out.index, columns=out.columns)
    flags = {}
    for name, columns in dataset.missing_block_columns.items():
        whole = out[columns].isna().all(axis=1)
        flags[name] = whole.astype(int)
        covered.loc[whole, columns] = True
    for name, column in dataset.missing_indicator_columns.items():
        flags[name] = (out[column].isna() & ~covered[column]).astype(int)
    out = dp_domain.fill_missing(out, domain, seed)
    out = pd.concat([out, pd.DataFrame(flags, index=out.index)], axis=1)
    out = out[[c for c in dataset.train_df.columns if c in out.columns]]
    # Stored as the train frame stores them (whole numbers as integers where
    # it does), so the files read back like every other model's.
    for name in out.columns:
        kind = dataset.train_df[name].dtype
        if pd.api.types.is_numeric_dtype(kind) and pd.api.types.is_numeric_dtype(out[name]):
            whole = pd.api.types.is_float_dtype(kind) or (out[name] % 1 == 0).all()
            out[name] = out[name].astype(kind) if whole else out[name]
    return out


def redraw_undeclared_missing(
    codes: pd.DataFrame, domain: dict, seed: int
) -> tuple[pd.DataFrame, int]:
    """Redraw the "missing" codes of columns whose domain has no missing value.

    OpenDP's table holds a "missing" cell for every column. In a column the
    schema declares complete its true count is zero, but the noisy model can
    still give it a little weight and sample it. Each such cell gets the code
    of a random other row of the same sample and column (the first code when
    the whole column came out missing), which reads only the mechanism's
    output. Returns the codes and how many cells were redrawn.
    """
    rng = np.random.default_rng(seed)
    out, count = codes.copy(), 0
    for name, column in domain.items():
        if column.nullable:
            continue
        values = out[name].to_numpy(copy=True)
        missing = values >= column.n_values
        if not missing.any():
            continue
        present = values[~missing]
        values[missing] = rng.choice(present, size=int(missing.sum())) if present.size else 0
        out[name] = values
        count += int(missing.sum())
    return out, count


def release_frame(raw: pd.DataFrame, dataset: Dataset, domain: dict) -> pd.DataFrame:
    """The frame that is shared: original columns in train order, missing values kept."""
    first = [c for c in dataset.train_df.columns if c in raw.columns]
    ordered = raw[first + [c for c in raw.columns if c not in first]]
    return dp_domain.as_declared_types(ordered, domain)


def guarantee_caveats(cfg, dataset: Dataset) -> list[str]:
    """Settings of this run under which the stated guarantee does not hold end to end.

    Each is a step outside the mechanism in which one private row can change
    what the mechanism is given for other rows. Any entry here sets
    ``end_to_end_guarantee`` to false in the privacy record.
    """
    dp, data = cfg.generation.dp, cfg.data
    caveats = []
    if dp.domain == "data":
        caveats.append(
            "The domain (levels, ranges, decimals) was read from the private rows "
            "(generation.dp.domain: data): no end-to-end guarantee."
        )
    if data.outlier_zscore_threshold is not None and data.outlier_columns:
        caveats.append(
            "Outlier masking (data.outlier_zscore_threshold) uses the mean and standard "
            "deviation of the private rows, so one row can change how others are encoded."
        )
    if data.remap_binary_one_two:
        caveats.append(
            "data.remap_binary_one_two shifts a column when all of its values are 1 or 2, "
            "so one row can change how the whole column is encoded."
        )
    return caveats


def guarantee_notes(cfg, dataset: Dataset) -> list[str]:
    """What a reader of the privacy record should know that does not break the guarantee."""
    dp = cfg.generation.dp
    notes = []
    if dp.privacy_unit == "row" and dataset.patient_ids is not None:
        notes.append(
            "The guarantee is per row; a patient with several rows is protected less "
            "(k rows: k-squared times the zCDP budget)."
        )
    indicators = cfg.imputation.missing_indicators
    if cfg.imputation.enabled and indicators.enabled and isinstance(indicators.blocks, str):
        notes.append(
            "Missing blocks were found from the private rows (missing_indicators.blocks: "
            "auto); they only shape the flags of the scored copy, not the release."
        )
    if not dataset.indicator_only_values.empty and len(dataset.indicator_only_values.columns):
        notes.append(
            "Which columns keep only a flag in the scored copy was decided from the private "
            "rows' missing shares; the release holds their values and is not affected."
        )
    return notes


def generate_dp(
    cfg,
    dataset: Dataset,
    mechanism: str,
    epsilon: float,
    n_scored: int,
    seed: int,
    *,
    scratch_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit ``mechanism`` at ``epsilon`` once; return the scored frame, the release and a report."""
    dp = cfg.generation.dp
    frame = model_frame(dataset)
    domain = build_domain(cfg, dataset, frame)

    rows_per_unit = 1
    if dp.privacy_unit == "patient" and dataset.patient_ids is not None:
        rows_per_unit = int(dp.max_rows_per_patient)
        frame = bound_contributions(frame, dataset.patient_ids, rows_per_unit, seed)
    codes = dp_domain.encode(frame, domain).reset_index(drop=True)
    codes.columns = [str(i) for i in range(codes.shape[1])]
    names = list(domain)

    spec = {
        "mechanism": mechanism,
        "epsilon": float(epsilon),
        "delta": float(dp.delta),
        "rows_per_unit": rows_per_unit,
        "domain": {str(i): domain[name].n_values for i, name in enumerate(names)},
        "params": dp.params_for(mechanism),
        "seed": int(seed),
        "n_scored": int(n_scored),
    }
    out = sidecar.run_in_env(
        dp.env_dir,
        RUNNER,
        codes,
        spec,
        mechanism,
        scratch_dir=scratch_dir,
        report_name=REPORT_FILENAME,
    )
    report = dict(out.attrs.get("report") or {})
    sets, redrawn = {}, {}
    for which in (RELEASE, SCORED):
        part = out.loc[out[SET_COLUMN] == which].drop(columns=SET_COLUMN).reset_index(drop=True)
        part.columns = names
        part, redrawn[which] = redraw_undeclared_missing(part, domain, seed + which)
        sets[which] = dp_domain.decode(part, domain, seed + which)
    release = release_frame(sets[RELEASE], dataset, domain)
    scored = scored_frame(sets[SCORED], dataset, domain, seed)
    caveats = guarantee_caveats(cfg, dataset)
    report |= {
        "mechanism": mechanism,
        "epsilon": float(epsilon),
        "delta": float(dp.delta),
        "privacy_unit": dp.privacy_unit if dataset.patient_ids is not None else "row",
        "max_rows_per_unit": rows_per_unit,
        "domain_source": dp.domain,
        "n_bins": int(dp.n_bins),
        "release_rows": len(release),
        "release_cells_redrawn": redrawn[RELEASE],
        "end_to_end_guarantee": not caveats,
        "caveats": caveats,
        "notes": guarantee_notes(cfg, dataset),
    }
    return scored, release, report


#: The environment check of ``envs/opendp``, which has no torch: OpenDP's AIM
#: and MST run on JAX, on the CPU.
OPENDP_PROBE = (
    "import json, importlib.metadata as m, jax, mbi, opendp; "
    "print(json.dumps({'torch': 'none (opendp ' + m.version('opendp') + ', jax ' "
    "+ jax.__version__ + ')', 'cuda': False, 'devices': 0}))"
)

#: ``generation.dp`` keys the record leaves out: the lists only decide which
#: units there are (a unit's name holds its own mechanism and epsilon), and
#: the arguments and the domain file are recorded in another form.
_NOT_RECORDED = ("mechanisms", "epsilons", "mst_params", "aim_params", "domain_path")


class DPGenerator(Generator):
    """AIM and MST on the split before imputation, in their own environment.

    No search and no class quotas: both would read the real rows outside the
    mechanism's budget.
    """

    section = "dp"

    def enabled(self, gen_cfg: GenerationConfig) -> bool:
        return gen_cfg.dp.enabled and bool(gen_cfg.dp.mechanisms)

    def _by_unit(self, gen_cfg: GenerationConfig) -> dict[str, tuple[str, float]]:
        """The mechanism and epsilon of every unit, by name."""
        pairs = [(m, e) for m in gen_cfg.dp.mechanisms for e in gen_cfg.dp.epsilons]
        return dict(zip(gen_cfg.dp.model_names(), pairs, strict=True))

    def units(self, gen_cfg: GenerationConfig) -> list[str]:
        return gen_cfg.dp.model_names()

    def restrict(self, gen_cfg: GenerationConfig, unit: str) -> None:
        mechanism, epsilon = self._by_unit(gen_cfg)[unit]
        gen_cfg.dp.mechanisms, gen_cfg.dp.epsilons = [mechanism], [epsilon]

    def label(self, gen_cfg: GenerationConfig) -> str:
        return ", ".join(gen_cfg.dp.mechanisms)

    def needs_imputed(self, gen_cfg: GenerationConfig) -> bool:
        return False

    def environment(self, gen_cfg: GenerationConfig) -> SidecarEnv:
        return SidecarEnv(
            self.section, gen_cfg.dp.env_dir, probe=OPENDP_PROBE, label=self.label(gen_cfg)
        )

    def record_settings(self, cfg: Config, unit: str) -> dict:
        dp = cfg.generation.dp
        skipped = (*PATH_KEYS, *_NOT_RECORDED)
        settings = {k: v for k, v in dataclasses.asdict(dp).items() if k not in skipped}
        model = {"family": self.section, "unit": unit} | settings
        # The arguments the unit's own mechanism runs with, defaults included.
        model["params"] = dp.params_for(unit.split("_eps")[0])
        # A domain file of its own is not part of the schema's fingerprint:
        # its content, not its path, decides whether a cached set still holds.
        if dp.domain == "schema" and dp.domain_path:
            model["domain_file"] = file_fingerprint(dp.domain_path)
        return model

    def prepare(self, cfg: Config, dataset: Dataset) -> None:
        # An incomplete public domain stops the run here, before any model is
        # fitted, not hours later as one skipped model. Reads no data.
        build_domain(cfg, dataset)

    def run(self, ctx: RunContext) -> None:
        dp = ctx.gen_cfg.dp
        n_fitted = max(len(ctx.dataset.train_df), 1)
        if dp.delta > 1 / n_fitted**2:
            logger.warning(
                "[dp] generation.dp.delta %g is above 1 / (train rows squared) = %.2g; NIST SP "
                "800-226 asks for a delta well below that",
                dp.delta,
                1 / n_fitted**2,
            )
        if ctx.gen_cfg.n_replicates > 1:
            logger.warning(
                "[dp] each of the %d replicates is a new fit of the mechanism on the same rows; "
                "releasing more than one adds their epsilons",
                ctx.gen_cfg.n_replicates,
            )
        for name, (mechanism, epsilon) in self._by_unit(ctx.gen_cfg).items():

            def build(seed, count, mechanism=mechanism, epsilon=epsilon):
                scored, release, report = generate_dp(
                    ctx.cfg,
                    ctx.dataset,
                    mechanism,
                    epsilon,
                    count,
                    seed,
                    scratch_dir=ctx.scratch_dir,
                )
                return scored, {"release": release, "report": report}

            ctx.build(name, build, private=True)
