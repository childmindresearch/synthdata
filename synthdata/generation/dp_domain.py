"""The discrete domain the differentially private generators (AIM, MST) work on.

AIM and MST model a table of integer codes over a fixed, finite domain. The
privacy guarantee only covers the released data when that domain does not
depend on the private rows: the category lists, the numeric ranges and the
bins must be known beforehand (a codebook, a data dictionary). Reading them
from the data voids the guarantee: Ganev et al. (arXiv 2504.08254) raise a
membership attack on MST from chance to near certainty by doing only that.

So the domain comes from the variable schema CSV (``data.variable_schema_path``),
which may carry these optional fields next to ``column`` and ``kind``:

``levels``
    For a categorical column without an ``ordinal_order``: a square-bracketed
    list of every value the column can take, as the values read after loading
    (``["F", "M"]``, ``[0, 1]``).
``min``, ``max``
    For a continuous column: the range values can take. Values outside it are
    clipped to it.
``decimals``
    For a continuous column: the decimal places of a recorded value (0 for
    whole numbers). Blank leaves synthetic values unrounded.
``nullable``
    ``false`` for a column that is never missing; blank or ``true`` adds a
    "missing" level, so that missingness is modelled and released like any
    other value.

``generation.dp.domain: data`` reads all of this from the train rows instead.
That is for trying the generators out; the datasets it makes carry no
end-to-end guarantee and are recorded as such.

Encoding is one row at a time (a value's code depends on no other row), so it
does not change the sensitivity the mechanisms assume. A continuous column
becomes ``n_bins`` equal-width bins over ``[min, max]``; when its recorded
values form a grid of at most ``n_bins`` points (whole numbers from 0 to 10,
say) each point is its own level and decodes exactly. Decoding draws a value
uniformly inside the bin and rounds it to ``decimals``.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from synthdata.generation import numeric_format

#: Optional schema fields this module reads.
DOMAIN_FIELDS = ("levels", "min", "max", "decimals", "nullable")


class DomainError(ValueError):
    """The public domain is incomplete or the data does not fit it."""


def _key(value) -> tuple[str, str]:
    """One spelling per value: the numbers ``1`` and ``1.0`` are the same level.

    Text is compared as text, so the codes ``"01"`` and ``"1"`` stay apart and
    a text ``"1"`` is not the number 1: declare levels as the values read
    after loading.
    """
    if isinstance(value, bool | np.bool_):
        return "bool", str(bool(value))
    if isinstance(value, int | float | np.integer | np.floating):
        number = float(value)
        return "number", str(int(number)) if number.is_integer() else repr(number)
    return "text", str(value)


@dataclasses.dataclass
class ColumnDomain:
    """How one column maps to codes ``0 .. size-1``."""

    name: str
    #: "levels" (one code per listed value) or "bins" (equal-width bins).
    kind: str
    #: The values of a "levels" column, in code order.
    levels: list | None = None
    #: Range and bin count of a "bins" column.
    low: float | None = None
    high: float | None = None
    n_bins: int | None = None
    #: Decimal places of a numeric column's values (None: not rounded).
    decimals: int | None = None
    #: Whether the last code stands for a missing value.
    nullable: bool = True
    #: Levels that are the recordable values of a continuous range, in order.
    grid: bool = False
    #: Whether the level values are numbers (decoded to a numeric column).
    numeric: bool = False

    @property
    def n_values(self) -> int:
        return len(self.levels) if self.kind == "levels" else int(self.n_bins or 0)

    @property
    def size(self) -> int:
        return self.n_values + (1 if self.nullable else 0)

    @property
    def missing_code(self) -> int | None:
        return self.n_values if self.nullable else None

    def encode(self, values: pd.Series) -> np.ndarray:
        """Codes of ``values``; raises :class:`DomainError` on a value outside the domain."""
        missing = values.isna().to_numpy()
        if missing.any() and not self.nullable:
            raise DomainError(
                f"column {self.name!r} holds missing values but its domain has no missing "
                "level (schema field nullable is false)"
            )
        codes = np.full(len(values), self.n_values, dtype=np.int64)
        present = values[~missing]
        if self.kind == "levels" and self.grid:
            # A numeric range short enough for one level per recordable value:
            # clipped and rounded like any other continuous column.
            assert self.levels and self.decimals is not None
            numbers = pd.to_numeric(present, errors="coerce").to_numpy(dtype=float)
            if np.isnan(numbers).any():
                raise DomainError(f"column {self.name!r} is continuous but holds text values")
            low, step = float(self.levels[0]), 10.0 ** (-self.decimals)
            steps = np.round((np.clip(numbers, low, float(self.levels[-1])) - low) / step)
            codes[~missing] = np.clip(steps, 0, self.n_values - 1).astype(np.int64)
        elif self.kind == "levels":
            lookup = {_key(level): code for code, level in enumerate(self.levels or [])}
            mapped = present.map(lambda v: lookup.get(_key(v), -1)).to_numpy(dtype=np.int64)
            if (mapped < 0).any():
                raise DomainError(
                    f"column {self.name!r} holds {int((mapped < 0).sum())} value(s) that are "
                    "not among its declared levels; list every value the column can take in "
                    'the levels field, as it reads after loading (the text "1" and the '
                    "number 1 are different levels)"
                )
            codes[~missing] = mapped
        else:
            assert self.low is not None and self.high is not None and self.n_bins
            numbers = pd.to_numeric(present, errors="coerce").to_numpy(dtype=float)
            if np.isnan(numbers).any():
                raise DomainError(f"column {self.name!r} is continuous but holds text values")
            clipped = np.clip(numbers, self.low, self.high)
            width = (self.high - self.low) / self.n_bins
            bins = np.floor((clipped - self.low) / width) if width > 0 else np.zeros_like(clipped)
            codes[~missing] = np.clip(bins, 0, self.n_bins - 1).astype(np.int64)
        return codes

    @property
    def whole_numbers(self) -> bool:
        """Whether every value the column can take is a whole number, by its declaration."""
        if self.kind == "bins":
            return self.decimals is not None and self.decimals <= 0
        return self.numeric and all(float(v).is_integer() for v in self.levels or [])

    def decode(self, codes: np.ndarray, rng: np.random.Generator) -> pd.Series:
        """Values for ``codes``; a "bins" code becomes a uniform draw inside its bin."""
        codes = np.asarray(codes, dtype=np.int64)
        if codes.size and (codes.min() < 0 or codes.max() >= self.size):
            raise DomainError(f"column {self.name!r}: codes outside 0..{self.size - 1}")
        missing = codes == self.n_values
        if self.kind == "levels":
            levels = np.array([*(self.levels or []), None], dtype=object)
            out = pd.Series(levels[codes], dtype=object)
            if self.numeric:
                return pd.to_numeric(out, errors="coerce").astype(float)
            return out.where(~missing, np.nan)
        assert self.low is not None and self.high is not None and self.n_bins
        width = (self.high - self.low) / self.n_bins
        values = self.low + (np.minimum(codes, self.n_bins - 1) + rng.random(codes.size)) * width
        if self.decimals is not None:
            values = np.round(values, self.decimals)
        values = np.clip(values, self.low, self.high)
        values[missing] = np.nan
        return pd.Series(values, dtype=float)


def _grid_levels(low: float, high: float, decimals: int | None, n_bins: int) -> list | None:
    """Every recordable value of ``[low, high]`` when there are at most ``n_bins`` of them."""
    if decimals is None:
        return None
    step = 10.0 ** (-decimals)
    count = int(round((high - low) / step)) + 1
    on_grid = np.isclose(low + (count - 1) * step, high) and np.isclose(round(low, decimals), low)
    if count > n_bins or not on_grid:
        return None
    values = np.round(low + step * np.arange(count), decimals)
    return [int(v) for v in values] if decimals <= 0 else [float(v) for v in values]


def _numeric_column(
    name: str, low: float, high: float, decimals: int | None, nullable: bool, n_bins: int
) -> ColumnDomain:
    if not (np.isfinite(low) and np.isfinite(high)) or high < low:
        raise DomainError(f"column {name!r}: min and max must be finite numbers with min <= max")
    grid = _grid_levels(low, high, decimals, n_bins)
    if grid is not None:
        return ColumnDomain(
            name, "levels", levels=grid, decimals=decimals, nullable=nullable, numeric=True,
            grid=True,
        )  # fmt: skip
    return ColumnDomain(
        name, "bins", low=float(low), high=float(high), n_bins=n_bins, decimals=decimals,
        nullable=nullable,
    )  # fmt: skip


def read_schema_fields(path: str | Path) -> dict[str, dict]:
    """The optional domain fields of the schema CSV, ``{column: {field: text}}`` (blanks left out)."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    fields = [f for f in DOMAIN_FIELDS if f in table.columns]
    out = {}
    for row in table.to_dict("records"):
        out[row["column"].strip()] = {f: row[f].strip() for f in fields if row[f].strip()}
    return out


def _parse_bool(name: str, text: str) -> bool:
    if text.lower() in ("true", "1", "yes"):
        return True
    if text.lower() in ("false", "0", "no"):
        return False
    raise DomainError(f"column {name!r}: nullable must be true or false, not {text!r}")


def _all_numbers(levels: list) -> bool:
    return all(isinstance(v, int | float) and not isinstance(v, bool) for v in levels)


def schema_domain(
    columns: list,
    variable_schema: dict,
    schema_path: str | Path | None,
    n_bins: int,
    flags: list | tuple = (),
) -> dict[str, ColumnDomain]:
    """The domain of ``columns`` from the public schema; no data is read.

    ``flags`` are 0/1 columns the pipeline made itself (missing indicators),
    whose domain is known without a schema entry.
    """
    if schema_path is None:
        raise DomainError(
            "generation.dp.domain: schema needs generation.dp.domain_path or "
            "data.variable_schema_path, the CSV that declares each column's levels or range"
        )
    declared = read_schema_fields(schema_path)
    domain, problems = {}, []
    for name in columns:
        if name in flags:
            domain[name] = ColumnDomain(name, "levels", levels=[0, 1], nullable=False, numeric=True)
            continue
        entry = variable_schema.get(name)
        if entry is None:
            problems.append(f"{name}: not in the variable schema")
            continue
        fields = declared.get(name, {})
        try:
            nullable = _parse_bool(name, fields["nullable"]) if "nullable" in fields else True
            if entry["kind"] == "categorical":
                order = entry.get("ordinal_order")
                if order is not None:
                    # Ordinal columns hold the codes 0..k-1 after loading.
                    levels = list(range(len(order)))
                elif "levels" in fields:
                    levels = json.loads(fields["levels"])
                    if not isinstance(levels, list) or not levels:
                        raise DomainError(f"column {name!r}: levels must be a non-empty list")
                    if len({_key(v) for v in levels}) != len(levels):
                        raise DomainError(f"column {name!r}: levels holds a value twice")
                else:
                    problems.append(f"{name}: categorical, needs levels")
                    continue
                domain[name] = ColumnDomain(
                    name, "levels", levels=levels, nullable=nullable, numeric=_all_numbers(levels)
                )
            else:
                if "min" not in fields or "max" not in fields:
                    problems.append(f"{name}: continuous, needs min and max")
                    continue
                decimals = int(fields["decimals"]) if "decimals" in fields else None
                domain[name] = _numeric_column(
                    name, float(fields["min"]), float(fields["max"]), decimals, nullable, n_bins
                )
        except (json.JSONDecodeError, ValueError) as exc:
            if isinstance(exc, DomainError):
                raise
            raise DomainError(f"column {name!r}: cannot read its domain fields: {exc}") from exc
    if problems:
        shown = "; ".join(problems[:10]) + (" ..." if len(problems) > 10 else "")
        raise DomainError(
            f"The public domain is incomplete for {len(problems)} column(s) ({shown}). "
            f"Differentially private generators need every column's levels or range in "
            f"{schema_path} (fields levels, min, max, decimals, nullable; see the user manual), "
            "written from a codebook and not from the data. To try the generators out "
            "without a guarantee, set generation.dp.domain: data."
        )
    return domain


def data_domain(
    train: pd.DataFrame, variable_schema: dict, n_bins: int, flags: list | tuple = ()
) -> dict[str, ColumnDomain]:
    """The domain read from the train rows. Datasets made with it carry no guarantee."""
    domain = {}
    for name in train.columns:
        values = train[name]
        nullable = bool(values.isna().any())
        if name in flags:
            domain[name] = ColumnDomain(name, "levels", levels=[0, 1], nullable=False, numeric=True)
        elif variable_schema.get(name, {}).get("kind") == "continuous":
            numbers = pd.to_numeric(values, errors="coerce")
            finite = numbers[np.isfinite(numbers)]
            if finite.empty:
                domain[name] = ColumnDomain(name, "levels", levels=[0], nullable=True, numeric=True)
                continue
            decimals = numeric_format.learn_rounding_digits(finite)
            domain[name] = _numeric_column(
                name, float(finite.min()), float(finite.max()), decimals, nullable, n_bins
            )
        else:
            order = variable_schema.get(name, {}).get("ordinal_order")
            observed = sorted(values.dropna().unique().tolist(), key=_key)
            levels = list(range(len(order))) if order is not None else observed or [0]
            numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(
                values
            )
            domain[name] = ColumnDomain(
                name, "levels", levels=levels, nullable=nullable, numeric=bool(numeric)
            )
    return domain


def encode(frame: pd.DataFrame, domain: dict[str, ColumnDomain]) -> pd.DataFrame:
    """``frame`` as integer codes, one column per domain column."""
    return pd.DataFrame(
        {name: column.encode(frame[name]) for name, column in domain.items()}, index=frame.index
    )


def decode(codes: pd.DataFrame, domain: dict[str, ColumnDomain], seed: int) -> pd.DataFrame:
    """Values for a frame of codes; ``seed`` fixes the draws inside numeric bins."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {name: column.decode(codes[name].to_numpy(), rng) for name, column in domain.items()}
    )


def as_declared_types(frame: pd.DataFrame, domain: dict[str, ColumnDomain]) -> pd.DataFrame:
    """Whole-number columns as nullable integers, so 0/1 is not written as 0.0/1.0.

    Reads only the domain's declaration, never a private row.
    """
    out = frame.copy()
    for name, column in domain.items():
        if name in out.columns and column.whole_numbers:
            out[name] = out[name].round().astype("Int64")
    return out


def sizes(domain: dict[str, ColumnDomain]) -> dict[str, int]:
    """``{column: number of codes}``, the form the mechanisms take."""
    return {name: column.size for name, column in domain.items()}


def fill_missing(frame: pd.DataFrame, domain: dict[str, ColumnDomain], seed: int) -> pd.DataFrame:
    """Fill each missing cell with a random non-missing value of the same synthetic column.

    Only the synthetic frame is read, so the result is still a function of
    the mechanism's output. A column with no value at all gets the first
    value of its domain.
    """
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for name in out.columns:
        missing = out[name].isna().to_numpy()
        if not missing.any():
            continue
        present = out[name].to_numpy()[~missing]
        if present.size:
            fill = rng.choice(present, size=int(missing.sum()), replace=True)
        else:
            column = domain[name]
            first = column.levels[0] if column.kind == "levels" and column.levels else column.low
            fill = np.full(int(missing.sum()), first, dtype=object)
        values = out[name].to_numpy(dtype=object, copy=True)
        values[missing] = fill
        column = domain[name]
        numeric = column.kind == "bins" or column.numeric
        out[name] = pd.to_numeric(pd.Series(values)) if numeric else pd.Series(values, dtype=object)
    return out
