"""Missing data imputation pipeline.

Public API: :func:`run_imputation`, :func:`build_validation_report`,
:func:`save_validation_report`, :func:`apply_rounding`,
:func:`validate_imputed_column`.

The backends, chosen with ``imputation.method`` in the config:

- ``"miceforest"`` (default) -- :mod:`synthdata.imputation.miceforest_backend`,
  MICE with LightGBM forests and predictive mean matching.
- ``"missforest"`` and ``"simple"`` -- :mod:`synthdata.imputation.sklearn_backend`,
  iterative random forests, and the median or most frequent value.
- ``"tabimpute"`` -- :mod:`synthdata.imputation.tabimpute_backend`,
  a TabPFN-based imputer with one-hot categorical encoding. It does not work
  with the installed TabPFN version.
- ``"refidiff"`` -- :mod:`synthdata.imputation.refidiff_backend`, a
  predictive+diffusion hybrid imputer (arXiv:2505.14451) with a more
  memory-efficient binary categorical encoding, better suited to wide
  datasets where tabimpute's one-hot encoding causes out-of-memory errors.
"""

from synthdata.imputation.benchmark import run_refidiff_benchmark
from synthdata.imputation.pipeline import (
    apply_rounding,
    build_validation_report,
    run_imputation,
    save_validation_report,
    validate_imputed_column,
)

__all__ = [
    "apply_rounding",
    "build_validation_report",
    "run_imputation",
    "run_refidiff_benchmark",
    "save_validation_report",
    "validate_imputed_column",
]
