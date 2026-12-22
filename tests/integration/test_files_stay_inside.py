"""No pipeline process puts a file with real rows outside the project's folders.

Every process of a run is audited (``write_audit/sitecustomize.py``), so a
file that a library writes and removes again is caught too. A new library that
keeps a copy of the data somewhere else fails here, not on clinical data.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from .conftest import PipelineRun

pytestmark = pytest.mark.integration

#: Files that hold no data: compiled Python and kernel code, the font list,
#: the package installer's bookkeeping, and devices.
NO_DATA = re.compile(
    r"/__pycache__(/|$)|^/dev/(null|tty|pts/)|^/proc/"
    r"|/\.cache(/(matplotlib|keops[^/]*|uv|fontconfig)(/|$)|$)|/\.config(/matplotlib(/|$)|$)"
    r"|/site-packages/pycox/datasets/data$"
)


def writes_outside(run: PipelineRun) -> list[str]:
    """Lines of the run's audit that are, or may be, real rows outside its folder."""
    log = run.root / "write_audit.log"
    lines = log.read_text().splitlines() if log.exists() else []
    assert any("system_temp" in line for line in lines), "the audit logged nothing: is it on?"
    found = []
    for line in lines:
        state, kind, path = line.split("\t", 2)
        # Imports write a little generated code before any table is read. Once
        # one is read, temporary files must go to the data folder ("read" is
        # logged only for a table read before that).
        if kind != "read" and (state == "free" or NO_DATA.search(path)):
            continue
        found.append(line)
    return found


def leftovers(run: PipelineRun) -> list[Path]:
    """Scratch folders still there although every process of the run has ended."""
    return sorted((run.data_dir / "scratch").glob("*"))


@pytest.mark.parametrize("name", ["pipeline_run", "indicator_only_run", "imputed_run"])
def test_no_file_is_written_outside(name, request, pipeline_run, indicator_only_run, imputed_run):
    run = request.getfixturevalue(name)
    assert writes_outside(run) == []


def test_scratch_folders_are_gone_when_a_run_ends(pipeline_run, indicator_only_run):
    assert (pipeline_run.data_dir / "scratch").is_dir()  # it was used
    assert leftovers(pipeline_run) == [] and leftovers(indicator_only_run) == []
