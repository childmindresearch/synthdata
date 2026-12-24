"""TabImpute with a TabPFN it was not built for: one clear message, not a missing module."""

import sys
import types

import pandas as pd
import pytest

from synthdata.imputation import tabimpute_backend as backend

pytestmark = pytest.mark.unit


@pytest.fixture
def tabpfn(monkeypatch):
    """Stand-in tabpfn modules, so the test does not depend on the installed version."""

    def install(*names):
        for name in ("tabpfn", "tabpfn.model", "tabpfn.model.encoders"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        for name in names:
            module = types.ModuleType(name)
            module.__path__ = []
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(backend, "version", lambda package: "9.1.0")

    return install


def test_a_tabpfn_without_the_encoders_gives_one_clear_message(tabpfn):
    tabpfn("tabpfn", "tabpfn.model")
    with pytest.raises(RuntimeError) as error:
        backend.impute_dataframe(pd.DataFrame({"a": [1.0, None], "y": [0, 1]}), ["a"], [], "y")
    assert str(error.value) == backend.incompatibility()
    for part in ("imputation.method: tabimpute", "9.1.0", "tabpfn 6.0.0", "miceforest"):
        assert part in str(error.value)


def test_a_tabpfn_with_the_encoders_is_no_problem(tabpfn):
    tabpfn("tabpfn", "tabpfn.model", "tabpfn.model.encoders")
    assert backend.incompatibility() is None


def test_another_missing_package_is_not_blamed_on_the_version(tabpfn, monkeypatch):
    tabpfn()
    monkeypatch.setattr(sys, "meta_path", [])  # nothing more can be imported
    with pytest.raises(ModuleNotFoundError, match="No module named 'tabpfn'"):
        backend.incompatibility()
