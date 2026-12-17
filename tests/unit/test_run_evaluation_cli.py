"""The evaluate CLI's loading of generated sets."""

import types

import pandas as pd
import pytest

from scripts.run_evaluation import _load_synthetic_datasets

pytestmark = pytest.mark.unit


def test_empty_synthetic_sets_are_skipped(tmp_path):
    reference = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]})
    reference.to_csv(tmp_path / "ctgan.csv", index=False)
    reference.head(0).to_csv(tmp_path / "tvae.csv", index=False)  # header only
    (tmp_path / "arf.csv").write_text("")  # no header either
    cfg = types.SimpleNamespace(
        generation=types.SimpleNamespace(
            output_dir=str(tmp_path), hpo=types.SimpleNamespace(best_params_path=None)
        )
    )

    datasets = _load_synthetic_datasets(cfg, reference)

    assert list(datasets) == ["ctgan"]


def test_tuned_sets_of_a_search_with_no_passing_trial_are_skipped(tmp_path):
    reference = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]})
    for name in ("ctgan__rep1", "ctgan_hpo__rep1", "tvae__rep1", "tvae_hpo__rep1"):
        reference.to_csv(tmp_path / f"{name}.csv", index=False)
    # ctgan's search found no passing trial (an empty entry); tvae's did.
    (tmp_path / "hpo_best_params.json").write_text(
        '{"synthcity": {"ctgan": {}, "tvae": {"lr": 1}}}'
    )
    cfg = types.SimpleNamespace(
        generation=types.SimpleNamespace(
            output_dir=str(tmp_path), hpo=types.SimpleNamespace(best_params_path=None)
        )
    )

    datasets = _load_synthetic_datasets(cfg, reference)

    assert sorted(datasets) == ["ctgan__rep1", "tvae__rep1", "tvae_hpo__rep1"]


def test_a_table_this_evaluation_did_not_produce_is_archived(tmp_path):
    # The report and model cards read these files back: one left by an earlier
    # evaluation of the same experiment would be shown as this run's. It is
    # evidence of that evaluation, so it moves to superseded/ and is not deleted.
    import pandas as pd

    from synthdata.evaluation import _write_or_remove

    path = tmp_path / "privacy_attacks.csv"
    _write_or_remove(pd.DataFrame({"model": ["a"], "risk": [0.1]}), path, index=False)
    assert pd.read_csv(path)["risk"].tolist() == [0.1]
    for nothing in (None, pd.DataFrame()):
        path.write_text("model,risk\nold,0.9\n")
        _write_or_remove(nothing, path, index=False)
        assert not path.exists()
    archived = sorted(tmp_path.glob("superseded/*/privacy_attacks.csv"))
    assert len(archived) == 2
    assert all(p.read_text() == "model,risk\nold,0.9\n" for p in archived)
    _write_or_remove(None, path)  # nothing to remove: no error
