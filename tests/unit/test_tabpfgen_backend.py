"""Unit tests for synthdata.generation.tabpfgen_backend's custom labelling."""

import numpy as np
import pytest

pytestmark = pytest.mark.unit


def test_sgld_labels_come_from_the_nearest_train_row():
    pytest.importorskip("tabpfgen")
    from synthdata.generation.tabpfgen_backend import TabPFGenSGLDLabels

    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    y = np.repeat([0, 1, 2], 20)
    x = centers[y] + rng.normal(scale=0.5, size=(60, 3))

    np.random.seed(0)
    x_syn, y_syn = TabPFGenSGLDLabels(n_sgld_steps=0, device="cpu").generate_classification(
        x, y, n_samples=30
    )
    # With no SGLD steps each row stays next to the train row it started from.
    brute = y[np.argmin(((x_syn[:, None, :] - x[None, :, :]) ** 2).sum(-1), axis=1)]
    np.testing.assert_array_equal(y_syn, brute)
    assert sorted(set(y_syn)) == [0, 1, 2]


def test_untuned_steps_are_capped_at_the_searched_top():
    pytest.importorskip("tabpfgen")
    from synthdata.config import HPOConfig
    from synthdata.generation.tabpfgen_backend import CUSTOM_DEFAULTS, capped_params

    name = "tabpfgen_standard"
    short = HPOConfig(epoch_ranges={name: [100, 500, 100]})
    # No setting: the library default (1000 steps) is what gets capped.
    for empty in ({}, None):
        assert capped_params(empty, name, short) == {"n_sgld_steps": 500}
        assert capped_params(empty, name, HPOConfig()) == {}
    assert capped_params(CUSTOM_DEFAULTS, name, short) == {
        "n_sgld_steps": 500,
        "sgld_noise_scale": 0.1,
    }
    # The config sets no limit, so its own longer training stands.
    assert capped_params({"n_sgld_steps": 5000}, name, HPOConfig()) == {"n_sgld_steps": 5000}
