# Copyright 2026 KharonByte
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Regression tests for Gaussian default state selection after deletion."""

import numpy as np
import pytest

import strawberryfields as sf
from strawberryfields.backends import load_backend


@pytest.mark.gaussian
@pytest.mark.parametrize("hbar", [0.5, 2.0])
def test_gaussian_default_state_uses_active_physical_slots(monkeypatch, hbar):
    """Both the first and second moments must correspond to the returned labels."""
    monkeypatch.setattr(sf, "hbar", hbar)
    amplitudes = np.array([0.25, 0.125, 0.75])
    q_variances = np.array([1.0, 1.0, 0.25])
    p_variances = np.array([1.0, 1.0, 4.0])

    def circuit(num_modes):
        backend = load_backend("gaussian")
        backend.begin_circuit(num_modes)
        backend.squeeze(np.log(2.0), 0.0, 2)
        for mode, amplitude in enumerate(amplitudes):
            backend.displacement(amplitude, 0.0, mode)
        return backend

    def check(state, ids):
        assert state.num_modes == len(ids)
        assert state.mode_names == {i: f"q[{j}]" for i, j in enumerate(ids)}
        mean = np.r_[np.sqrt(2 * hbar) * amplitudes[ids], np.zeros(len(ids))]
        cov = (hbar / 2) * np.diag(np.r_[q_variances[ids], p_variances[ids]])
        assert state.means().shape == (2 * len(ids),)
        assert state.cov().shape == (2 * len(ids), 2 * len(ids))
        np.testing.assert_allclose(state.means(), mean, atol=1e-12, rtol=0)
        np.testing.assert_allclose(state.cov(), cov, atol=1e-12, rtol=0)

    interior = circuit(3)
    check(interior.state(), [0, 1, 2])
    check(interior.state([2, 0]), [2, 0])
    trailing = circuit(4)
    trailing.del_mode([3])
    check(trailing.state(), [0, 1, 2])

    interior.del_mode([1])
    check(interior.state(), [0, 2])
    interior.del_mode([0])
    check(interior.state(), [2])
    interior.del_mode([2])
    check(interior.state(), [])
