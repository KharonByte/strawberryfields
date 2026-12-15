# Copyright 2019 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""Unit tests for the states.py submodule"""

"""Regression tests for Bosonic state-selection labels."""

import numpy as np
import pytest

import strawberryfields as sf
from strawberryfields import ops
from strawberryfields.backends import load_backend
from strawberryfields.backends.states import BaseBosonicState


@pytest.mark.bosonic
@pytest.mark.parametrize("route", ["backend", "engine"])
def test_bosonic_state_selection_keeps_values_with_mode_names(monkeypatch, route):
    """Selection order must not attach an observable to the wrong physical register."""
    monkeypatch.setattr(sf, "hbar", 2.0)

    if route == "backend":
        backend = load_backend("bosonic")
        backend.begin_circuit(2)
        backend.squeeze(np.log(2) / 2, np.pi / 2, 1)
        backend.displacement(0.25, 0.0, 0)
        backend.displacement(0.75, np.pi / 2, 1)
        select = backend.state
    else:

        def select(modes):
            prog = sf.Program(2)
            with prog.context as q:
                ops.Sgate(np.log(2) / 2, np.pi / 2) | q[1]
                ops.Dgate(0.25, 0.0) | q[0]
                ops.Dgate(0.75, np.pi / 2) | q[1]
            return sf.Engine("bosonic").run(prog, modes=modes).state

    reverse = [1, 0]
    for modes in (None, [0, 1], [0], [1], reverse):
        state = select(modes)
        ids = [0, 1] if modes is None else sorted(modes)
        assert isinstance(state, BaseBosonicState)
        assert state.num_modes == len(ids)
        assert state.mode_names == {i: f"q[{j}]" for i, j in enumerate(ids)}
        actual = state.displacement()
        assert actual.shape == (len(ids),)
        expected = np.array([0.25, 0.75j])[ids]
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        # In x0,p0,x1,p1 order the squeezed mode has variances 5/4
        # and symmetrized x-p covariance -3/4 at hbar=2.
        cov = np.eye(4)
        cov[2:, 2:] = [[1.25, -0.75], [-0.75, 1.25]]
        axes = [2 * mode + quadrature for mode in ids for quadrature in (0, 1)]
        expected_cov = cov[np.ix_(axes, axes)][None, :, :]
        assert state.covs().shape == expected_cov.shape
        np.testing.assert_allclose(state.covs(), expected_cov, atol=1e-12, rtol=0)
    assert reverse == [1, 0]


@pytest.mark.bosonic
def test_bosonic_direct_scalar_and_empty_selectors():
    """Scalar, empty, and no-active-mode requests keep their existing meanings."""
    backend = load_backend("bosonic")
    backend.begin_circuit(2)
    assert backend.state(1).mode_names == backend.state([1]).mode_names == {0: "q[1]"}
    explicit_empty = backend.state([])
    assert explicit_empty.num_modes == 0
    assert explicit_empty.mode_names == {}

    backend.begin_circuit(0)
    default_empty = backend.state()
    assert default_empty.num_modes == 0
    assert default_empty.mode_names == {}
