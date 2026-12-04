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

"""Temporary runtime probes for coverage audit #26. Diagnostic only."""

import json

import numpy as np
import pytest

import strawberryfields as sf
from strawberryfields import ops
from strawberryfields.backends import load_backend


def _observe(call):
    try:
        value = call()
    except Exception as exc:
        return {"error": type(exc).__name__}
    if value is None:
        return None
    data = np.asarray(value)
    return {"shape": list(data.shape), "real": data.real.tolist(), "imag": data.imag.tolist()}


def _fock_observables(state):
    return {
        "names": state.mode_names,
        "is_pure": bool(state.is_pure),
        "data": _observe(lambda: state.data),
        "ket": _observe(state.ket),
        "dm": _observe(state.dm),
        "trace": _observe(state.trace),
        "p0": _observe(lambda: state.fock_prob([0])),
        "p1": _observe(lambda: state.fock_prob([1])),
        "all_prob": _observe(state.all_fock_probs),
    }


@pytest.mark.fock
@pytest.mark.parametrize("route", ["backend", "engine"])
def test_audit26_fock_marginal(monkeypatch, record_property, route):
    monkeypatch.setattr(sf, "hbar", 2.0)
    ket = np.array([[0, 0.5], [np.sqrt(0.75), 0]])
    rho = np.einsum("ab,cd->acbd", ket, ket)
    mixed = load_backend("fock")
    mixed.begin_circuit(2, cutoff_dim=2, pure=False)
    mixed.prepare_dm_state(rho, [0, 1])

    if route == "backend":
        pure = load_backend("fock")
        pure.begin_circuit(2, cutoff_dim=2, pure=True)
        pure.prepare_ket_state(ket, [0, 1])
        select = pure.state
    else:

        def select(modes=None):
            prog = sf.Program(2)
            with prog.context as q:
                ops.Ket(ket) | (q[0], q[1])
            eng = sf.Engine("fock", backend_options={"cutoff_dim": 2, "pure": True})
            return eng.run(prog, modes=modes).state

    full = select()
    rows = []
    for mode in (0, 1):
        selected = select([mode])
        control = mixed.state([mode])
        rows.append(
            {
                "mode": mode,
                "reference": _observe(lambda: full.reduced_dm([mode])),
                "selected": _fock_observables(selected),
                "density_control": _fock_observables(control),
            }
        )
    record_property("audit26_observations", json.dumps(rows, sort_keys=True))
    assert full.is_pure
    for row, weights in zip(rows, ([0.25, 0.75], [0.75, 0.25])):
        selected, control = row["selected"], row["density_control"]
        expected = np.diag(weights)
        np.testing.assert_allclose(row["reference"]["real"], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(control["dm"]["real"], expected, atol=1e-12, rtol=0)
        assert not control["is_pure"] and control["ket"] is None
        assert np.isclose(control["trace"]["real"], 1.0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            [control["p0"]["real"], control["p1"]["real"]], weights, atol=1e-12, rtol=0
        )
        assert selected["names"] == {0: f"q[{row['mode']}]"}
        assert not selected["is_pure"], selected
        assert selected["ket"] is None
        np.testing.assert_allclose(selected["dm"]["real"], expected, atol=1e-12, rtol=0)
        assert np.isclose(selected["trace"]["real"], 1.0, atol=1e-12, rtol=0)
        assert selected["p0"]["shape"] == selected["p1"]["shape"] == []
        np.testing.assert_allclose(
            [selected["p0"]["real"], selected["p1"]["real"]], weights, atol=1e-12, rtol=0
        )


@pytest.mark.bosonic
@pytest.mark.parametrize("route", ["backend", "engine"])
def test_audit26_bosonic_name_value_pairing(monkeypatch, record_property, route):
    monkeypatch.setattr(sf, "hbar", 2.0)
    if route == "backend":
        backend = load_backend("bosonic")
        backend.begin_circuit(2)
        backend.displacement(0.25, 0.0, 0)
        backend.displacement(0.75, np.pi / 2, 1)
        select = backend.state
    else:

        def select(modes):
            prog = sf.Program(2)
            with prog.context as q:
                ops.Dgate(0.25, 0.0) | q[0]
                ops.Dgate(0.75, np.pi / 2) | q[1]
            return sf.Engine("bosonic").run(prog, modes=modes).state

    observations = {}
    for modes in (None, [0, 1], [1, 0], [0], [1]):
        state = select(modes)
        observations[str(modes)] = {
            label: [float(alpha.real), float(alpha.imag)]
            for idx, label in state.mode_names.items()
            for alpha in state.displacement([idx])
        }
    record_property("audit26_observations", json.dumps(observations, sort_keys=True))
    expected = {"q[0]": [0.25, 0], "q[1]": [0, 0.75]}
    for key in ("None", "[0, 1]", "[0]", "[1]", "[1, 0]"):
        seen = observations[key]
        names = {"q[0]"} if key == "[0]" else {"q[1]"} if key == "[1]" else set(expected)
        assert set(seen) == names
        for label in names:
            np.testing.assert_allclose(seen[label], expected[label], atol=1e-12, rtol=0)


@pytest.mark.gaussian
def test_audit26_gaussian_default_after_deletion(monkeypatch, record_property):
    monkeypatch.setattr(sf, "hbar", 2.0)

    def state_pairing(n, removed):
        backend = load_backend("gaussian")
        backend.begin_circuit(n)
        for mode, displacement in enumerate((0.25, 0.125, 0.75)):
            backend.displacement(displacement, 0.0, mode)
        if removed is not None:
            backend.del_mode([removed])
        state = backend.state()
        means = state.means()
        return {
            label: [float(means[i]), float(means[i + state.num_modes])]
            for i, label in state.mode_names.items()
        }

    observations = {
        "before": state_pairing(3, None),
        "trailing": state_pairing(4, 3),
        "interior": state_pairing(3, 1),
    }
    record_property("audit26_observations", json.dumps(observations, sort_keys=True))
    expected = {"q[0]": [0.5, 0.0], "q[1]": [0.25, 0.0], "q[2]": [1.5, 0.0]}
    assert observations["before"] == observations["trailing"] == expected
    assert observations["interior"] == {k: v for k, v in expected.items() if k != "q[1]"}
