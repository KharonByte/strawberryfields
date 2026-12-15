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
r"""Integration tests for frontend measurement"""

import pytest

import numpy as np

import strawberryfields as sf
from strawberryfields import ops


class TestMeasurement:
    """Test that measurements work correctly from the frontend"""

    @pytest.mark.backends("fock", "tf")
    def test_fock_measurement(self, setup_eng, tol):
        """Test Fock measurements return expected results"""
        eng, prog = setup_eng(2)
        n = [2, 1]

        with prog.context as q:
            ops.Fock(n[0]) | q[0]
            ops.Fock(n[1]) | q[1]
            ops.MeasureFock() | q

        eng.run(prog)
        assert np.all(q[0].val == n[0])
        assert np.all(q[1].val == n[1])

        # Fock measurements put the modes into vacuum state
        assert np.all(eng.backend.is_vacuum(tol))

    @pytest.mark.backends("gaussian", "bosonic")
    def test_heterodyne(self, setup_eng, tol):
        """Test heterodyne measurements return expected results"""
        eng, prog = setup_eng(2)
        a0 = 0.44643
        phi0 = -0.2721457
        a1 = 0.200998
        phi1 = 1.47112755

        with prog.context as q:
            ops.Coherent(a0, phi0) | q[0]
            ops.Coherent(a1, phi1) | q[1]
            ops.MeasureHD | q[0]
            ops.MeasureHD | q[1]

        eng.run(prog)

        # Heterodyne measurements put the modes into vacuum state
        assert eng.backend.is_vacuum(tol)


class TestPostselection:
    """Measurement tests that include post-selection"""

    def test_homodyne(self, setup_eng, tol):
        """Test that homodyne detection on a TMS state
        returns post-selected value."""
        x = 0.2
        r = 5

        eng, prog = setup_eng(2)

        with prog.context as q:
            ops.S2gate(r) | q
            ops.MeasureHomodyne(0, select=x) | q[0]

        eng.run(prog)
        assert np.allclose(q[0].val, x, atol=tol, rtol=0)

    @pytest.mark.backends("gaussian", "bosonic")
    def test_heterodyne(self, setup_eng, tol):
        """Test that heterodyne detection on a TMS state
        returns post-selected value."""
        alpha = 0.43 - 0.12j
        r = 5

        eng, prog = setup_eng(2)

        with prog.context as q:
            ops.S2gate(r) | q
            ops.MeasureHeterodyne(select=alpha) | q[0]

        eng.run(prog)
        assert np.allclose(q[0].val, alpha, atol=tol, rtol=0)

    @pytest.mark.backends("gaussian", "bosonic")
    @pytest.mark.parametrize("alpha", [0, 0.43, -0.12j, 0.25 - 0.15j])
    @pytest.mark.parametrize("mode", [0, 1])
    @pytest.mark.parametrize("hbar_value", [1.0, 2.0])
    def test_heterodyne_conditional_state(self, setup_eng, monkeypatch, alpha, mode, hbar_value):
        """Postselection on a two-mode squeezed vacuum leaves the correct coherent state."""
        monkeypatch.setattr(sf, "hbar", hbar_value)
        eng, prog = setup_eng(2)
        r, phi = 0.7, 0.3

        with prog.context as q:
            ops.S2gate(r, phi) | q
            ops.MeasureHeterodyne(select=alpha) | q[mode]

        result = eng.run(prog)
        # Projecting sum_n (exp(i*phi)*tanh(r))**n |n,n> onto <alpha|
        # leaves |exp(i*phi)*tanh(r)*conj(alpha)> in the unmeasured mode.
        expected = [0j, 0j]
        expected[1 - mode] = np.exp(1j * phi) * np.tanh(r) * np.conj(alpha)
        assert np.allclose(q[mode].val, alpha, atol=1e-12, rtol=0)
        assert np.allclose(result.samples, [[alpha]], atol=1e-12, rtol=0)
        # This also checks that the measured mode was reset to vacuum.
        assert np.allclose(result.state.fidelity_coherent(expected), 1, atol=1e-10, rtol=0)

    @pytest.mark.backends("fock", "tf")
    def test_measure_fock(self, setup_eng, cutoff, batch_size):
        """Test that Fock post-selection on Fock states
        exiting one arm of a beamsplitter results in conservation
        of photon number in the other."""
        total_photons = cutoff - 1
        for n in range(cutoff):
            eng, prog = setup_eng(2)
            with prog.context as q:
                ops.Fock(n) | q[0]
                ops.Fock(total_photons - n) | q[1]
                ops.BSgate() | q
                ops.MeasureFock(select=n // 2) | q[0]
                ops.MeasureFock() | q[1]

            eng.run(
                prog
            )  # FIXME measurements above commute, but they should not since the postselection may fail if the other one is performed first!
            photons_out = sum([i.val for i in q])

            if batch_size is not None:
                assert np.all(photons_out == np.tile(total_photons, batch_size))
            else:
                assert np.all(photons_out == total_photons)

    @pytest.mark.backends("fock")
    def test_impossible_fock_postselection_preserves_state(self, setup_eng):
        """Selecting vacuum from a one-photon state leaves the photon in the live backend."""
        eng, prog = setup_eng(1)
        with prog.context as q:
            ops.Fock(1) | q[0]
            ops.MeasureFock(select=0) | q[0]

        with pytest.raises(ZeroDivisionError, match="Measurement has zero probability"):
            eng.run(prog)

        assert eng.backend.state().fock_prob([1]) == 1

    @pytest.mark.backends("gaussian", "fock")
    @pytest.mark.parametrize("cutoff", [48], indirect=True)
    def test_embed_graph(self, setup_eng, hbar, state_moments):
        """Test that an embedded graph has the right total mean photon number."""

        eng, prog = setup_eng(2)
        A = np.array([[0.0, 1.0], [1.0, 0.0]])
        n_mean_per_mode = 1
        with prog.context as q:
            ops.GraphEmbed(A, n_mean_per_mode) | (q[0], q[1])

        state = eng.run(prog).state
        if eng.backend_name == "gaussian":
            cov = state.cov()
        else:
            assert bool(state.is_pure) == eng.backend_options["pure"]
            means, cov = state_moments(state)
            np.testing.assert_allclose(means, 0, atol=1e-8, rtol=0)
        n_mean_tot = np.trace(cov / (hbar / 2) - np.identity(4)) / 4
        expected = 2 * n_mean_per_mode
        assert np.allclose(n_mean_tot, expected)

    @pytest.mark.backends("gaussian")
    def test_coherent_state_has_photons(self, setup_eng, hbar):
        """Test that a coherent state with a mean photon number of 4 and sampled 100 times will produce photons"""
        shots = 100
        eng, prog = setup_eng(1)
        alpha = 2
        with prog.context as q:
            ops.Coherent(alpha) | q[0]
            ops.MeasureFock() | q[0]
        state = eng.run(prog).state
        samples = np.asarray(eng.run(prog, shots=shots).samples)

        assert samples.shape == (shots, 1)
        assert samples.dtype.kind in "iuf"
        assert np.all(np.isfinite(samples))
        assert np.all(samples >= 0)
        assert np.all(samples == np.floor(samples))
        assert np.any(samples > 0)


@pytest.mark.parametrize(
    "samples, valid",
    [
        pytest.param(np.arange(100).reshape(100, 1) % 5, True, id="integer-counts"),
        pytest.param((np.arange(100).reshape(100, 1) % 5).astype(float), True, id="float-counts"),
        pytest.param(np.zeros((100, 1), dtype=int), False, id="all-zero"),
        pytest.param(np.empty((0, 1), dtype=int), False, id="empty"),
        pytest.param(np.ones((99, 1), dtype=int), False, id="missing-shot"),
        pytest.param(np.ones((1, 100), dtype=int), False, id="transposed"),
        pytest.param(np.ones(100, dtype=int), False, id="flat"),
        pytest.param(np.ones((100, 1, 1), dtype=int), False, id="extra-axis"),
        pytest.param(np.full((100, 1), -1), False, id="negative"),
        pytest.param(np.full((100, 1), 0.5), False, id="fractional"),
        pytest.param(np.full((100, 1), np.nan), False, id="nan"),
        pytest.param(np.full((100, 1), np.inf), False, id="infinite"),
        pytest.param(np.ones((100, 1), dtype=complex), False, id="complex"),
        pytest.param(np.ones((100, 1), dtype=object), False, id="object"),
        pytest.param(np.ones((100, 1), dtype=bool), False, id="boolean"),
        pytest.param(None, False, id="missing-samples"),
    ],
)
def test_coherent_photon_sample_assertion(samples, valid):
    """The caller must check the second Result's sample axes and photon counts."""
    from strawberryfields.result import Result

    calls = []

    class SampleEngine:
        def run(self, program, **kwargs):
            calls.append((program, kwargs))
            # A valid preliminary result cannot hide invalid 100-shot samples.
            output = np.ones((1, 1), dtype=int) if len(calls) == 1 else samples
            return Result({"output": [output]})

    eng = SampleEngine()
    prog = sf.Program(1)

    def setup_eng(modes):
        assert modes == 1
        return eng, prog

    check = TestPostselection().test_coherent_state_has_photons
    if valid:
        check(setup_eng, sf.hbar)
    else:
        with pytest.raises(AssertionError):
            check(setup_eng, sf.hbar)
    assert calls == [(prog, {}), (prog, {"shots": 100})]


class TestDarkCounts:
    @pytest.mark.backends("fock", "tf")
    @pytest.mark.parametrize("dark_counts", [[4, 2], [3, 0], [0, 6]])
    def test_fock_darkcounts_two_modes(self, dark_counts, setup_eng, monkeypatch, batch_size):
        """Test Fock measurements return expected results with dark counts on all detectors"""
        with monkeypatch.context() as m:
            # add the number of dark counts instead of sampling from a poisson distribution
            m.setattr(np.random, "poisson", lambda dc, shape: dc * np.ones(shape, dtype=int))

            eng, prog = setup_eng(2)
            n = [2, 1]

            with prog.context as q:
                ops.Fock(n[0]) | q[0]
                ops.Fock(n[1]) | q[1]
                ops.MeasureFock(dark_counts=dark_counts) | q

            result = eng.run(prog)
            expected = np.array([[n[0] + dark_counts[0], n[1] + dark_counts[1]]])
            if batch_size:
                expected = np.broadcast_to(expected, (batch_size, 1, 2))
            np.testing.assert_array_equal(result.samples, expected)
            np.testing.assert_array_equal(
                np.asarray(q[0].val).reshape(-1), expected[..., 0].reshape(-1)
            )
            np.testing.assert_array_equal(
                np.asarray(q[1].val).reshape(-1), expected[..., 1].reshape(-1)
            )

    @pytest.mark.backends("fock", "tf")
    @pytest.mark.parametrize("dark_counts", [[4], 6, 0, [0]])
    def test_fock_darkcounts_single_mode(self, dark_counts, setup_eng, monkeypatch, batch_size):
        """Test Fock measurements return expected results with dark counts on one detector"""
        with monkeypatch.context() as m:
            m.setattr(np.random, "poisson", lambda dc, shape: dc * np.ones(shape, dtype=int))

            eng, prog = setup_eng(2)
            n = [2, 1]

            with prog.context as q:
                ops.Fock(n[0]) | q[0]
                ops.Fock(n[1]) | q[1]
                ops.MeasureFock(dark_counts=dark_counts) | q[0]
                ops.MeasureFock() | q[1]

            result = eng.run(prog)

            if isinstance(dark_counts, int):
                dark_counts = [dark_counts]

            expected = np.array([[n[0] + dark_counts[0], n[1]]])
            if batch_size:
                expected = np.broadcast_to(expected, (batch_size, 1, 2))
            np.testing.assert_array_equal(result.samples, expected)
            np.testing.assert_array_equal(
                np.asarray(q[0].val).reshape(-1), expected[..., 0].reshape(-1)
            )
            np.testing.assert_array_equal(
                np.asarray(q[1].val).reshape(-1), expected[..., 1].reshape(-1)
            )

    @pytest.mark.backends("fock", "tf")
    def test_distinct_fock_inputs_dark_counts(self, setup_eng, batch_size, monkeypatch):
        """Detector results must not be copied from one batch member into another."""
        count = batch_size or 1
        n0 = np.arange(count) % 3 + 1
        n1 = np.arange(count)[::-1] % 3 + 1
        monkeypatch.setattr(np.random, "poisson", lambda dc, shape: dc * np.ones(shape, dtype=int))
        eng, prog = setup_eng(2)
        with prog.context as q:
            ops.Fock(n0 if batch_size else n0[0]) | q[0]
            ops.Fock(n1 if batch_size else n1[0]) | q[1]
            ops.MeasureFock(dark_counts=[2, 0]) | q
        result = eng.run(prog)
        expected = np.stack([n0 + 2, n1], axis=-1)[:, None, :]
        if not batch_size:
            expected = expected[0]
        np.testing.assert_array_equal(result.samples, expected)
        np.testing.assert_array_equal(
            np.asarray(q[0].val).reshape(-1), expected[..., 0].reshape(-1)
        )
        np.testing.assert_array_equal(
            np.asarray(q[1].val).reshape(-1), expected[..., 1].reshape(-1)
        )

    @pytest.mark.backends("fock", "tf")
    @pytest.mark.parametrize("dark_counts", [[3], 6, [4, 2, 1]])
    def test_fock_darkcounts_errors(self, dark_counts, setup_eng):
        """Test Fock measurements errors when applying dark counts to more/less detectors than measured"""

        eng, prog = setup_eng(2)
        n = [2, 1]

        with prog.context as q:
            ops.Fock(n[0]) | q[0]
            ops.Fock(n[1]) | q[1]
            ops.MeasureFock(dark_counts=dark_counts) | q

        with pytest.raises(
            ValueError,
            match="The number of dark counts must be equal to the number of measured modes",
        ):
            eng.run(prog)

    @pytest.mark.backends("fock")
    def test_fock_darkcounts_with_postselection(self, setup_eng):
        """Test Fock measurements error when using dark counts together with post-selection"""

        eng, prog = setup_eng(2)
        n = [2, 1]

        with prog.context as q:
            ops.Fock(n[0]) | q[0]
            ops.Fock(n[1]) | q[1]
            with pytest.raises(
                NotImplementedError,
                match="Post-selection cannot be used together with dark counts",
            ):
                ops.MeasureFock(select=1, dark_counts=2) | q


@pytest.mark.gaussian
@pytest.mark.parametrize("select", [None, 0, 1, [0], [1]])
@pytest.mark.parametrize("shots", [1, 2])
def test_gaussian_threshold_selection_contract(monkeypatch, select, shots):
    """Reject unsupported selection before sampling; retain unselected dispatch.

    Scalar frontend selections are supported and normalized to sequences before
    backend dispatch, including zero-valued selections.
    This controlled sampler checks the API, not the detector distribution.
    """
    import warnings

    import strawberryfields as sf
    from strawberryfields import ops
    from strawberryfields.backends.gaussianbackend import backend as gaussian

    monkeypatch.setattr(sf, "hbar", 1.7)
    preparation = sf.Program(2)
    with preparation.context as q:
        ops.Sgate(0.2, 0.3) | q[0]
        ops.Sgate(0.1, -0.4) | q[1]
        ops.Dgate(0.23, 0.4) | q[0]
        ops.Dgate(0.17, -0.2) | q[1]
        ops.BSgate(0.31, 0.27) | (q[0], q[1])
    engine = sf.Engine("gaussian")
    engine.run(preparation)
    backend = engine.backend
    modes = [1, 0] if select is None else [1]
    indices = modes + [m + 2 for m in modes]
    expected_mean = backend.circuit.smeanxp()[indices]
    expected_cov = backend.circuit.scovmatxp()[np.ix_(indices, indices)]
    value = select[0] if isinstance(select, list) else select
    output = (
        np.array([[0, 1], [1, 0]])[:shots]
        if select is None
        else np.full((shots, 1), 1 - value, dtype=int)
    )
    calls = []

    def sampler(**kwargs):
        calls.append(kwargs)
        return output.copy()

    def snapshot():
        state = backend.state()
        return [
            backend.circuit.mean.copy(),
            backend.circuit.nmat.copy(),
            backend.circuit.mmat.copy(),
            np.array(backend.circuit.active),
            state.means().copy(),
            state.cov().copy(),
        ]

    monkeypatch.setattr(gaussian, "torontonian_sample_state", sampler)
    before = snapshot()
    program = sf.Program(preparation)
    with program.context as q:
        ops.MeasureThreshold(select=select) | tuple(q[m] for m in modes)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if select is not None:
            with pytest.raises(
                NotImplementedError, match="Post-selection|has not been implemented"
            ):
                engine.run(program, shots=shots).samples
            assert not calls
            assert not caught
        else:
            result = engine.run(program, shots=shots).samples
            np.testing.assert_array_equal(result, output[:, ::-1])
            assert len(calls) == 1
            assert calls[0]["samples"] == shots
            np.testing.assert_array_equal(calls[0]["mu"], expected_mean)
            np.testing.assert_array_equal(calls[0]["cov"], expected_cov)
            assert len(caught) == (shots == 2)
            if shots == 2:
                assert str(caught[0].message) == (
                    "Cannot simulate non-Gaussian states. "
                    "Conditional state after Threshold measurement has not been updated."
                )
    for initial, final in zip(before, snapshot()):
        np.testing.assert_array_equal(final, initial)
    assert sf.hbar == backend.state().hbar == 1.7
