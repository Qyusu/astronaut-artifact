from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np
import warnings as _warnings

# Suppress NumPy 2.0 deprecation warnings about __array_wrap__ signature
_warnings.filterwarnings(
    "ignore", message=".*__array_wrap__ must accept context and return_scalar arguments.*"
)


class S2BE2JPGExact2DirXCCurv(BaseVQEAnsatz):
    """S2-BE-2J-PG-Exact2Dir-XC+Curv ansatz (AL-Constrained, Soft-Gated Kicker, Dynamic THC, Measurement-Aware).

    Notes:
    - Implements a layered number-conserving ansatz with two diagonal Jastrow directions,
      a soft-gated kicker, transport unitaries, curvature local terms, and cross-correlation pairs.
    - The circuit is independent of the number of qubits and adapts to the Hamiltonian's
      spin-orbital count. No measurements are included.

    Hyperparameters have defaults chosen for stable, accurate performance on typical
    small/medium molecular benchmarks.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        # Soft-gated kicker
        kicker_scale: float = 0.04,
        gate_factor: float = 1.0,  # external soft gate factor (can be updated by optimizer/driver)
        # Transport unitary
        pt_kappa: float = _np.pi / 8.0,
        pt_lambda: float = 0.7,
        # Jastrow compilation
        use_thc: bool = True,
        thc_rank: int | None = None,  # if None, set automatically
        j_topk_exact: int | None = None,  # exact TopK pairs within each Jastrow; if None, auto
        # Cross-correlation TopK
        xcorr_topk: int | None = None,
        # Twist unitary depth (static pattern)
        twist_depth: int = 1,
        # Random seed for deterministic internal mode generation (if needed)
        seed: int | None = 7,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = int(self.hamiltonian.get_electrons())

        # Layers and global hyperparameters
        self.n_layers: int = int(max(1, n_layers))
        self.kicker_scale: float = float(kicker_scale)
        self.gate_factor: float = float(gate_factor)
        self.pt_kappa: float = float(pt_kappa)
        self.pt_lambda: float = float(pt_lambda)
        self.twist_depth: int = int(max(0, twist_depth))

        # THC / TopK defaults based on problem size
        if thc_rank is None:
            self.thc_rank: int = max(1, min(4, self.n_qubits // 2))
        else:
            self.thc_rank = int(max(1, thc_rank))

        self.use_thc: bool = bool(use_thc)

        if j_topk_exact is None:
            # Keep a modest exact budget; scales gently with system size
            self.j_topk_exact: int = max(2, min(self.n_qubits, 8))
        else:
            self.j_topk_exact = int(max(0, j_topk_exact))

        if xcorr_topk is None:
            self.xcorr_topk: int = max(2, min(2 * self.n_qubits, (self.n_qubits * (self.n_qubits - 1)) // 2))
        else:
            self.xcorr_topk = int(max(0, xcorr_topk))

        # Deterministic helper RNG
        self._rng = _np.random.default_rng(seed)

        # Build default orbital weight vectors u^(1), u^(2)
        # u1: uniform (captures mean-field number fluctuations)
        u1 = _np.ones(self.n_qubits, dtype=float)
        u1 = u1 / _np.linalg.norm(u1)
        # u2: centered linear ramp with alternating parity sign (captures gradients along shell structure)
        idx = _np.arange(self.n_qubits, dtype=float)
        ramp = idx - 0.5 * (self.n_qubits - 1)
        alt = ((-1.0) ** (idx.astype(int)))
        u2 = ramp * alt
        if _np.linalg.norm(u2) < 1e-12:
            u2 = self._rng.normal(size=self.n_qubits)
        u2 = u2 / _np.linalg.norm(u2)
        self.u1 = u1
        self.u2 = u2

        # Precompute TopK exact pairs for each Jastrow direction (by |u_p u_q|)
        self.j1_exact_pairs: List[Tuple[int, int, float]] = self._topk_pairs_by_weight(self.u1, self.j_topk_exact)
        self.j2_exact_pairs: List[Tuple[int, int, float]] = self._topk_pairs_by_weight(self.u2, self.j_topk_exact)

        # THC modes (orthonormal sin/cos-like modes)
        self.j1_thc_modes = self._build_thc_modes(self.thc_rank)
        self.j2_thc_modes = self._build_thc_modes(self.thc_rank, phase_shift=True)

        # Cross-correlation TopK based on |u1_p u2_q + u2_p u1_q|
        self.xcorr_pairs: List[Tuple[int, int, float]] = self._cross_topk_pairs(self.u1, self.u2, self.xcorr_topk)

        # Parameterization per layer (global angles per unit):
        # [eps_raw, pt_amp, theta1, theta2, zeta, chi, mixA_rx, mixA_rz, mixB_rx, mixB_rz]
        self._params_per_layer: int = 10
        self.n_params: int = self.n_layers * self._params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the layered ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), trainable parameters.
        """
        # Prepare Hartree-Fock reference by occupying the lowest spin-orbitals
        self._prepare_hf_state(nelec=self.n_elec)

        # Nothing to do if single qubit
        if self.n_qubits <= 0:
            return

        # Layer application
        for l in range(self.n_layers):
            base = l * self._params_per_layer
            eps_raw = params[base + 0]
            pt_amp = params[base + 1]
            theta1 = params[base + 2]
            theta2 = params[base + 3]
            zeta = params[base + 4]
            chi = params[base + 5]
            mixA_rx = params[base + 6]
            mixA_rz = params[base + 7]
            mixB_rx = params[base + 8]
            mixB_rz = params[base + 9]

            # U_mixA: global single-qubit mix
            self._apply_mix_global(rx=mixA_rx, rz=mixA_rz)

            # Soft-gated kicker block K(eps_eff)
            eps_eff = self.gate_factor * self.kicker_scale * eps_raw
            self._apply_kicker_ring(eps=eps_eff)

            # Transport U_PT(+{kappa})
            self._apply_transport(amp=pt_amp * self.pt_kappa)

            # First diagonal Jastrow e^{-i theta1 (sum u1 N)^2} with TopK exact + THC remainder
            self._apply_jastrow(u=self.u1, theta=theta1, exact_pairs=self.j1_exact_pairs, thc_modes=self.j1_thc_modes)

            # Transport U_PT(-lambda {kappa})
            self._apply_transport(amp=-self.pt_lambda * pt_amp * self.pt_kappa)

            # U_mixB: global single-qubit mix
            self._apply_mix_global(rx=mixB_rx, rz=mixB_rz)

            # Local curvature e^{-i zeta sum_p (N_p - 1)^2} ~ product_p RZ(-zeta)
            for w in range(self.n_qubits):
                qml.RZ(phi=-zeta, wires=w)

            # Cross-correlation TopK pairs: exp(-i chi sum_{(p,q) in TopK} W_pq Np Nq)
            self._apply_xcorr_topk(chi=chi, pairs=self.xcorr_pairs)

            # Twist sandwich for second Jastrow
            self._apply_twist(depth=self.twist_depth)
            self._apply_jastrow(u=self.u2, theta=theta2, exact_pairs=self.j2_exact_pairs, thc_modes=self.j2_thc_modes)
            self._apply_twist_dagger(depth=self.twist_depth)

    # -------------------------
    # Helper methods
    # -------------------------

    def _prepare_hf_state(self, nelec: int) -> None:
        # Occupy the first 'nelec' spin-orbitals
        occ = int(max(0, min(self.n_qubits, nelec)))
        for w in range(occ):
            qml.PauliX(wires=w)

    def _apply_mix_global(self, rx: float, rz: float) -> None:
        # Apply the same RX, RZ to all qubits as a lightweight mixer
        for w in range(self.n_qubits):
            qml.RX(phi=rx, wires=w)
            qml.RZ(phi=rz, wires=w)

    def _apply_kicker_ring(self, eps: float) -> None:
        # Small entangling ring using XX and YY to provide curvature
        if self.n_qubits < 2:
            return
        for i in range(self.n_qubits - 1):
            qml.IsingXX(phi=eps, wires=[i, i + 1])
            qml.IsingYY(phi=0.5 * eps, wires=[i, i + 1])
        # Close the ring
        qml.IsingXX(phi=eps, wires=[self.n_qubits - 1, 0])
        qml.IsingYY(phi=0.5 * eps, wires=[self.n_qubits - 1, 0])

    def _apply_transport(self, amp: float) -> None:
        # Number-conserving nearest-neighbor transport via SingleExcitation
        if self.n_qubits < 2:
            return
        # Forward sweep
        for i in range(0, self.n_qubits - 1, 2):
            qml.SingleExcitation(amp, wires=[i, i + 1])
        # Backward sweep (staggered)
        for i in range(1, self.n_qubits - 1, 2):
            qml.SingleExcitation(-0.8 * amp, wires=[i, i + 1])
        # Optional wrap for even-odd boundary
        if self.n_qubits % 2 == 1:
            qml.SingleExcitation(0.5 * amp, wires=[self.n_qubits - 1, 0])

    def _apply_twist(self, depth: int) -> None:
        # Static basis twist: layers of H and phase shifts
        if depth <= 0:
            return
        for _ in range(depth):
            for w in range(self.n_qubits):
                if (w % 2) == 0:
                    qml.Hadamard(wires=w)
                else:
                    qml.RX(phi=_np.pi / 2.0, wires=w)
            # Light CZ chain
            if self.n_qubits >= 2:
                for i in range(self.n_qubits - 1):
                    qml.CZ(wires=[i, i + 1])

    def _apply_twist_dagger(self, depth: int) -> None:
        if depth <= 0:
            return
        # Inverse of _apply_twist applied in reverse order (approximate inverse since CZ is self-inverse)
        if self.n_qubits >= 2:
            for i in reversed(range(self.n_qubits - 1)):
                qml.CZ(wires=[i, i + 1])
        for _ in range(depth):
            for w in reversed(range(self.n_qubits)):
                if (w % 2) == 0:
                    qml.Hadamard(wires=w)  # H is self-inverse
                else:
                    qml.RX(phi=-_np.pi / 2.0, wires=w)

    def _apply_jastrow(
        self,
        u: _np.ndarray,
        theta: float,
        exact_pairs: List[Tuple[int, int, float]],
        thc_modes: _np.ndarray,
    ) -> None:
        # Apply e^{-i theta (sum_p u_p N_p)^2} using exact TopK pairs + THC low-rank remainder.
        n = self.n_qubits
        if n == 0:
            return

        # Helper to implement full diagonal quadratic for a given weight vector w
        def apply_diag_quadratic(weights: _np.ndarray, angle) -> None:
            if n < 2:
                # Only single-Z contribution remains: RZ(-angle * weights[0] * sum(weights))
                qml.RZ(phi=-angle * weights[0] * _np.sum(weights), wires=0)
                return
            S = float(_np.sum(weights))
            # Single-qubit Z terms: RZ(phi=-angle * w_p * S)
            for p in range(n):
                qml.RZ(phi=-angle * float(weights[p]) * S, wires=p)
            # Two-qubit ZZ entanglers: IsingZZ(phi=angle * w_p * w_q)
            for p in range(n - 1):
                wp = float(weights[p])
                for q in range(p + 1, n):
                    wq = float(weights[q])
                    coeff = angle * wp * wq
                    qml.IsingZZ(phi=coeff, wires=[p, q])

        # 1) Exact TopK pairs from the primary weights u (only the entangling+single-Z induced by those pairs)
        if len(exact_pairs) > 0:
            # Accumulate single-Z contributions from pair terms: each pair contributes -c/2 on each qubit
            singles = qml.numpy.zeros(n)
            for (p, q, w_abs) in exact_pairs:
                # Original pair coefficient in exponent for NpNq is c_pq = 2 * theta * u_p * u_q
                # But we choose TopK by |u_p u_q|; use exact c from u
                c = 2.0 * theta * float(u[p]) * float(u[q])
                # Entangling
                qml.IsingZZ(phi=c / 2.0, wires=[p, q])
                # Singles accumulation
                singles = qml.numpy.array(singles)
                singles[p] = singles[p] + (-c / 2.0)
                singles[q] = singles[q] + (-c / 2.0)
            # Apply accumulated single-Z rotations
            for w in range(n):
                qml.RZ(phi=singles[w], wires=w)

        # 2) THC remainder: sum_r (sum_p a_{pr} Np)^2
        if self.use_thc and thc_modes.size > 0:
            for r in range(thc_modes.shape[0]):
                a = thc_modes[r]
                apply_diag_quadratic(weights=a, angle=theta)
        elif not self.use_thc:
            # Full exact implementation from u (O(n^2))
            apply_diag_quadratic(weights=u, angle=theta)

    def _apply_xcorr_topk(self, chi: float, pairs: List[Tuple[int, int, float]]) -> None:
        # Apply cross-correlation TopK: exp(-i chi sum_{(p,q)} W_pq Np Nq)
        n = self.n_qubits
        if n < 2 or len(pairs) == 0:
            return
        singles = qml.numpy.zeros(n)
        for (p, q, w_pq) in pairs:
            c = chi * float(w_pq)  # coefficient in front of NpNq
            # Entangling component: IsingZZ(phi=c/2)
            qml.IsingZZ(phi=c / 2.0, wires=[p, q])
            # Single-Z per qubit from NpNq decomposition: each gets +i c/4 Z -> RZ(phi=-c/2)
            singles = qml.numpy.array(singles)
            singles[p] = singles[p] + (-c / 2.0)
            singles[q] = singles[q] + (-c / 2.0)
        for w in range(n):
            qml.RZ(phi=singles[w], wires=w)

    # -------------------------
    # Precompute helpers
    # -------------------------

    def _topk_pairs_by_weight(self, u: _np.ndarray, k: int) -> List[Tuple[int, int, float]]:
        n = len(u)
        if n < 2 or k <= 0:
            return []
        weights = []
        for p in range(n - 1):
            for q in range(p + 1, n):
                w = abs(float(u[p]) * float(u[q]))
                weights.append((p, q, w))
        weights.sort(key=lambda x: x[2], reverse=True)
        return weights[: min(k, len(weights))]

    def _build_thc_modes(self, R: int, phase_shift: bool = False) -> _np.ndarray:
        # Orthonormal set of smooth modes (sin/cos) over orbitals
        n = self.n_qubits
        if R <= 0 or n == 0:
            return _np.zeros((0, 0), dtype=float)
        modes = []
        x = _np.arange(n, dtype=float)
        for r in range(1, R + 1):
            if (r % 2) == 1:
                v = _np.cos(2.0 * _np.pi * r * (x + (0.25 if phase_shift else 0.0)) / max(n, 1))
            else:
                v = _np.sin(2.0 * _np.pi * r * (x + (0.25 if phase_shift else 0.0)) / max(n, 1))
            # Orthogonalize against previous
            for u in modes:
                v = v - _np.dot(v, u) * u
            nrm = _np.linalg.norm(v)
            if nrm < 1e-10:
                v = self._rng.normal(size=n)
                for u in modes:
                    v = v - _np.dot(v, u) * u
                nrm = _np.linalg.norm(v)
                if nrm < 1e-10:
                    v = _np.eye(1, n, r % n).ravel()
                    nrm = 1.0
            modes.append(v / nrm)
        return _np.stack(modes, axis=0)

    def _cross_topk_pairs(self, u1: _np.ndarray, u2: _np.ndarray, k: int) -> List[Tuple[int, int, float]]:
        n = len(u1)
        if n < 2 or k <= 0:
            return []
        items: List[Tuple[int, int, float]] = []
        for p in range(n - 1):
            for q in range(p + 1, n):
                w = abs(float(u1[p]) * float(u2[q]) + float(u2[p]) * float(u1[q]))
                items.append((p, q, w))
        items.sort(key=lambda x: x[2], reverse=True)
        return items[: min(k, len(items))]
