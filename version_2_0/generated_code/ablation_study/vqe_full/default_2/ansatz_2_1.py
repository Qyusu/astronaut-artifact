from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import math as qmlmath


class SBJ_S2_PHXv3(BaseVQEAnsatz):
    """SBJ-S2-PHXv3 ansatz (Non‑Echo Sandwich with Mapping‑Robust Pair‑Hopping, Spin‑Guard, and Measured Continuation).

    Circuit structure per layer b:
        U_mix(Φ1) · U_pair(Θ) · U_JZ^{S^2}(Γ) · U_mix(Φ2)

    Defaults favor high accuracy while keeping device-agnostic:
      - Number-preserving mixers over alpha/beta spin chains (brickwork).
      - Complete spatial-orbital connectivity for pair hopping and Jastrow.
      - Binder (diagonal) gadget enabled with per-pair κ(θ) ≈ θ^2/8 (small-angle calibrated).
      - Optional exact singlet-encoded fallback and continuation s∈[0,1] (off by default).

    Notes:
      - Parameters are provided as a flat 1D array by the optimizer; this class only consumes them.
      - HF reference state is prepared assuming interleaved spin ordering (α at even wires, β at odd wires).
      - No measurements are performed here.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        n_layers: number of ansatz layers B
        pair_connectivity: spatial connectivity for pair-hopping; "linear" or "complete" (default)
        jastrow_connectivity: spatial connectivity for Jastrow; "linear" or "complete" (default)
        tie_gamma: if True, tie all Jastrow γ within a layer to one parameter; else per spatial pair (default False for accuracy)
        use_binder: enable diagonal binder preceding the pair gadget (default True)
        kappa_scale: global multiplicative scale for κ(θ) (default 1.0)
        continuation_s: continuation scalar s∈[0,1]; scales gadget vs exact branches ((1−s) and s respectively). Default 0.0
        enable_exact_fallback: include exact singlet pair block parameters α and apply when continuation_s>0 or this flag is True. Default False
        theta_warn: advisory threshold for large pair angles (not used to alter topology here; kept for external logic)
        theta_exact_thresh: advisory threshold for exact fallback (not used here; kept for external logic)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        pair_connectivity: str = "complete",
        jastrow_connectivity: str = "complete",
        tie_gamma: bool = False,
        use_binder: bool = True,
        kappa_scale: float = 1.0,
        continuation_s: float = 0.0,
        enable_exact_fallback: bool = False,
        theta_warn: float = 0.18,
        theta_exact_thresh: float = 0.30,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes via allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        n_mo: int = self.hamiltonian.get_molecular_orbitals()
        # Fallback if MO count is unavailable or inconsistent
        if n_mo is None or 2 * n_mo != n_spin_orb:
            n_mo = self.n_qubits // 2
        self.n_spatial: int = int(n_mo)

        # Hyperparameters
        self.n_layers: int = int(max(1, n_layers))
        self.pair_connectivity: str = pair_connectivity if pair_connectivity in {"linear", "complete"} else "complete"
        self.jastrow_connectivity: str = jastrow_connectivity if jastrow_connectivity in {"linear", "complete"} else "complete"
        self.tie_gamma: bool = bool(tie_gamma)
        self.use_binder: bool = bool(use_binder)
        self.kappa_scale: float = float(kappa_scale)
        self.continuation_s: float = float(continuation_s)
        self.enable_exact_fallback: bool = bool(enable_exact_fallback)
        self.theta_warn: float = float(theta_warn)
        self.theta_exact_thresh: float = float(theta_exact_thresh)

        # Wire layout (assume interleaved spin wires: α=2p, β=2p+1)
        self.alpha_wires: List[int] = [2 * p for p in range(self.n_spatial) if 2 * p < self.n_qubits]
        self.beta_wires: List[int] = [2 * p + 1 for p in range(self.n_spatial) if 2 * p + 1 < self.n_qubits]

        # Spatial edges for mixers (brickwork): even and odd partitions
        self.mix_even_edges_spatial: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, self.n_spatial - 1, 2)]
        self.mix_odd_edges_spatial: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, self.n_spatial - 1, 2)]

        # Pair-hopping spatial edges
        self.pair_edges_spatial: List[Tuple[int, int]] = self._make_spatial_edges(self.pair_connectivity)
        # Jastrow spatial edges
        self.jz_edges_spatial: List[Tuple[int, int]] = self._make_spatial_edges(self.jastrow_connectivity)

        # Parameter accounting per layer
        mix1_count = 2 * len(self.mix_even_edges_spatial)  # alpha + beta
        mix2_count = 2 * len(self.mix_odd_edges_spatial)   # alpha + beta
        pair_count = len(self.pair_edges_spatial)
        alpha_exact_count = pair_count if self.enable_exact_fallback or (self.continuation_s > 0.0) else 0
        jz_count = 1 if self.tie_gamma else len(self.jz_edges_spatial)

        self._counts_per_layer: Dict[str, int] = {
            "mix1": mix1_count,
            "pair_theta": pair_count,
            "pair_alpha": alpha_exact_count,
            "jz": jz_count,
            "mix2": mix2_count,
        }

        self.n_params_per_layer: int = (
            self._counts_per_layer["mix1"]
            + self._counts_per_layer["pair_theta"]
            + self._counts_per_layer["pair_alpha"]
            + self._counts_per_layer["jz"]
            + self._counts_per_layer["mix2"]
        )
        self.n_params: int = self.n_layers * self.n_params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SBJ-S2-PHXv3 ansatz.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of shape (n_params,).
                Indexing order per layer b in [0..B-1]:
                    - mix1 (even brickwork) angles for alpha edges, then beta edges
                    - pair thetas for each spatial pair (p<q) in stored order
                    - optional exact-pair alphas (if enabled)
                    - Jastrow gammas (1 tied value or per jz spatial pair)
                    - mix2 (odd brickwork) angles for alpha edges, then beta edges
        """
        # Prepare HF reference |HF> based on electron count (spin-balanced by default)
        n_e = int(self.hamiltonian.get_electrons())
        n_alpha = (n_e + 1) // 2
        n_beta = n_e // 2
        # Fill lowest spatial orbitals in order
        for i in range(min(n_alpha, len(self.alpha_wires))):
            qml.PauliX(wires=self.alpha_wires[i])
        for i in range(min(n_beta, len(self.beta_wires))):
            qml.PauliX(wires=self.beta_wires[i])

        idx = 0
        s = self.continuation_s

        for _ in range(self.n_layers):
            # U_mix(Φ1): even brickwork over alpha then beta chains
            # alpha-even
            for (p, q) in self.mix_even_edges_spatial:
                if p < len(self.alpha_wires) and q < len(self.alpha_wires):
                    angle = params[idx]
                    idx += 1
                    self._apply_number_preserving_coupling(self.alpha_wires[p], self.alpha_wires[q], angle)
            # beta-even
            for (p, q) in self.mix_even_edges_spatial:
                if p < len(self.beta_wires) and q < len(self.beta_wires):
                    angle = params[idx]
                    idx += 1
                    self._apply_number_preserving_coupling(self.beta_wires[p], self.beta_wires[q], angle)

            # U_pair(Θ) with optional binder and exact continuation
            for (p, q) in self.pair_edges_spatial:
                # Gadget branch angle
                theta_raw = params[idx]
                idx += 1
                theta_g = (1.0 - s) * theta_raw

                # Optional binder before gadget (diagonal ZZ-based)
                if self.use_binder and theta_g != 0.0:
                    # Replace qml.math.pow (no VJP) with differentiable multiply
                    kappa = qmlmath.multiply(self.kappa_scale / 8.0, qmlmath.multiply(theta_g, theta_g))
                    self._apply_pair_binder(p, q, kappa)

                # Same-spin pair exchange (number-preserving)
                if p < len(self.alpha_wires) and q < len(self.alpha_wires):
                    self._apply_number_preserving_coupling(self.alpha_wires[p], self.alpha_wires[q], theta_g)
                if p < len(self.beta_wires) and q < len(self.beta_wires):
                    self._apply_number_preserving_coupling(self.beta_wires[p], self.beta_wires[q], theta_g)

                # Optional exact singlet-encoded fallback (continuation branch)
                if self.enable_exact_fallback or (s > 0.0):
                    if idx <= len(params) - 1:
                        alpha_exact = s * params[idx]
                        idx += 1
                    else:
                        alpha_exact = 0.0
                    if alpha_exact != 0.0:
                        if (
                            p < len(self.alpha_wires)
                            and q < len(self.alpha_wires)
                            and p < len(self.beta_wires)
                            and q < len(self.beta_wires)
                        ):
                            wires_block = [
                                self.alpha_wires[p],
                                self.beta_wires[p],
                                self.alpha_wires[q],
                                self.beta_wires[q],
                            ]
                            U = self._pair_exact_unitary(alpha_exact)
                            qml.QubitUnitary(U=U, wires=wires_block)

            # U_JZ^{S^2}(Γ): diagonal Jastrow over spatial pairs
            if self.tie_gamma:
                gamma_val = params[idx]
                idx += 1
                for (p, q) in self.jz_edges_spatial:
                    self._apply_spatial_jastrow(p, q, gamma_val)
            else:
                for (p, q) in self.jz_edges_spatial:
                    gamma_val = params[idx]
                    idx += 1
                    self._apply_spatial_jastrow(p, q, gamma_val)

            # U_mix(Φ2): odd brickwork over alpha then beta chains
            # alpha-odd
            for (p, q) in self.mix_odd_edges_spatial:
                if p < len(self.alpha_wires) and q < len(self.alpha_wires):
                    angle = params[idx]
                    idx += 1
                    self._apply_number_preserving_coupling(self.alpha_wires[p], self.alpha_wires[q], angle)
            # beta-odd
            for (p, q) in self.mix_odd_edges_spatial:
                if p < len(self.beta_wires) and q < len(self.beta_wires):
                    angle = params[idx]
                    idx += 1
                    self._apply_number_preserving_coupling(self.beta_wires[p], self.beta_wires[q], angle)

        # No measurements here; energy evaluated externally.
        return None

    # -------------------- helpers --------------------

    def _make_spatial_edges(self, mode: str) -> List[Tuple[int, int]]:
        if self.n_spatial <= 1:
            return []
        if mode == "linear":
            return [(i, i + 1) for i in range(self.n_spatial - 1)]
        # complete graph
        return [(i, j) for i in range(self.n_spatial) for j in range(i + 1, self.n_spatial)]

    @staticmethod
    def _apply_number_preserving_coupling(wire_i: int, wire_j: int, angle: float) -> None:
        # exp(-i angle/2 (XX + YY)) via IsingXX/YY
        qml.IsingXX(phi=angle, wires=[wire_i, wire_j])
        qml.IsingYY(phi=angle, wires=[wire_i, wire_j])

    def _apply_pair_binder(self, p: int, q: int, kappa: float) -> None:
        # Diagonal binder across the four spin orbitals of spatial orbitals p and q.
        # Implement D_pq ≈ (Z_{pα}Z_{qα} + Z_{pβ}Z_{qβ} + Z_{pα}Z_{qβ} + Z_{pβ}Z_{qα})/4
        # Each term uses IsingZZ with phi = κ/2 because IsingZZ(phi) = exp(-i phi/2 Z⊗Z).
        if not (
            0 <= p < len(self.alpha_wires)
            and 0 <= q < len(self.alpha_wires)
            and 0 <= p < len(self.beta_wires)
            and 0 <= q < len(self.beta_wires)
        ):
            return
        pa = self.alpha_wires[p]
        pb = self.beta_wires[p]
        qa = self.alpha_wires[q]
        qb = self.beta_wires[q]
        phi = qmlmath.multiply(0.5, kappa)
        qml.IsingZZ(phi=phi, wires=[pa, qa])
        qml.IsingZZ(phi=phi, wires=[pb, qb])
        qml.IsingZZ(phi=phi, wires=[pa, qb])
        qml.IsingZZ(phi=phi, wires=[pb, qa])

    def _apply_spatial_jastrow(self, p: int, q: int, gamma: float) -> None:
        # Implements exp(-i gamma * n_p n_q) with n_p = n_{pα}+n_{pβ} using commuting factorizations:
        # For each pair (i,j) ∈ {(pα,qα),(pβ,qβ),(pα,qβ),(pβ,qα)}:
        #   - Apply ZZ with phi = gamma/2 (since exp(-i gamma/4 Z_i Z_j) and IsingZZ(phi) = exp(-i phi/2 Z_i Z_j)).
        # Single-qubit Z contributions accumulate: each of the four involved wires gets RZ(-gamma).
        if not (
            0 <= p < len(self.alpha_wires)
            and 0 <= q < len(self.alpha_wires)
            and 0 <= p < len(self.beta_wires)
            and 0 <= q < len(self.beta_wires)
        ):
            return
        pa = self.alpha_wires[p]
        pb = self.beta_wires[p]
        qa = self.alpha_wires[q]
        qb = self.beta_wires[q]
        # Single-qubit parts (two contributions per wire → angle = -gamma)
        neg_gamma = qmlmath.multiply(-1.0, gamma)
        qml.RZ(phi=neg_gamma, wires=pa)
        qml.RZ(phi=neg_gamma, wires=pb)
        qml.RZ(phi=neg_gamma, wires=qa)
        qml.RZ(phi=neg_gamma, wires=qb)
        # ZZ parts
        phi_zz = qmlmath.multiply(0.5, gamma)
        qml.IsingZZ(phi=phi_zz, wires=[pa, qa])
        qml.IsingZZ(phi=phi_zz, wires=[pb, qb])
        qml.IsingZZ(phi=phi_zz, wires=[pa, qb])
        qml.IsingZZ(phi=phi_zz, wires=[pb, qa])

    @staticmethod
    def _pair_exact_unitary(alpha: float):
        # Exact singlet-encoded pair rotation in the subspace {|1100>, |0011>} on wires [pα, pβ, qα, qβ]
        import numpy as _np

        alpha = float(alpha)
        U = _np.eye(16, dtype=complex)
        c = _np.cos(alpha)
        s = -1j * _np.sin(alpha)
        i = 12  # |1100>
        j = 3   # |0011>
        U[i, i] = c
        U[j, j] = c
        U[i, j] = s
        U[j, i] = s
        return U
