from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARApiK2PalIRv3(BaseVQEAnsatz):
    """SAGA-RAπ-K2-Pal-IR v3 (Measurement‑Aware, Reorder‑Robust Rank‑Adaptivity).

    Spin-adapted, palindromic layered ansatz with K=2 backbone pair-excitation routing
    and rank-adaptive (low-rank) factorization of pair angles via polar-stabilized
    orientation matrices. Includes irrep-aware mixers and optional π-phase blocks.

    Notes:
    - The parameter vector `params` is treated as a flat array of size `n_params`.
    - This implementation adapts automatically to the number of qubits required by the
      provided MolecularHamiltonian (n_qubits = hamiltonian.get_n_qubits()).
    - Only allowed MolecularHamiltonian getters are used.

    Args:
        device: execution device wrapper (unused inside the circuit definition).
        hamiltonian: MolecularHamiltonian driver (accessed via allowed getters only).
        n_layers: number of palindromic layers L.
        r_max: rank for the low-rank pair channel (K=2 typical).
        epsilon: polar stabilization constant used in constructing Q = X (X^T X + eps I)^{-1/2}.
        use_pi_blocks: include π-block phase mixers (RZ on all wires).
        use_mixer: include irrep-aware mixers within occupied/virtual spaces.

    Example:
        ansatz = SAGARApiK2PalIRv3(device, hamiltonian)
        params = qml.numpy.zeros((ansatz.n_params,))
        # use with a QNode externally; do not measure inside circuit here.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 6,
        r_max: int = 2,
        epsilon: float = 1e-8,
        use_pi_blocks: bool = True,
        use_mixer: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Active-electron count if available; fallback to total electrons
        try:
            e_active = int(self.hamiltonian.get_active_electrons())
        except Exception:  # pragma: no cover (robustness)
            e_active = int(self.hamiltonian.get_electrons())
        e_active = max(0, min(e_active, self.n_qubits))

        # Assume spin-adjacent ordering: two qubits per spatial orbital when available
        self.n_sp: int = self.n_qubits // 2
        self.occ_spin: int = min(e_active, self.n_qubits)
        self.occ_sp: int = min(self.occ_spin // 2, self.n_sp)
        self.vir_sp: int = max(self.n_sp - self.occ_sp, 0)

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.r_max: int = max(0, int(r_max))
        self.epsilon: float = float(epsilon)
        self.use_pi_blocks: bool = bool(use_pi_blocks)
        self.use_mixer: bool = bool(use_mixer)

        # Parameter counting per layer
        # Scalars per layer: phi + gamma_occ + gamma_vir + (pi) + (mix_occ, mix_vir)
        scalars = 1 + 2
        if self.use_pi_blocks:
            scalars += 1
        if self.use_mixer:
            scalars += 2
        # Orientation matrices X_occ (occ_sp x r) and X_vir (vir_sp x r), plus amplitudes a (r)
        orient = (self.occ_sp + self.vir_sp) * self.r_max
        amps = self.r_max
        self.n_params_per_layer: int = scalars + orient + amps
        self.n_params: int = self.n_layers * self.n_params_per_layer

    # -------------------------- internal helpers --------------------------
    def _hf_state_bits(self) -> "qml.numpy.ndarray":
        bits = qml.numpy.zeros((self.n_qubits,), dtype=int)
        if self.occ_spin > 0:
            bits = qml.numpy.array([1] * self.occ_spin + [0] * (self.n_qubits - self.occ_spin), dtype=int)
        return bits

    def _orbital_wires(self, sp_idx: int) -> Tuple[int, int]:
        """Return (alpha, beta) wires for a spatial orbital index, if available."""
        a = 2 * sp_idx
        b = 2 * sp_idx + 1
        return a, b

    def _apply_orbital_ring(self, angle: float, start_sp: int, count_sp: int) -> None:
        """Apply a nearest-neighbor ring of spin-adapted orbital rotations within a block of spatial orbitals.
        Half-angles are handled by caller. Uses qml.OrbitalRotation on adjacent spatial orbitals.
        """
        if count_sp <= 1:
            return
        for s in range(start_sp, start_sp + count_sp - 1):
            a1, b1 = self._orbital_wires(s)
            a2, b2 = self._orbital_wires(s + 1)
            # bounds check
            if max(a1, b1, a2, b2) < self.n_qubits:
                qml.OrbitalRotation(phi=angle, wires=[a1, b1, a2, b2])

    def _apply_irrep_mixer(self, ang_occ: float, ang_vir: float) -> None:
        """Irrep-aware disjoint-pair mixers within occupied and virtual spaces.
        Alpha chain uses SingleExcitationPlus; Beta chain uses SingleExcitationMinus.
        """
        # Occupied mixers
        if self.occ_sp > 1 and ang_occ != 0.0:
            alpha_occ = [2 * s for s in range(self.occ_sp) if 2 * s < self.n_qubits]
            beta_occ = [2 * s + 1 for s in range(self.occ_sp) if 2 * s + 1 < self.n_qubits]
            for chain, gate, ang in (
                (alpha_occ, qml.SingleExcitationPlus, ang_occ),
                (beta_occ, qml.SingleExcitationMinus, ang_occ),
            ):
                for j in range(0, len(chain) - 1, 2):
                    qml.apply(gate(phi=ang, wires=[chain[j], chain[j + 1]]))
        # Virtual mixers
        if self.vir_sp > 1 and ang_vir != 0.0:
            alpha_vir = [2 * (self.occ_sp + t) for t in range(self.vir_sp) if 2 * (self.occ_sp + t) < self.n_qubits]
            beta_vir = [2 * (self.occ_sp + t) + 1 for t in range(self.vir_sp) if 2 * (self.occ_sp + t) + 1 < self.n_qubits]
            for chain, gate, ang in (
                (alpha_vir, qml.SingleExcitationPlus, ang_vir),
                (beta_vir, qml.SingleExcitationMinus, ang_vir),
            ):
                for j in range(0, len(chain) - 1, 2):
                    qml.apply(gate(phi=ang, wires=[chain[j], chain[j + 1]]))

    def _to_Q(self, X: "qml.numpy.ndarray") -> "qml.numpy.ndarray":
        """Polar-stabilized orthonormalization: Q = X (X^T X + eps I)^{-1/2}."""
        np = qml.numpy
        r = X.shape[1] if X.ndim == 2 else 0
        if r == 0:
            return X
        G = np.matmul(X.T, X)
        # Stabilize
        G = G + self.epsilon * np.eye(r)
        evals, evecs = np.linalg.eigh(G)
        inv_sqrt = evecs @ np.diag(np.power(evals, -0.5)) @ evecs.T
        return X @ inv_sqrt

    # ------------------------------ circuit -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-RAπ-K2-Pal-IR v3 ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Note: Do not reassign or modify `params`.
        """
        np = qml.numpy
        # Prepare Hartree-Fock-like reference (fill first occ_spin qubits)
        hf = self._hf_state_bits()
        if self.n_qubits > 0:
            qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # Fast return if no layers
        if self.n_layers <= 0:
            return

        idx = 0
        for _ in range(self.n_layers):
            # Scalars
            phi = params[idx]
            idx += 1
            gamma_occ = params[idx]
            idx += 1
            gamma_vir = params[idx]
            idx += 1
            gamma_pi = 0.0
            if self.use_pi_blocks:
                gamma_pi = params[idx]
                idx += 1
            gamma_mix_occ = 0.0
            gamma_mix_vir = 0.0
            if self.use_mixer:
                gamma_mix_occ = params[idx]
                idx += 1
                gamma_mix_vir = params[idx]
                idx += 1

            # Orientation matrices X and amplitudes a
            r = self.r_max
            # Occ block
            if self.occ_sp * r > 0:
                X_occ = params[idx : idx + self.occ_sp * r].reshape((self.occ_sp, r))
            else:
                X_occ = np.zeros((self.occ_sp, r))
            idx += self.occ_sp * r
            # Vir block
            if self.vir_sp * r > 0:
                X_vir = params[idx : idx + self.vir_sp * r].reshape((self.vir_sp, r))
            else:
                X_vir = np.zeros((self.vir_sp, r))
            idx += self.vir_sp * r
            # Amplitudes
            if r > 0:
                a_vec = params[idx : idx + r]
            else:
                a_vec = np.zeros((0,))
            idx += r

            # Build Q factors
            Q_occ = self._to_Q(X_occ) if (self.occ_sp > 0 and r > 0) else X_occ
            Q_vir = self._to_Q(X_vir) if (self.vir_sp > 0 and r > 0) else X_vir

            # Global phase-like Z rotation on one qubit (does not affect measurements of H expectation)
            if self.n_qubits > 0:
                qml.RZ(phi=phi, wires=self.n_qubits - 1)

            # Palindromic first half: U_occ(g/2), U_vir(g/2)
            self._apply_orbital_ring(angle=gamma_occ * 0.5, start_sp=0, count_sp=self.occ_sp)
            self._apply_orbital_ring(angle=gamma_vir * 0.5, start_sp=self.occ_sp, count_sp=self.vir_sp)

            # Backbone K=2 with effective low-rank angles
            if self.occ_sp > 0 and self.vir_sp > 0 and r > 0:
                for i in range(self.occ_sp):
                    # two targets in virtual ring (K=2)
                    v1 = self.occ_sp + (i % self.vir_sp)
                    v2 = self.occ_sp + ((i + 1) % self.vir_sp) if self.vir_sp > 1 else v1
                    for v in (v1, v2):
                        if v < self.occ_sp or v >= self.n_sp:
                            continue
                        # wires for (i -> v) double excitation (alpha,beta paired)
                        a_i, b_i = self._orbital_wires(i)
                        a_v, b_v = self._orbital_wires(v)
                        if max(a_i, b_i, a_v, b_v) >= self.n_qubits:
                            continue
                        # Effective angle sum_k a_k Q_occ[i,k] Q_vir[v-occ_sp,k]
                        theta = 0.0
                        for k in range(r):
                            theta = theta + a_vec[k] * Q_occ[i, k] * Q_vir[v - self.occ_sp, k]
                        if theta != 0.0:
                            qml.DoubleExcitation(phi=theta, wires=[a_i, b_i, a_v, b_v])

            # π-block (uniform RZ spread)
            if self.use_pi_blocks and gamma_pi != 0.0:
                scale = gamma_pi / max(1, self.n_qubits)
                for w in range(self.n_qubits):
                    qml.RZ(phi=scale, wires=w)

            # Irrep-aware mixers
            if self.use_mixer:
                self._apply_irrep_mixer(ang_occ=gamma_mix_occ, ang_vir=gamma_mix_vir)

            # Palindromic second half: U_vir(g/2), U_occ(g/2)
            self._apply_orbital_ring(angle=gamma_vir * 0.5, start_sp=self.occ_sp, count_sp=self.vir_sp)
            self._apply_orbital_ring(angle=gamma_occ * 0.5, start_sp=0, count_sp=self.occ_sp)
