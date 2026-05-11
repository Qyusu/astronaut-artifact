from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARApiK2PalGGPlusV3(BaseVQEAnsatz):
    """SAGA-RAπ-K2-Pal-GG+ v3 (Symmetry-Safe Residuals, Smooth Basis Updates, Mapping/Shot Automation).

    Spin-adapted palindromic ansatz with K=2 backbone, low-rank pair channel, π-blocks, and
    symmetry-safe residuals tied by irreps (default). Independent of the number of qubits.

    Defaults are chosen for strong accuracy on typical small-to-mid molecular active spaces.

    Args:
        device: Execution device wrapper.
        hamiltonian: MolecularHamiltonian. Only allowed getters are used.
        n_layers: Number of palindromic layers (L). Default 6.
        r_max: Low-rank channel rank. Default 2 (K=2 backbone typical).
        epsilon: Polar stabilization for orthonormalization Q = X (X^T X + eps I)^(-1/2).
        use_pi_blocks: Include π-block (RZ spread) per layer.
        use_mixer: Include irrep-aware mixers within occupied/virtual spaces.
        allow_per_orbital_residuals: If True, use per-orbital residuals (explicit opt-in); otherwise
            residuals are tied per irrep block (symmetry-safe default).
        irrep_sizes: Optional list specifying sizes of spatial-orbital irreps; if None, contiguous
            blocks of size `default_irrep_block` are used.
        default_irrep_block: Default contiguous block size used to build irrep blocks when
            `irrep_sizes` is None. Default 2.
        residual_fraction: f_resid in [0,1], scales additive residual contribution.
        residual_clip: Δ_resid, absolute clip (radians) applied to residual values before use.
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
        allow_per_orbital_residuals: bool = False,
        irrep_sizes: Optional[List[int]] = None,
        default_irrep_block: int = 2,
        residual_fraction: float = 0.2,
        residual_clip: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (allowed getters only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            e_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            e_active = int(self.hamiltonian.get_electrons())
        e_active = max(0, min(e_active, self.n_qubits))

        # Spatial-orbital counts (assume spin-adjacent ordering)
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
        self.allow_per_orbital_residuals: bool = bool(allow_per_orbital_residuals)
        self.residual_fraction: float = float(residual_fraction)
        self.residual_clip: float = float(residual_clip)

        # Irrep partition over spatial orbitals
        self.irrep_blocks: List[List[int]] = self._build_irrep_blocks(
            n_sp=self.n_sp, irrep_sizes=irrep_sizes, default_block=max(1, int(default_irrep_block))
        )
        self.n_irreps: int = len(self.irrep_blocks)

        # Precompute spatial-orbital -> irrep index mapping for fast, safe broadcasting
        sp_to_irrep: List[int] = [0 for _ in range(self.n_sp)]
        for ir, block in enumerate(self.irrep_blocks):
            for sp in block:
                if 0 <= sp < self.n_sp:
                    sp_to_irrep[sp] = ir
        self._sp_to_irrep = qml.numpy.array(sp_to_irrep, dtype=int) if self.n_sp > 0 else qml.numpy.zeros((0,), dtype=int)

        # Parameter counting per layer
        scalars = 1 + 2  # phi, gamma_occ, gamma_vir
        if self.use_pi_blocks:
            scalars += 1  # gamma_pi
        if self.use_mixer:
            scalars += 2  # gamma_mix_occ, gamma_mix_vir
        orient = (self.occ_sp + self.vir_sp) * self.r_max  # X_occ + X_vir
        amps = self.r_max  # a
        resid = (self.n_sp if self.allow_per_orbital_residuals else self.n_irreps)
        self.n_params_per_layer: int = scalars + orient + amps + resid
        self.n_params: int = self.n_layers * self.n_params_per_layer

    # -------------------------- helpers --------------------------
    def _build_irrep_blocks(
        self, n_sp: int, irrep_sizes: Optional[List[int]], default_block: int
    ) -> List[List[int]]:
        if n_sp <= 0:
            return []
        if irrep_sizes is not None and len(irrep_sizes) > 0 and sum(irrep_sizes) == n_sp:
            blocks: List[List[int]] = []
            start = 0
            for sz in irrep_sizes:
                blocks.append(list(range(start, start + sz)))
                start += sz
            return blocks
        # Default: contiguous blocks of size `default_block`
        blocks = []
        i = 0
        while i < n_sp:
            end = min(i + default_block, n_sp)
            blocks.append(list(range(i, end)))
            i = end
        return blocks

    def _hf_state_bits(self) -> "qml.numpy.ndarray":
        bits = qml.numpy.zeros((self.n_qubits,), dtype=int)
        if self.n_qubits > 0 and self.occ_spin > 0:
            ones = [1] * self.occ_spin
            zeros = [0] * (self.n_qubits - self.occ_spin)
            bits = qml.numpy.array(ones + zeros, dtype=int)
        return bits

    def _orbital_wires(self, sp_idx: int) -> Tuple[int, int]:
        return 2 * sp_idx, 2 * sp_idx + 1

    def _apply_orbital_ring(self, angle: float, start_sp: int, count_sp: int) -> None:
        if count_sp <= 1:
            return
        for s in range(start_sp, start_sp + count_sp - 1):
            a1, b1 = self._orbital_wires(s)
            a2, b2 = self._orbital_wires(s + 1)
            if max(a1, b1, a2, b2) < self.n_qubits:
                qml.OrbitalRotation(angle, wires=[a1, b1, a2, b2])

    def _apply_irrep_mixer(self, ang_occ: float, ang_vir: float) -> None:
        # Occupied block mixers (alternating disjoint pairs)
        if self.occ_sp > 1 and ang_occ != 0.0:
            alpha_occ = [2 * s for s in range(self.occ_sp) if 2 * s < self.n_qubits]
            beta_occ = [2 * s + 1 for s in range(self.occ_sp) if 2 * s + 1 < self.n_qubits]
            for chain, Gate, ang in (
                (alpha_occ, qml.SingleExcitationPlus, ang_occ),
                (beta_occ, qml.SingleExcitationMinus, ang_occ),
            ):
                for j in range(0, len(chain) - 1, 2):
                    if Gate is qml.SingleExcitationPlus:
                        qml.SingleExcitationPlus(ang, wires=[chain[j], chain[j + 1]])
                    else:
                        qml.SingleExcitationMinus(ang, wires=[chain[j], chain[j + 1]])
        # Virtual block mixers
        if self.vir_sp > 1 and ang_vir != 0.0:
            alpha_vir = [2 * (self.occ_sp + t) for t in range(self.vir_sp) if 2 * (self.occ_sp + t) < self.n_qubits]
            beta_vir = [2 * (self.occ_sp + t) + 1 for t in range(self.vir_sp) if 2 * (self.occ_sp + t) + 1 < self.n_qubits]
            for chain, Gate, ang in (
                (alpha_vir, qml.SingleExcitationPlus, ang_vir),
                (beta_vir, qml.SingleExcitationMinus, ang_vir),
            ):
                for j in range(0, len(chain) - 1, 2):
                    if Gate is qml.SingleExcitationPlus:
                        qml.SingleExcitationPlus(ang, wires=[chain[j], chain[j + 1]])
                    else:
                        qml.SingleExcitationMinus(ang, wires=[chain[j], chain[j + 1]])

    def _to_Q(self, X: "qml.numpy.ndarray") -> "qml.numpy.ndarray":
        np = qml.numpy
        if X.size == 0:
            return X
        r = X.shape[1]
        if r == 0:
            return X
        G = np.matmul(X.T, X) + self.epsilon * np.eye(r)
        evals, evecs = np.linalg.eigh(G)
        inv_sqrt = evecs @ np.diag(np.power(evals, -0.5)) @ evecs.T
        return X @ inv_sqrt

    def _expand_residuals(self, resid_vals: "qml.numpy.ndarray") -> "qml.numpy.ndarray":
        np = qml.numpy
        if self.n_sp == 0:
            return np.zeros((0,))
        # Ensure 1D shape
        resid_vals = np.ravel(resid_vals)
        if self.allow_per_orbital_residuals:
            clipped = np.clip(resid_vals, -self.residual_clip, self.residual_clip)
            return np.ravel(clipped)
        # Per-irrep -> per-orbital broadcast using precomputed mapping to avoid scalar setitem
        if self.n_irreps == 0:
            return np.zeros((self.n_sp,))
        clipped = np.clip(resid_vals, -self.residual_clip, self.residual_clip)
        # Advanced indexing safely broadcasts each irrep value over its orbital block
        return clipped[self._sp_to_irrep]

    # ------------------------------ circuit -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-RAπ-K2-Pal-GG+ v3 ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Note: Do not reassign or modify `params`.
        """
        np = qml.numpy
        # Reference HF-like state
        hf = self._hf_state_bits()
        if self.n_qubits > 0:
            qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        if self.n_layers <= 0:
            return

        idx = 0
        for _ in range(self.n_layers):
            # Scalars
            phi = params[idx]; idx += 1
            gamma_occ = params[idx]; idx += 1
            gamma_vir = params[idx]; idx += 1
            gamma_pi = 0.0
            if self.use_pi_blocks:
                gamma_pi = params[idx]; idx += 1
            gamma_mix_occ = 0.0
            gamma_mix_vir = 0.0
            if self.use_mixer:
                gamma_mix_occ = params[idx]; idx += 1
                gamma_mix_vir = params[idx]; idx += 1

            # Orientation X and amplitudes a
            r = self.r_max
            if self.occ_sp * r > 0:
                X_occ = params[idx : idx + self.occ_sp * r].reshape((self.occ_sp, r))
            else:
                X_occ = np.zeros((self.occ_sp, r))
            idx += self.occ_sp * r
            if self.vir_sp * r > 0:
                X_vir = params[idx : idx + self.vir_sp * r].reshape((self.vir_sp, r))
            else:
                X_vir = np.zeros((self.vir_sp, r))
            idx += self.vir_sp * r
            if r > 0:
                a_vec = params[idx : idx + r]
            else:
                a_vec = np.zeros((0,))
            idx += r

            # Residuals (symmetry-safe default: per-irrep, else per-orbital if opted-in)
            resid_len = (self.n_sp if self.allow_per_orbital_residuals else self.n_irreps)
            if resid_len > 0:
                resid_vals = params[idx : idx + resid_len]
            else:
                resid_vals = np.zeros((0,))
            idx += resid_len
            delta_sp = self._expand_residuals(resid_vals)

            # Build orthonormal factors
            Q_occ = self._to_Q(X_occ) if (self.occ_sp > 0 and r > 0) else X_occ
            Q_vir = self._to_Q(X_vir) if (self.vir_sp > 0 and r > 0) else X_vir

            # Global RZ spread (phase-like)
            if self.n_qubits > 0:
                qml.RZ(phi, wires=self.n_qubits - 1)

            # Palindromic: first half
            self._apply_orbital_ring(angle=gamma_occ * 0.5, start_sp=0, count_sp=self.occ_sp)
            self._apply_orbital_ring(angle=gamma_vir * 0.5, start_sp=self.occ_sp, count_sp=self.vir_sp)

            # Backbone K=2 with low-rank + symmetry-safe residuals
            if self.occ_sp > 0 and self.vir_sp > 0:
                for i in range(self.occ_sp):
                    v1 = self.occ_sp + (i % max(1, self.vir_sp))
                    v2 = self.occ_sp + ((i + 1) % max(1, self.vir_sp))
                    for v in (v1, v2):
                        if v < self.occ_sp or v >= self.n_sp:
                            continue
                        a_i, b_i = self._orbital_wires(i)
                        a_v, b_v = self._orbital_wires(v)
                        if max(a_i, b_i, a_v, b_v) >= self.n_qubits:
                            continue
                        theta_lr = 0.0
                        if r > 0:
                            for k in range(r):
                                theta_lr = theta_lr + a_vec[k] * Q_occ[i, k] * Q_vir[v - self.occ_sp, k]
                        theta_res = self.residual_fraction * (delta_sp[i] + delta_sp[v])
                        theta = theta_lr + theta_res
                        qml.DoubleExcitation(theta, wires=[a_i, b_i, a_v, b_v])

            # π-block
            if self.use_pi_blocks and gamma_pi != 0.0:
                spread = gamma_pi / max(1, self.n_qubits)
                for w in range(self.n_qubits):
                    qml.RZ(spread, wires=w)

            # Mixers
            if self.use_mixer:
                self._apply_irrep_mixer(ang_occ=gamma_mix_occ, ang_vir=gamma_mix_vir)

            # Palindromic: second half (echo)
            self._apply_orbital_ring(angle=gamma_vir * 0.5, start_sp=self.occ_sp, count_sp=self.vir_sp)
            self._apply_orbital_ring(angle=gamma_occ * 0.5, start_sp=0, count_sp=self.occ_sp)
