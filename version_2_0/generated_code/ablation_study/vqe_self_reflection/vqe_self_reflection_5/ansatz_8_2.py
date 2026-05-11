from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional


class SPJ_GC_fSim_ovv_SparsePair(BaseVQEAnsatz):
    """SPJ-GC-fSim-ovv+SparsePair (final refined)

    Fixed-structure, particle- and Sz-conserving ansatz with five blocks per layer:
      A: low-rank occ–virt fSim-style (XY + ZZ) matchgates with α/β tying
      B: thin oo/vv Givens patches (ring)
      C: singlet pair-hopping with low-rank backbone + static sparse overlay on top-K pairs
      D: commuting spin-free ZZ Jastrow (low-rank)
      E: live-coupled commutator using reused A and D blocks with trainable ε per layer

    Deterministic, size-agnostic classical preprocessing builds orthonormal DCT-II
    bases for low-rank factors and a static sparse-pair set T_K using ring distances.

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        depth: number of layers L (recommended default 2)
        rank_ov: low-rank R_ov for occ–virt; if None, auto small rank by heuristics
        rank_pair: low-rank R_pair for pair hopping; if None, auto
        rank_j: low-rank R_J for Jastrow; if None, auto
        use_gc: include commutator block E per layer
        sparse_overlay: enable sparse overlay δκ on top-K spatial pairs
        rho_max: density factor controlling K_max = floor(rho_max * n_spatial)
        sparse_K: explicit K for sparse overlay; if None, uses K_max
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 2,
        rank_ov: Optional[int] = None,
        rank_pair: Optional[int] = None,
        rank_j: Optional[int] = None,
        use_gc: bool = True,
        sparse_overlay: bool = True,
        rho_max: float = 2.0,
        sparse_K: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (allowed accessors only)
        n_qubits = self.hamiltonian.get_n_qubits()
        try:
            n_spin_orbs = self.hamiltonian.get_spin_orbitals()
            if n_spin_orbs is None:
                n_spin_orbs = n_qubits
        except Exception:
            n_spin_orbs = n_qubits
        # Use the Hamiltonian/device qubit count to match the device wires
        self.n_qubits = int(n_qubits)
        self.n_spatial = max(1, self.n_qubits // 2)

        # Electron numbers (closed-shell preference for init)
        try:
            ne = int(self.hamiltonian.get_electrons())
        except Exception:
            ne = min(self.n_qubits, 2 * self.n_spatial)
        self.n_electrons = max(0, min(ne, self.n_qubits))
        self.n_alpha_ref = min(self.n_spatial, (self.n_electrons + 1) // 2)
        self.n_beta_ref = min(self.n_spatial, self.n_electrons // 2)

        # Occ/virt partitions (spatial)
        self.n_occ_spatial = min(self.n_spatial, self.n_electrons // 2)
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.virt_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Ranks (high-accuracy small defaults with caps)
        def _cap(val: int, hi: int) -> int:
            return max(0, min(val, hi))

        r_ov_auto = _cap(4, min(self.n_occ_spatial, max(1, self.n_spatial - self.n_occ_spatial)))
        r_pair_auto = _cap(3, self.n_spatial)
        r_j_auto = _cap(3, self.n_spatial)
        self.R_ov = int(_cap(rank_ov if rank_ov is not None else r_ov_auto, r_ov_auto))
        self.R_pair = int(_cap(rank_pair if rank_pair is not None else r_pair_auto, r_pair_auto))
        self.R_J = int(_cap(rank_j if rank_j is not None else r_j_auto, r_j_auto))

        self.depth = int(max(1, depth))
        self.use_gc = bool(use_gc)
        self.sparse_overlay = bool(sparse_overlay)
        self.rho_max = float(max(0.0, rho_max))
        self.sparse_K = None if sparse_K is None else int(max(0, sparse_K))

        # Deterministic orthonormal bases (DCT-II)
        import numpy as _np

        def dct_ortho(n: int, r: int) -> _np.ndarray:
            if n <= 0 or r <= 0:
                return _np.zeros((max(n, 1), 0))
            m = _np.arange(n, dtype=float)
            k = _np.arange(r, dtype=float)
            M = _np.cos(_np.pi * (m[:, None] + 0.5) * (k[None, :]) / float(n))
            M[:, 0:1] *= _np.sqrt(1.0 / n)
            if r > 1:
                M[:, 1:] *= _np.sqrt(2.0 / n)
            return M

        n_occ = len(self.occ_spatial)
        n_virt = len(self.virt_spatial)
        self.U_occ = qml.numpy.array(dct_ortho(n_occ, self.R_ov)) if self.R_ov > 0 else qml.numpy.zeros((n_occ, 0))
        self.V_virt = qml.numpy.array(dct_ortho(n_virt, self.R_ov)) if self.R_ov > 0 else qml.numpy.zeros((n_virt, 0))
        self.s_pair = qml.numpy.array(dct_ortho(self.n_spatial, self.R_pair)) if self.R_pair > 0 else qml.numpy.zeros((self.n_spatial, 0))
        self.L_j = qml.numpy.array(dct_ortho(self.n_spatial, self.R_J)) if self.R_J > 0 else qml.numpy.zeros((self.n_spatial, 0))

        # Thin oo/vv patch (ring)
        self.M_o: List[Tuple[int, int]] = []
        if n_occ > 1:
            for i in range(n_occ - 1):
                self.M_o.append((self.occ_spatial[i], self.occ_spatial[i + 1]))
            if n_occ > 2:
                self.M_o.append((self.occ_spatial[-1], self.occ_spatial[0]))
        self.M_v: List[Tuple[int, int]] = []
        if n_virt > 1:
            for j in range(n_virt - 1):
                a = self.virt_spatial[j]
                b = self.virt_spatial[j + 1]
                self.M_v.append((a, b))
            if n_virt > 2:
                self.M_v.append((self.virt_spatial[-1], self.virt_spatial[0]))

        # Pair-hopping FSN (nearest-neighbor spatial)
        self.FSN: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.n_spatial - 1)]

        # Static sparse overlay T_K: deterministic ring-distance fill up to K
        # Build all unique spatial pairs p<q sorted by |p-q| ascending
        all_pairs: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        all_pairs.sort(key=lambda pq: (abs(pq[1] - pq[0]), pq[0], pq[1]))
        K_max = int(min(len(all_pairs), round(self.rho_max * self.n_spatial)))
        if self.sparse_K is not None:
            K_sel = int(min(max(0, self.sparse_K), len(all_pairs)))
        else:
            K_sel = K_max
        self.T_K: List[Tuple[int, int]] = all_pairs[:K_sel] if self.sparse_overlay else []

        # Jastrow pairs: all spatial p<q (apply over both spins inside block)
        self.J_pairs: List[Tuple[int, int]] = all_pairs.copy()

        # Per-layer parameter structure:
        # [a_r (R_ov), f_r (R_ov), eta_oo (1), eta_vv (1), c_k (R_pair), b_t (R_J), delta_k (|T_K|), eps (1 if use_gc)]
        self._per_layer = 2 * self.R_ov + 2 + self.R_pair + self.R_J + len(self.T_K) + (1 if self.use_gc else 0)
        self.n_params = self.depth * self._per_layer

    # ------------------------- helpers -------------------------
    def _wire(self, spatial_index: int, spin: int) -> Optional[int]:
        w = 2 * spatial_index + spin
        return w if 0 <= w < self.n_qubits else None

    @staticmethod
    def _zz_exp(phi: float, w0: int, w1: int) -> None:
        # exp(-i phi/2 Z⊗Z)
        qml.CNOT(wires=[w0, w1])
        qml.RZ(phi, wires=w1)
        qml.CNOT(wires=[w0, w1])

    @staticmethod
    def _xx_exp(theta: float, w0: int, w1: int) -> None:
        # exp(-i theta/2 X⊗X)
        qml.CNOT(wires=[w0, w1])
        qml.RX(theta, wires=w1)
        qml.CNOT(wires=[w0, w1])

    def _xy_exp(self, theta: float, w0: int, w1: int) -> None:
        # exp(-i theta/2 (XX + YY)) via two commuting factors
        self._xx_exp(theta=theta, w0=w0, w1=w1)
        qml.RZ(qml.numpy.pi / 2.0, wires=w0)
        qml.RZ(qml.numpy.pi / 2.0, wires=w1)
        self._xx_exp(theta=theta, w0=w0, w1=w1)
        qml.RZ(-qml.numpy.pi / 2.0, wires=w0)
        qml.RZ(-qml.numpy.pi / 2.0, wires=w1)

    # ------------------------- blocks -------------------------
    def _block_A_fsim(self, a_vec, f_vec, scale: float = 1.0) -> None:
        if self.R_ov == 0 or len(self.occ_spatial) == 0 or len(self.virt_spatial) == 0:
            return
        for i_loc, p in enumerate(self.occ_spatial):
            for a_loc, q in enumerate(self.virt_spatial):
                theta_pq = scale * qml.numpy.dot(a_vec, self.U_occ[i_loc, :] * self.V_virt[a_loc, :]) if self.R_ov > 0 else 0.0
                phi_pq = scale * qml.numpy.dot(f_vec, self.U_occ[i_loc, :] * self.V_virt[a_loc, :]) if self.R_ov > 0 else 0.0
                for s in (0, 1):
                    w0 = self._wire(p, s)
                    w1 = self._wire(q, s)
                    if w0 is None or w1 is None:
                        continue
                    if phi_pq != 0.0:
                        self._zz_exp(phi=phi_pq, w0=w0, w1=w1)
                    if theta_pq != 0.0:
                        self._xy_exp(theta=theta_pq, w0=w0, w1=w1)

    def _block_B_patches(self, eta_oo: float, eta_vv: float) -> None:
        if abs(eta_oo) > 0.0 and len(self.M_o) > 0:
            for (i, j) in self.M_o:
                for s in (0, 1):
                    wi = self._wire(i, s)
                    wj = self._wire(j, s)
                    if wi is None or wj is None:
                        continue
                    self._xy_exp(theta=eta_oo, w0=wi, w1=wj)
        if abs(eta_vv) > 0.0 and len(self.M_v) > 0:
            for (a, b) in self.M_v:
                for s in (0, 1):
                    wa = self._wire(a, s)
                    wb = self._wire(b, s)
                    if wa is None or wb is None:
                        continue
                    self._xy_exp(theta=eta_vv, w0=wa, w1=wb)

    def _block_C_pair(self, c_vec, delta_vec) -> None:
        # Low-rank backbone on FSN
        if self.R_pair > 0 and len(self.FSN) > 0:
            for (p, q) in self.FSN:
                kappa_pq = qml.numpy.dot(c_vec, self.s_pair[p, :] * self.s_pair[q, :])
                if kappa_pq == 0.0:
                    continue
                for s in (0, 1):
                    wp = self._wire(p, s)
                    wq = self._wire(q, s)
                    if wp is None or wq is None:
                        continue
                    self._xy_exp(theta=kappa_pq, w0=wp, w1=wq)
        # Sparse overlay δκ on T_K
        if len(self.T_K) > 0:
            for idx, (p, q) in enumerate(self.T_K):
                # Avoid casting to Python float to remain compatible with autograd/ArrayBox
                delta = delta_vec[idx] if idx < len(delta_vec) else 0.0
                if delta == 0.0:
                    continue
                for s in (0, 1):
                    wp = self._wire(p, s)
                    wq = self._wire(q, s)
                    if wp is None or wq is None:
                        continue
                    self._xy_exp(theta=delta, w0=wp, w1=wq)

    def _block_D_jastrow(self, b_vec, scale: float = 1.0) -> None:
        if self.R_J == 0 or len(self.J_pairs) == 0:
            return
        for (p, q) in self.J_pairs:
            gamma_pq = scale * qml.numpy.dot(b_vec, self.L_j[p, :] * self.L_j[q, :])
            if gamma_pq == 0.0:
                continue
            phi = -0.5 * gamma_pq
            for s0 in (0, 1):
                for s1 in (0, 1):
                    w0 = self._wire(p, s0)
                    w1 = self._wire(q, s1)
                    if w0 is None or w1 is None:
                        continue
                    self._zz_exp(phi=phi, w0=w0, w1=w1)

    # ------------------------- circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SPJ-GC-fSim-ovv+SparsePair circuit.

        Param layout per layer:
            [a_r (R_ov), f_r (R_ov), eta_oo, eta_vv, c_k (R_pair), b_t (R_J), delta_k (|T_K|), eps (if use_gc)]
        """
        # RHF-like reference (fills α then β)
        for i in range(self.n_alpha_ref):
            w = self._wire(i, 0)
            if w is not None:
                qml.PauliX(wires=w)
        for i in range(self.n_beta_ref):
            w = self._wire(i, 1)
            if w is not None:
                qml.PauliX(wires=w)

        idx = 0
        for _ in range(self.depth):
            a_vec = params[idx : idx + self.R_ov]
            idx += self.R_ov
            f_vec = params[idx : idx + self.R_ov]
            idx += self.R_ov
            eta_oo = params[idx] if (self.R_ov is not None or True) else 0.0
            idx += 1
            eta_vv = params[idx] if (self.R_ov is not None or True) else 0.0
            idx += 1
            c_vec = params[idx : idx + self.R_pair]
            idx += self.R_pair
            b_vec = params[idx : idx + self.R_J]
            idx += self.R_J
            delta_vec = params[idx : idx + len(self.T_K)]
            idx += len(self.T_K)
            eps = 0.0
            if self.use_gc:
                eps = params[idx]
                idx += 1

            # A, B, C, D
            self._block_A_fsim(a_vec=a_vec, f_vec=f_vec, scale=1.0)
            self._block_B_patches(eta_oo=eta_oo, eta_vv=eta_vv)
            self._block_C_pair(c_vec=c_vec, delta_vec=delta_vec)
            self._block_D_jastrow(b_vec=b_vec, scale=1.0)

            # E: commutator via reuse with ±ε
            if self.use_gc and eps != 0.0:
                self._block_A_fsim(a_vec=a_vec, f_vec=f_vec, scale=eps)
                self._block_D_jastrow(b_vec=b_vec, scale=eps)
                self._block_A_fsim(a_vec=a_vec, f_vec=f_vec, scale=-1.0 * eps)
                self._block_D_jastrow(b_vec=b_vec, scale=-1.0 * eps)
