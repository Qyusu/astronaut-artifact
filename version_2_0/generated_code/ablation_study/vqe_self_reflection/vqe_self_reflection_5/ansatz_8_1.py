from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional


class SPJ_GC_fSim_ovv(BaseVQEAnsatz):
    """SPJ-GC-fSim-ovv (final refined)

    Layered, number- and Sz-preserving ansatz with five blocks per layer:
      A: low-rank occ-virt fSim-style (XY + ZZ) matchgates with α/β tying
      B: thin oo/vv Givens patches (ring) with tied angles
      C: low-rank singlet pair-hopping (approximated by tied XY on α/β)
      D: commuting spin-free Jastrow (low-rank ZZ)
      E: gate-reuse commutator U_gc using small ε

    Low-rank expansions are built from deterministic, orthonormal DCT-II bases
    so the ansatz is device- and size-agnostic (no integral access assumed).

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian (only get_* accessors are used)
        depth: number of layers L
        rank_ov: rank for occ-virt low-rank expansion (auto if None)
        rank_pair: rank for pair-hopping expansion (auto if None)
        rank_j: rank for Jastrow expansion (auto if None)
        use_gc: whether to include the commutator block E per layer
        epsilon0: base ε used in block E (anneal externally if desired)
        epsilon_min: kept for compatibility; not used internally
        tau_epsilon: kept for compatibility; not used internally
        patch_topology: 'ring' (default). Reserved for future options.

    Notes:
        - Parameters "params" are passed to circuit() by the optimizer.
        - This implementation prepares a RHF-like reference: fills α then β.
        - α/β tying is enforced by applying identical parameters to spin pairs
          (2i, 2a) and (2i+1, 2a+1), assuming wire layout [iα, iβ].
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
        epsilon0: float = 0.20,
        epsilon_min: float = 0.04,
        tau_epsilon: float = 100.0,
        patch_topology: str = "ring",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (allowed accessors only)
        n_qubits = self.hamiltonian.get_n_qubits()
        try:
            n_spin_orbs = self.hamiltonian.get_spin_orbitals()
            if n_spin_orbs is None:
                n_spin_orbs = n_qubits
        except Exception:
            n_spin_orbs = n_qubits

        # Respect the actual device wire count if available to avoid out-of-range wires
        dev_nw: Optional[int] = None

        def _try_get_num_wires(obj) -> Optional[int]:
            if obj is None:
                return None
            # direct numeric attributes
            for name in ("num_wires", "n_wires", "num_qubits"):
                if hasattr(obj, name):
                    val = getattr(obj, name)
                    try:
                        return int(val() if callable(val) else val)
                    except Exception:
                        pass
            # wires container
            w = getattr(obj, "wires", None)
            if w is not None:
                try:
                    return int(len(w))
                except Exception:
                    try:
                        return int(len(list(w)))
                    except Exception:
                        pass
            return None

        try:
            # check the wrapper itself
            dev_nw = _try_get_num_wires(self.device)
            # common nested attributes where the underlying PennyLane device may live
            if dev_nw is None:
                for attr in ("device", "qml_device", "_device", "inner_device", "dev", "backend", "pl_device", "_pl_device"):
                    inner = getattr(self.device, attr, None)
                    dev_nw = _try_get_num_wires(inner)
                    if dev_nw is not None:
                        break
        except Exception:
            dev_nw = None

        # Never exceed either the Hamiltonian or device wire counts
        n_qubits_final = int(
            min(
                n_qubits,
                n_spin_orbs,
                dev_nw if dev_nw is not None else n_qubits,
            )
        )
        self.n_qubits = n_qubits_final
        self.n_spatial = max(1, self.n_qubits // 2)

        # Electron numbers
        try:
            ne = int(self.hamiltonian.get_electrons())
        except Exception:
            ne = min(self.n_qubits, 2 * self.n_spatial)
        self.n_electrons = max(0, min(ne, self.n_qubits))

        # Reference (closed-shell preferred)
        self.n_alpha_ref = min(self.n_spatial, (self.n_electrons + 1) // 2)
        self.n_beta_ref = min(self.n_spatial, self.n_electrons // 2)

        # Occ/virt partitions in spatial-orbital index
        self.n_occ_spatial = min(self.n_spatial, self.n_electrons // 2)
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.virt_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Ranks (conservative defaults for accuracy with capped growth)
        def _cap(val: int, hi: int) -> int:
            return max(0, min(val, hi))

        r_ov_auto = _cap(4, min(self.n_occ_spatial, max(1, self.n_spatial - self.n_occ_spatial)))
        r_pair_auto = _cap(2, self.n_spatial)
        r_j_auto = _cap(3, self.n_spatial)

        self.R_ov = int(_cap(rank_ov if rank_ov is not None else r_ov_auto, r_ov_auto))
        self.R_pair = int(_cap(rank_pair if rank_pair is not None else r_pair_auto, r_pair_auto))
        self.R_J = int(_cap(rank_j if rank_j is not None else r_j_auto, r_j_auto))

        self.depth = int(max(1, depth))
        self.use_gc = bool(use_gc)
        self.epsilon0 = float(epsilon0)
        self.epsilon_min = float(epsilon_min)
        self.tau_epsilon = float(tau_epsilon)
        self.patch_topology = patch_topology

        # Precompute deterministic orthonormal bases (DCT-II columns)
        # U_occ (n_occ x R_ov), V_virt (n_virt x R_ov), s_pair (n_spatial x R_pair), L_j (n_spatial x R_J)
        # Use PennyLane's wrapped numpy to avoid NumPy subclass warnings
        from pennylane import numpy as _np

        def dct_ortho(n: int, r: int) -> _np.ndarray:
            if n <= 0 or r <= 0:
                return _np.zeros((max(n, 1), 0))
            m = _np.arange(n, dtype=float)
            k = _np.arange(r, dtype=float)
            M = _np.cos(_np.pi * (m[:, None] + 0.5) * (k[None, :]) / float(n))
            # Orthonormal scaling for DCT-II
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

        # Thin patch topologies (ring by default)
        self.M_o: List[Tuple[int, int]] = []
        if n_occ > 1:
            for i in range(n_occ - 1):
                self.M_o.append((self.occ_spatial[i], self.occ_spatial[i + 1]))
            if patch_topology == "ring" and n_occ > 2:
                self.M_o.append((self.occ_spatial[-1], self.occ_spatial[0]))

        self.M_v: List[Tuple[int, int]] = []
        if n_virt > 1:
            for j in range(n_virt - 1):
                a = self.virt_spatial[j]
                b = self.virt_spatial[j + 1]
                self.M_v.append((a, b))
            if patch_topology == "ring" and n_virt > 2:
                self.M_v.append((self.virt_spatial[-1], self.virt_spatial[0]))

        # FSN for pair hopping: nearest-neighbor spatial pairs
        self.FSN: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.n_spatial - 1)]

        # Jastrow pairs: all spatial p<q (spin-free constructed from spatial)
        self.J_pairs: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]

        # Parameter counting per layer: [a_r (R_ov), f_r (R_ov), eta_oo (1), eta_vv (1), c_k (R_pair), b_t (R_J)]
        self._per_layer = 2 * self.R_ov + 2 + self.R_pair + self.R_J
        self.n_params = self.depth * self._per_layer

    # ------------------------- helper utilities -------------------------
    @staticmethod
    def _rz_phase(phi: float, wire: int) -> None:
        qml.RZ(phi=phi, wires=wire)

    @staticmethod
    def _zz_exp(phi: float, wires: Tuple[int, int]) -> None:
        # Implements exp(-i phi/2 Z⊗Z)
        qml.CNOT(wires=[wires[0], wires[1]])
        qml.RZ(phi=phi, wires=wires[1])
        qml.CNOT(wires=[wires[0], wires[1]])

    @staticmethod
    def _xx_exp(theta: float, wires: Tuple[int, int]) -> None:
        # Implements exp(-i theta/2 X⊗X)
        qml.CNOT(wires=[wires[0], wires[1]])
        qml.RX(phi=theta, wires=wires[1])
        qml.CNOT(wires=[wires[0], wires[1]])

    @classmethod
    def _xy_exp(cls, theta: float, wires: Tuple[int, int]) -> None:
        # Implements exp(-i theta/2 (XX + YY)) using commuting factors
        # e^{-i θ/2 XX}
        cls._xx_exp(theta=theta, wires=wires)
        # e^{-i θ/2 YY} = (RZ(pi/2)⊗RZ(pi/2)) e^{-i θ/2 XX} (RZ(-pi/2)⊗RZ(-pi/2))
        qml.RZ(phi=qml.numpy.pi / 2.0, wires=wires[0])
        qml.RZ(phi=qml.numpy.pi / 2.0, wires=wires[1])
        cls._xx_exp(theta=theta, wires=wires)
        qml.RZ(phi=-qml.numpy.pi / 2.0, wires=wires[0])
        qml.RZ(phi=-qml.numpy.pi / 2.0, wires=wires[1])

    def _wire(self, spatial_index: int, spin: int) -> Optional[int]:
        w = 2 * spatial_index + spin
        return w if 0 <= w < self.n_qubits else None

    # ------------------------- blocks -------------------------
    def _block_A_fsim(self, a_vec, f_vec, scale: float = 1.0) -> None:
        # Low-rank ov: θ = sum_r a_r U_occ[i,r] V_virt[a,r]; φ similar with f_r
        if self.R_ov == 0 or len(self.occ_spatial) == 0 or len(self.virt_spatial) == 0:
            return
        for i_loc, p in enumerate(self.occ_spatial):
            for a_loc, q in enumerate(self.virt_spatial):
                # Compute low-rank expansions
                if self.R_ov > 0:
                    theta_pq = scale * qml.numpy.dot(a_vec, self.U_occ[i_loc, :] * self.V_virt[a_loc, :])
                    phi_pq = scale * qml.numpy.dot(f_vec, self.U_occ[i_loc, :] * self.V_virt[a_loc, :])
                else:
                    theta_pq = 0.0
                    phi_pq = 0.0
                for s in (0, 1):
                    w1 = self._wire(p, s)
                    w2 = self._wire(q, s)
                    if w1 is None or w2 is None:
                        continue
                    # ZZ(φ): exp(-i φ/2 Z.Z)
                    if not qml.math.allclose(phi_pq, 0.0):
                        self._zz_exp(phi=phi_pq, wires=(w1, w2))
                    # XY(θ)
                    if not qml.math.allclose(theta_pq, 0.0):
                        self._xy_exp(theta=theta_pq, wires=(w1, w2))

    def _block_B_patches(self, eta_oo: float, eta_vv: float) -> None:
        # Thin Givens patches in oo and vv partitions (ring)
        if (abs(eta_oo) > 0.0) and len(self.M_o) > 0:
            for (i, j) in self.M_o:
                for s in (0, 1):
                    wi = self._wire(i, s)
                    wj = self._wire(j, s)
                    if wi is None or wj is None:
                        continue
                    self._xy_exp(theta=eta_oo, wires=(wi, wj))
        if (abs(eta_vv) > 0.0) and len(self.M_v) > 0:
            for (a, b) in self.M_v:
                for s in (0, 1):
                    wa = self._wire(a, s)
                    wb = self._wire(b, s)
                    if wa is None or wb is None:
                        continue
                    self._xy_exp(theta=eta_vv, wires=(wa, wb))

    def _block_C_pair(self, c_vec) -> None:
        # Low-rank pair hopping (approx.): κ(p,q) = sum_k c_k s_k(p)s_k(q)
        if self.R_pair == 0 or len(self.FSN) == 0:
            return
        for (p, q) in self.FSN:
            kappa_pq = qml.numpy.dot(c_vec, self.s_pair[p, :] * self.s_pair[q, :])
            if qml.math.allclose(kappa_pq, 0.0):
                continue
            for s in (0, 1):
                wp = self._wire(p, s)
                wq = self._wire(q, s)
                if wp is None or wq is None:
                    continue
                self._xy_exp(theta=kappa_pq, wires=(wp, wq))

    def _block_D_jastrow(self, b_vec, scale: float = 1.0) -> None:
        # γ(p,q) = sum_t b_t L[p,t] L[q,t]; apply ZZ with φ = -γ/2 on all spin combinations
        if self.R_J == 0 or len(self.J_pairs) == 0:
            return
        for (p, q) in self.J_pairs:
            gamma_pq = scale * qml.numpy.dot(b_vec, self.L_j[p, :] * self.L_j[q, :])
            if qml.math.allclose(gamma_pq, 0.0):
                continue
            phi = -0.5 * gamma_pq  # exp(-i φ/2 Z.Z) matches two-body Jastrow part
            for s1 in (0, 1):
                for s2 in (0, 1):
                    w1 = self._wire(p, s1)
                    w2 = self._wire(q, s2)
                    if w1 is None or w2 is None:
                        continue
                    self._zz_exp(phi=phi, wires=(w1, w2))

    # ------------------------- circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-fSim-ovv ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,) with per-layer slices:
                [a_r (R_ov), f_r (R_ov), eta_oo, eta_vv, c_k (R_pair), b_t (R_J)] × depth
        """
        # Prepare RHF-like reference |1..1 0..0> in α then β partitions
        # α spins on wires 2i, β on wires 2i+1
        for i in range(self.n_alpha_ref):
            w = self._wire(i, 0)
            if w is not None:
                qml.PauliX(wires=w)
        for i in range(self.n_beta_ref):
            w = self._wire(i, 1)
            if w is not None:
                qml.PauliX(wires=w)

        # Layered structure
        idx = 0
        for _layer in range(self.depth):
            # Slice parameters for this layer
            a_vec = params[idx : idx + self.R_ov]
            idx += self.R_ov
            f_vec = params[idx : idx + self.R_ov]
            idx += self.R_ov
            eta_oo = params[idx] if self._per_layer > 0 else 0.0
            idx += 1
            eta_vv = params[idx] if self._per_layer > 1 else 0.0
            idx += 1
            c_vec = params[idx : idx + self.R_pair]
            idx += self.R_pair
            b_vec = params[idx : idx + self.R_J]
            idx += self.R_J

            # Block A
            self._block_A_fsim(a_vec=a_vec, f_vec=f_vec, scale=1.0)
            # Block B
            self._block_B_patches(eta_oo=eta_oo, eta_vv=eta_vv)
            # Block C
            self._block_C_pair(c_vec=c_vec)
            # Block D
            self._block_D_jastrow(b_vec=b_vec, scale=1.0)
            # Block E: commutator with small ε (gate reuse)
            if self.use_gc:
                eps = self.epsilon0  # could be annealed externally by changing attribute
                if eps != 0.0:
                    # +ε
                    self._block_A_fsim(a_vec=a_vec, f_vec=f_vec, scale=+eps)
                    self._block_D_jastrow(b_vec=b_vec, scale=+eps)
                    # -ε
                    self._block_A_fsim(a_vec=a_vec, f_vec=f_vec, scale=-eps)
                    self._block_D_jastrow(b_vec=b_vec, scale=-eps)
