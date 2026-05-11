from typing import cast, Dict, List, Optional, Tuple
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HExOVBBLRv3(BaseVQEAnsatz):
    """HEx-OVB-BLR-v3: Adaptive Orthogonality, Compiler-aware Routing, and Shot-budgeted Heisenberg Ansatz.

    This implementation is number-of-qubits independent and follows an O(N log N)
    pairing schedule with low-rank bilinear parameterization for OV/OO/VV couplings.

    Notes:
        - No measurements are performed here.
        - Trainable parameters (params) are provided externally by the optimizer.
        - Hartree-Fock reference initialization is applied by default.

    Args:
        device: QXMT device wrapper.
        hamiltonian: MolecularHamiltonian (accessed only via allowed get_* methods).
        L (int | None): number of macro layers. Default 2 + ceil(log2(max(n_spatial,1))).
        r_ov (int | None): rank for OV low-rank block. Default ceil(log2(max(n_spatial,1))).
        r_oo (int | None): rank for OO low-rank block. Default min(3, r_ov).
        r_vv (int | None): rank for VV low-rank block. Default min(3, r_ov).
        orthogonality_mode (str): 'hard', 'soft', or 'hybrid'. Default 'hybrid'.
        enforcement_interval (int): enforce orthogonality every k layers (hard/hybrid). Default 2.
        enforce_ov (bool): apply orthogonality to OV factors when active. Default True.
        enforce_oo (bool): apply orthogonality to OO factors when active. Default False.
        enforce_vv (bool): apply orthogonality to VV factors when active. Default False.
        include_pre_z (bool): include initial per-qubit RZ. Default True.
        include_post_z (bool): include final per-qubit RZ. Default True.
        include_fft_block (bool): include global fFFT-like diagonal block. Default True.
        include_local_diag (bool): include local diagonal block. Default True.
        include_rvb (bool): include two matching ZZ entangler layers (RVB-like). Default True.
        include_sx (bool): include cross-spin exchange (XX/YY) layer. Default True.
        include_ov_seed (bool): include OV butterfly seed block. Default True.
        micro_K (int): per-layer uniform micro RZ scalars. Default 1.
        routing_mode (str): 'partial_fswap', 'full_benes', or 'episodic_benes'. Default 'partial_fswap'.
        T_mixing (int | None): mixing rounds for partial_fswap; default ceil(log2(max(n_spatial,1))).
        route_period (int): period for episodic_benes routing. Default 2.
        prepare_hf (bool): prepare Hartree-Fock state using electron count. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        r_ov: Optional[int] = None,
        r_oo: Optional[int] = None,
        r_vv: Optional[int] = None,
        orthogonality_mode: str = "hybrid",
        enforcement_interval: int = 2,
        enforce_ov: bool = True,
        enforce_oo: bool = False,
        enforce_vv: bool = False,
        include_pre_z: bool = True,
        include_post_z: bool = True,
        include_fft_block: bool = True,
        include_local_diag: bool = True,
        include_rvb: bool = True,
        include_sx: bool = True,
        include_ov_seed: bool = True,
        micro_K: int = 1,
        routing_mode: str = "partial_fswap",
        T_mixing: Optional[int] = None,
        route_period: int = 2,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Derived system sizes from Hamiltonian API
        self.n_spatial: int = max(self.n_qubits // 2, 0)
        try:
            n_elec = int(self.hamiltonian.get_electrons())
        except Exception:
            n_elec = 0
        self.n_occ_spatial: int = min(self.n_spatial, max(n_elec // 2, 0))
        self.n_vir: int = max(self.n_spatial - self.n_occ_spatial, 0)

        # Defaults tuned for accuracy vs. cost
        if L is None:
            L = 2 + math.ceil(math.log2(max(self.n_spatial, 1)))
        self.L: int = max(1, int(L))

        if r_ov is None:
            r_ov = max(1, math.ceil(math.log2(max(self.n_spatial, 1))))
        if r_oo is None:
            r_oo = max(1, min(3, r_ov))
        if r_vv is None:
            r_vv = max(1, min(3, r_ov))
        self.r_ov = int(r_ov)
        self.r_oo = int(r_oo)
        self.r_vv = int(r_vv)

        self.orthogonality_mode: str = (
            orthogonality_mode if orthogonality_mode in ("hard", "soft", "hybrid") else "hybrid"
        )
        self.enforcement_interval: int = max(1, int(enforcement_interval))
        self.enforce_ov: bool = bool(enforce_ov)
        self.enforce_oo: bool = bool(enforce_oo)
        self.enforce_vv: bool = bool(enforce_vv)

        self.include_pre_z = bool(include_pre_z)
        self.include_post_z = bool(include_post_z)
        self.include_fft_block = bool(include_fft_block)
        self.include_local_diag = bool(include_local_diag)
        self.include_rvb = bool(include_rvb)
        self.include_sx = bool(include_sx)
        self.include_ov_seed = bool(include_ov_seed)
        self.micro_K = max(0, int(micro_K))
        self.routing_mode = routing_mode if routing_mode in ("partial_fswap", "full_benes", "episodic_benes") else "partial_fswap"
        if T_mixing is None:
            T_mixing = max(1, math.ceil(math.log2(max(self.n_spatial, 1))))
        self.T_mixing = max(1, int(T_mixing))
        self.route_period = max(1, int(route_period))
        self.prepare_hf = bool(prepare_hf)

        # Structural edge sets
        self.on_site_indices: List[int] = [o for o in range(self.n_spatial) if 2 * o + 1 < self.n_qubits]
        self.ring_even_all: List[Tuple[int, int]] = self._ring_edges_subset(0, self.n_spatial, parity=0)
        self.ring_odd_all: List[Tuple[int, int]] = self._ring_edges_subset(0, self.n_spatial, parity=1)
        self.m1_edges: List[Tuple[int, int]] = list(self.ring_even_all)
        self.m2_edges: List[Tuple[int, int]] = list(self.ring_odd_all)

        # Subspace rings for OO and VV
        self.occ_indices: List[int] = list(range(self.n_occ_spatial))
        self.vir_indices: List[int] = list(range(self.n_occ_spatial, self.n_spatial))
        self.occ_ring_even: List[Tuple[int, int]] = self._ring_edges_subset(0, self.n_occ_spatial, parity=0)
        self.occ_ring_odd: List[Tuple[int, int]] = self._ring_edges_subset(0, self.n_occ_spatial, parity=1)
        vv_len = len(self.vir_indices)
        self.vv_ring_even: List[Tuple[int, int]] = self._ring_edges_subset(self.n_occ_spatial, vv_len, parity=0)
        self.vv_ring_odd: List[Tuple[int, int]] = self._ring_edges_subset(self.n_occ_spatial, vv_len, parity=1)

        # OV seed (butterfly) pairs
        self.ov_seed_pairs: List[Tuple[int, int]] = self._ov_butterfly_pairs()

        # Per-layer OV/OO/VV edges
        self.layer_edges_ov: List[List[Tuple[int, int]]] = [self._ov_edges_layer(ell) for ell in range(self.L)]
        self.layer_edges_oo: List[List[Tuple[int, int]]] = [
            (self.occ_ring_even if (ell % 2 == 0) else self.occ_ring_odd) for ell in range(self.L)
        ]
        self.layer_edges_vv: List[List[Tuple[int, int]]] = [
            (self.vv_ring_even if (ell % 2 == 0) else self.vv_ring_odd) for ell in range(self.L)
        ]

        # Parameter slicing
        idx = 0
        self.slices: Dict[str, Tuple[int, int]] = {}

        # Initial per-qubit phases
        if self.include_pre_z:
            self.slices["pre_z"] = (idx, idx + self.n_qubits)
            idx += self.n_qubits
        else:
            self.slices["pre_z"] = (idx, idx)

        # OV seed block
        if self.include_ov_seed:
            self.slices["ov_seed"] = (idx, idx + len(self.ov_seed_pairs))
            idx += len(self.ov_seed_pairs)
        else:
            self.slices["ov_seed"] = (idx, idx)

        # Cross-spin exchange layer
        if self.include_sx:
            self.slices["sx"] = (idx, idx + len(self.ring_even_all))
            idx += len(self.ring_even_all)
        else:
            self.slices["sx"] = (idx, idx)

        # Global fFFT-like diagonal
        if self.include_fft_block:
            self.slices["fft_phi"] = (idx, idx + self.n_spatial)
            idx += self.n_spatial
            self.slices["fft_psi"] = (idx, idx + self.n_spatial)
            idx += self.n_spatial
        else:
            self.slices["fft_phi"] = (idx, idx)
            self.slices["fft_psi"] = (idx, idx)

        # Local diagonal
        if self.include_local_diag:
            self.slices["loc_phi"] = (idx, idx + self.n_spatial)
            idx += self.n_spatial
            self.slices["loc_psi"] = (idx, idx + self.n_spatial)
            idx += self.n_spatial
        else:
            self.slices["loc_phi"] = (idx, idx)
            self.slices["loc_psi"] = (idx, idx)

        # RVB-like entanglers
        if self.include_rvb:
            self.slices["rvb_gamma1"] = (idx, idx + len(self.m1_edges))
            idx += len(self.m1_edges)
            self.slices["rvb_gamma2"] = (idx, idx + len(self.m2_edges))
            idx += len(self.m2_edges)
        else:
            self.slices["rvb_gamma1"] = (idx, idx)
            self.slices["rvb_gamma2"] = (idx, idx)

        # Per-layer low-rank parameter blocks
        self.layer_param_slices: List[Dict[str, Tuple[int, int]]] = []
        for _ell in range(self.L):
            layer_dict: Dict[str, Tuple[int, int]] = {}
            # OV: base + U(r_ov x n_occ) + V(r_ov x n_vir)
            layer_dict["ov_base"] = (idx, idx + 1)
            idx += 1
            layer_dict["ov_U"] = (idx, idx + self.r_ov * self.n_occ_spatial)
            idx += self.r_ov * self.n_occ_spatial
            layer_dict["ov_V"] = (idx, idx + self.r_ov * self.n_vir)
            idx += self.r_ov * self.n_vir
            # OO: base + W(r_oo x n_occ)
            layer_dict["oo_base"] = (idx, idx + 1)
            idx += 1
            layer_dict["oo_W"] = (idx, idx + self.r_oo * self.n_occ_spatial)
            idx += self.r_oo * self.n_occ_spatial
            # VV: base + W(r_vv x n_vir)
            layer_dict["vv_base"] = (idx, idx + 1)
            idx += 1
            layer_dict["vv_W"] = (idx, idx + self.r_vv * self.n_vir)
            idx += self.r_vv * self.n_vir
            # Micro features
            layer_dict["micro"] = (idx, idx + self.micro_K)
            idx += self.micro_K
            self.layer_param_slices.append(layer_dict)

        # Final per-qubit phases
        if self.include_post_z:
            self.slices["post_z"] = (idx, idx + self.n_qubits)
            idx += self.n_qubits
        else:
            self.slices["post_z"] = (idx, idx)

        self.n_params = idx

    # --------------------- index helpers ---------------------
    def _w_alpha(self, o: int) -> Optional[int]:
        w = 2 * o
        return w if w < self.n_qubits else None

    def _w_beta(self, o: int) -> Optional[int]:
        w = 2 * o + 1
        return w if w < self.n_qubits else None

    def _ring_edges_subset(self, start: int, length: int, parity: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if length <= 1:
            return edges
        for i in range(length):
            if (i % 2) == parity:
                a = start + i
                b = start + ((i + 1) % length)
                if a != b:
                    edges.append((a, b))
        return edges

    def _ov_butterfly_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_occ_spatial == 0 or self.n_vir == 0:
            return pairs
        rounds = math.ceil(math.log2(self.n_vir))
        limit = min(self.n_occ_spatial, self.n_vir)
        for t in range(rounds):
            for o in range(limit):
                v_local = (o ^ (1 << t)) % self.n_vir
                v = self.n_occ_spatial + v_local
                if o != v:
                    pairs.append((o, v))
        return pairs

    def _ov_edges_layer(self, ell: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_occ_spatial == 0 or self.n_vir == 0:
            return edges
        m = min(self.n_occ_spatial, self.n_vir)
        shift = ell % max(self.n_vir, 1)
        for o in range(m):
            v_local = (o + shift) % self.n_vir
            v = self.n_occ_spatial + v_local
            edges.append((o, v))
        return edges

    # --------------------- primitive operators ---------------------
    def _apply_heisenberg(self, theta, wa: int, wb: int) -> None:
        qml.IsingXX(phi=theta, wires=[wa, wb])
        qml.IsingYY(phi=theta, wires=[wa, wb])
        qml.IsingZZ(phi=theta, wires=[wa, wb])

    def _apply_heisenberg_spatial(self, theta, o: int, q: int) -> None:
        wa_a = self._w_alpha(o)
        wb_a = self._w_alpha(q)
        wa_b = self._w_beta(o)
        wb_b = self._w_beta(q)
        if wa_a is not None and wb_a is not None:
            self._apply_heisenberg(theta, wa_a, wb_a)
        if wa_b is not None and wb_b is not None:
            self._apply_heisenberg(theta, wa_b, wb_b)

    def _apply_spin_exchange(self, theta, o: int, q: int) -> None:
        oa = self._w_alpha(o)
        ob = self._w_beta(o)
        qa = self._w_alpha(q)
        qb = self._w_beta(q)
        if oa is not None and qb is not None:
            qml.IsingXX(phi=theta, wires=[oa, qb])
            qml.IsingYY(phi=theta, wires=[oa, qb])
        if ob is not None and qa is not None:
            qml.IsingXX(phi=theta, wires=[ob, qa])
            qml.IsingYY(phi=theta, wires=[ob, qa])

    def _apply_matching_zz(self, gamma, edges: List[Tuple[int, int]]) -> None:
        for (o, q) in edges:
            oa = self._w_alpha(o)
            qa = self._w_alpha(q)
            ob = self._w_beta(o)
            qb = self._w_beta(q)
            if oa is not None and qa is not None:
                qml.IsingZZ(phi=gamma, wires=[oa, qa])
            if ob is not None and qb is not None:
                qml.IsingZZ(phi=gamma, wires=[ob, qb])

    def _apply_routing_partial_fswap(self) -> None:
        for t in range(self.T_mixing):
            self._apply_routing_swaps(parity=(t % 2))

    def _apply_routing_full_benes(self) -> None:
        depth = max(1, math.ceil(math.log2(max(self.n_spatial, 1))) * 2)
        for d in range(depth):
            self._apply_routing_swaps(parity=(d % 2))

    def _apply_routing_swaps(self, parity: int) -> None:
        start = parity
        for o in range(start, max(self.n_spatial - 1, 0), 2):
            oa = self._w_alpha(o)
            qa = self._w_alpha(o + 1)
            ob = self._w_beta(o)
            qb = self._w_beta(o + 1)
            if oa is not None and qa is not None:
                qml.SWAP(wires=[oa, qa])
            if ob is not None and qb is not None:
                qml.SWAP(wires=[ob, qb])

    # --------------------- orthogonality utilities ---------------------
    def _gram_schmidt_rows(self, M):
        # Orthonormalize row vectors of M (shape r x n) using Gram-Schmidt.
        # Implemented with qml.numpy to keep differentiability.
        if M.size == 0:
            return M
        R = qml.numpy.array(M)
        r, _ = R.shape
        # Build rows sequentially to avoid boolean-masked where/broadcast that can
        # cause autograd add.at shape issues and NumPy __array_wrap__ warnings.
        rows = [R[i] for i in range(r)]
        for i in range(r):
            vi = rows[i]
            for j in range(i):
                vj = rows[j]
                denom = qml.numpy.maximum(qml.numpy.linalg.norm(vj), 1e-12)
                proj = qml.numpy.dot(vi, vj) / (denom * denom)
                vi = vi - proj * vj
            norm_vi = qml.numpy.maximum(qml.numpy.linalg.norm(vi), 1e-12)
            vi = vi / norm_vi
            rows[i] = vi
        return qml.numpy.stack(rows, axis=0)

    def _maybe_orthonormalize(self, U, active: bool, ell: int) -> qml.numpy.ndarray:
        if not active:
            return U
        if self.orthogonality_mode == "soft":
            return U
        if self.orthogonality_mode in ("hard", "hybrid"):
            if (ell % self.enforcement_interval) == 0:
                return self._gram_schmidt_rows(U)
        return U

    # --------------------- circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Prepare HF reference if requested: fill lowest-energy spin-orbitals
        if self.prepare_hf:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = 0
            for w in range(min(self.n_qubits, max(n_elec, 0))):
                qml.PauliX(wires=w)

        # Initial per-qubit phases
        if self.include_pre_z:
            s, e = self.slices["pre_z"]
            for w in range(self.n_qubits):
                qml.RZ(phi=params[s + w], wires=w)

        # OV seed (butterfly) Heisenberg couplings
        s, e = self.slices["ov_seed"]
        if e - s == len(self.ov_seed_pairs):
            for k, (o, v) in enumerate(self.ov_seed_pairs):
                theta = params[s + k]
                self._apply_heisenberg_spatial(theta, o, v)

        # Cross-spin exchange layer
        s, e = self.slices["sx"]
        if e - s == len(self.ring_even_all):
            for k, (o, q) in enumerate(self.ring_even_all):
                eta = params[s + k]
                self._apply_spin_exchange(eta, o, q)

        # Global fFFT-like diagonal
        s_phi, e_phi = self.slices["fft_phi"]
        s_psi, e_psi = self.slices["fft_psi"]
        if e_phi - s_phi == self.n_spatial and e_psi - s_psi == self.n_spatial:
            # U_fFFT ~ H on each spin wire
            for o in range(self.n_spatial):
                oa = self._w_alpha(o)
                ob = self._w_beta(o)
                if oa is not None:
                    qml.Hadamard(wires=oa)
                if ob is not None:
                    qml.Hadamard(wires=ob)
            for o in range(self.n_spatial):
                phi = params[s_phi + o]
                psi = params[s_psi + o]
                oa = self._w_alpha(o)
                ob = self._w_beta(o)
                if oa is not None:
                    qml.RZ(phi=psi, wires=oa)
                if ob is not None:
                    qml.RZ(phi=psi, wires=ob)
                if oa is not None and ob is not None:
                    qml.IsingZZ(phi=2 * phi, wires=[oa, ob])
            for o in range(self.n_spatial):
                oa = self._w_alpha(o)
                ob = self._w_beta(o)
                if oa is not None:
                    qml.Hadamard(wires=oa)
                if ob is not None:
                    qml.Hadamard(wires=ob)

        # Local diagonal block
        s_phi, e_phi = self.slices["loc_phi"]
        s_psi, e_psi = self.slices["loc_psi"]
        if e_phi - s_phi == self.n_spatial and e_psi - s_psi == self.n_spatial:
            for o in range(self.n_spatial):
                phi = params[s_phi + o]
                psi = params[s_psi + o]
                oa = self._w_alpha(o)
                ob = self._w_beta(o)
                if oa is not None:
                    qml.RZ(phi=psi, wires=oa)
                if ob is not None:
                    qml.RZ(phi=psi, wires=ob)
                if oa is not None and ob is not None:
                    qml.IsingZZ(phi=2 * phi, wires=[oa, ob])

        # RVB-like entanglers
        s, e = self.slices["rvb_gamma1"]
        if e - s == len(self.m1_edges):
            for k, _ in enumerate(self.m1_edges):
                self._apply_matching_zz(params[s + k], self.m1_edges[k : k + 1])
        s, e = self.slices["rvb_gamma2"]
        if e - s == len(self.m2_edges):
            for k, _ in enumerate(self.m2_edges):
                self._apply_matching_zz(params[s + k], self.m2_edges[k : k + 1])

        # Macro layers: low-rank OV/OO/VV + routing + micro phases
        for ell in range(self.L):
            layer = self.layer_param_slices[ell]
            # OV params
            s_b, e_b = layer["ov_base"]
            s_u, e_u = layer["ov_U"]
            s_v, e_v = layer["ov_V"]
            base_ov = params[s_b]
            U_ov = qml.numpy.reshape(params[s_u:e_u], (self.r_ov, max(self.n_occ_spatial, 0))) if self.n_occ_spatial > 0 else qml.numpy.zeros((self.r_ov, 0))
            V_ov = qml.numpy.reshape(params[s_v:e_v], (self.r_ov, max(self.n_vir, 0))) if self.n_vir > 0 else qml.numpy.zeros((self.r_ov, 0))
            U_ov = self._maybe_orthonormalize(U_ov, self.enforce_ov, ell)
            V_ov = self._maybe_orthonormalize(V_ov, self.enforce_ov, ell)

            # OO params
            s_b, e_b = layer["oo_base"]
            s_w, e_w = layer["oo_W"]
            base_oo = params[s_b]
            W_oo = qml.numpy.reshape(params[s_w:e_w], (self.r_oo, max(self.n_occ_spatial, 0))) if self.n_occ_spatial > 0 else qml.numpy.zeros((self.r_oo, 0))
            W_oo = self._maybe_orthonormalize(W_oo, self.enforce_oo, ell)

            # VV params
            s_b, e_b = layer["vv_base"]
            s_w, e_w = layer["vv_W"]
            base_vv = params[s_b]
            W_vv = qml.numpy.reshape(params[s_w:e_w], (self.r_vv, max(self.n_vir, 0))) if self.n_vir > 0 else qml.numpy.zeros((self.r_vv, 0))
            W_vv = self._maybe_orthonormalize(W_vv, self.enforce_vv, ell)

            # Apply OV edges
            for (o, v) in self.layer_edges_ov[ell]:
                if self.n_occ_spatial > 0 and self.n_vir > 0:
                    ov_val = base_ov
                    for t in range(self.r_ov):
                        ov_val = ov_val + U_ov[t, o] * V_ov[t, v - self.n_occ_spatial]
                    self._apply_heisenberg_spatial(ov_val, o, v)

            # Apply OO edges (symmetric bilinear)
            for (i, j) in self.layer_edges_oo[ell]:
                if self.n_occ_spatial > 1:
                    oo_val = base_oo
                    for t in range(self.r_oo):
                        oo_val = oo_val + W_oo[t, i] * W_oo[t, j]
                    self._apply_heisenberg_spatial(oo_val, i, j)

            # Apply VV edges (symmetric bilinear)
            for (i, j) in self.layer_edges_vv[ell]:
                if self.n_vir > 1:
                    # shift indices to local virtual space
                    li = i - self.n_occ_spatial
                    lj = j - self.n_occ_spatial
                    vv_val = base_vv
                    for t in range(self.r_vv):
                        vv_val = vv_val + W_vv[t, li] * W_vv[t, lj]
                    self._apply_heisenberg_spatial(vv_val, i, j)

            # Routing according to compiler-aware policy
            if self.routing_mode == "partial_fswap":
                self._apply_routing_partial_fswap()
            elif self.routing_mode == "full_benes":
                self._apply_routing_full_benes()
            else:  # episodic_benes
                if (ell % self.route_period) == 0:
                    self._apply_routing_full_benes()
                else:
                    # light mixing step
                    self._apply_routing_swaps(parity=(ell % 2))

            # Micro features: uniform phases per layer
            s_m, e_m = layer["micro"]
            for k in range(self.micro_K):
                lam = params[s_m + k]
                for w in range(self.n_qubits):
                    qml.RZ(phi=lam, wires=w)

        # Final per-qubit phases
        if self.include_post_z:
            s, e = self.slices["post_z"]
            for w in range(self.n_qubits):
                qml.RZ(phi=params[s + w], wires=w)
