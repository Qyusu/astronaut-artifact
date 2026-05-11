from typing import List, Optional, Tuple, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FsnOnbSu2AgpmodeBridgeFsnBoosters(BaseVQEAnsatz):
    """FSN-ONB-SU2-AGPmode-BridgeFSN-Boosters.

    A number-conserving, SU(2)-selective ansatz with FSN-style nearest-neighbour scheduling,
    collective AGP-like bin modes, bridge couplings between bins, and local boosters.

    Defaults aim for high accuracy with stable trainability while keeping resources modest.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        bins: int = 4,
        r_xy1: int = 4,
        r_xy2: int = 2,
        r_ex: int = 2,
        r_pair: int = 2,
        tau_mode: float = 0.99,
        enforce_su2_selective: bool = True,
        rho_threshold: float = 5e-5,
        deltaE_abs: float = 5e-4,
        weight_matrix: Optional[np.ndarray] = None,
        seed: int = 7,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin = self.hamiltonian.get_spin_orbitals()
        if not n_spin:
            n_spin = self.n_qubits
        # Do not exceed the actual number of available qubits to avoid device wire mismatches
        self.n_spin = int(min(int(n_spin), int(self.n_qubits)))
        self.n_spatial = max(1, self.n_spin // 2)

        # Electrons (closed/open shell default)
        ne = self.hamiltonian.get_electrons()
        if ne is None:
            ne = min(self.n_spin, 2 * (self.n_spatial // 2))
        ne = int(ne)
        self.n_alpha = ne // 2 + (ne % 2)
        self.n_beta = ne // 2

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.bins = max(1, int(min(bins, self.n_spatial)))
        self.r_xy1 = max(0, int(r_xy1))
        self.r_xy2 = max(0, int(r_xy2))
        self.r_ex = max(0, int(r_ex))
        self.r_pair = max(0, int(r_pair))
        self.tau_mode = float(tau_mode)
        self.enforce_su2_selective = bool(enforce_su2_selective)
        self.rho_threshold = float(rho_threshold)
        self.deltaE_abs = float(deltaE_abs)
        self.rng = np.random.default_rng(seed)

        # Synthetic symmetric weight matrix if none provided (decays with distance)
        m = self.n_spatial
        if weight_matrix is None:
            W = np.zeros((m, m), dtype=float)
            for i in range(m):
                for j in range(m):
                    if i != j:
                        W[i, j] = 1.0 / (1.0 + abs(i - j))
        else:
            W = np.array(weight_matrix, dtype=float)
            if W.shape != (m, m):
                W = np.zeros((m, m), dtype=float)
                for i in range(m):
                    for j in range(m):
                        if i != j:
                            W[i, j] = 1.0 / (1.0 + abs(i - j))
        W = 0.5 * (W + W.T)
        np.fill_diagonal(W, 0.0)
        self.W = W

        # Bin partitioning
        self.bins_slices = self._build_bins(m, self.bins)

        # AGP-like per-bin star modes (anchor + weighted spokes)
        self.agp_modes = self._prepare_agp_modes(self.bins_slices, self.tau_mode)

        # SU(2) selective flags for nearest-neighbour edges
        self.nn_edges = [(i, i + 1) for i in range(max(0, m - 1))]
        self.su2_nn_flags = self._build_su2_flags(self.nn_edges)

        # Parameter accounting per layer
        self._sec_sizes = self._compute_section_sizes_per_layer()
        self._params_per_layer = sum(size for _, size in self._sec_sizes)
        self.n_params = self.layers * self._params_per_layer

    # ---------------- helpers ----------------
    @staticmethod
    def _build_bins(m: int, num_bins: int) -> List[slice]:
        sizes = [m // num_bins + (1 if k < (m % num_bins) else 0) for k in range(num_bins)]
        bins_slices: List[slice] = []
        s = 0
        for sz in sizes:
            if sz > 0:
                bins_slices.append(slice(s, s + sz))
            s += sz
        return bins_slices

    def _prepare_agp_modes(self, bins_slices: List[slice], tau_mode: float) -> List[dict]:
        modes: List[dict] = []
        for sl in bins_slices:
            idxs = np.arange(sl.start, sl.stop)
            s = len(idxs)
            if s == 0:
                continue
            center = (sl.start + sl.stop - 1) / 2.0
            sigma = max(1.0, 0.5 * s)
            w = np.exp(-((idxs - center) ** 2) / (2.0 * sigma * sigma))
            if np.allclose(w.sum(), 0.0):
                w = np.ones_like(w)
            # choose minimal top-k by tau_mode mass retention
            w2 = w**2
            order = np.argsort(-w2)
            total = float(w2.sum())
            acc = 0.0
            topk: List[int] = []
            for k in order:
                topk.append(k)
                acc += float(w2[k])
                if acc >= tau_mode * total:
                    break
            anchor_local = int(order[0])
            anchor = int(idxs[anchor_local])
            chosen_locals = list(sorted(topk))
            chosen = [int(idxs[t]) for t in chosen_locals]
            coeffs = {}
            scale = max(1e-12, float(np.max(w) ** 2))
            for j in chosen:
                if j == anchor:
                    continue
                c = float(w[j - sl.start] * w[anchor_local]) / scale
                coeffs[j] = c
            modes.append({"bin_slice": sl, "anchor": anchor, "chosen": chosen, "coeffs": coeffs})
        return modes

    def _build_su2_flags(self, edges: List[Tuple[int, int]]) -> List[bool]:
        if not self.enforce_su2_selective:
            return [False for _ in edges]
        thr = max(self.deltaE_abs, self.rho_threshold * 4.0)
        flags: List[bool] = []
        for (i, j) in edges:
            sens = abs(self.W[i, j])
            flags.append(bool(sens >= thr))
        return flags

    def _compute_section_sizes_per_layer(self) -> List[Tuple[str, int]]:
        # Each scaffold/FSN round has two parameters: even/odd matching
        sizes: List[Tuple[str, int]] = []
        sizes.append(("XY1", 2 * self.r_xy1))
        # IV boundary mixing
        occ = min(self.n_alpha, self.n_spatial)
        sizes.append(("IV", 1 if (occ > 0 and occ < self.n_spatial) else 0))
        # DAH (intra-orbital ZZ): two params (occ vs virt)
        sizes.append(("DAH", 2 if self.n_spatial > 0 else 0))
        # DIAG: three global Z-phase knobs
        sizes.append(("DIAG", 3))
        # Exchange FSN (SU2-selective): two params per round
        sizes.append(("EX", 2 * self.r_ex))
        # Pair-hopping FSN: two params per round
        sizes.append(("PAIR", 2 * self.r_pair))
        # AGP per bin: one per bin
        sizes.append(("AGP", len(self.agp_modes)))
        # Bridge across bin boundaries: one shared param if >1 bin
        sizes.append(("BRIDGE", 1 if len(self.bins_slices) > 1 else 0))
        # Boosters: two knobs (occ vs virt)
        sizes.append(("BOOST", 2 if self.n_spatial > 0 else 0))
        # Post scaffold
        sizes.append(("XY2", 2 * self.r_xy2))
        return sizes

    # --------------- primitives ---------------
    @staticmethod
    def _xy_pair(theta, q1: int, q2: int) -> None:
        qml.IsingXX(phi=theta, wires=[q1, q2])
        qml.IsingYY(phi=theta, wires=[q1, q2])

    @staticmethod
    def _su2_pair(theta, q1: int, q2: int, full_su2: bool) -> None:
        qml.IsingXX(phi=theta, wires=[q1, q2])
        qml.IsingYY(phi=theta, wires=[q1, q2])
        if full_su2:
            qml.IsingZZ(phi=theta, wires=[q1, q2])

    def _exchange_pair(self, theta, i: int, j: int, su2: bool) -> None:
        qa, qb = 2 * i, 2 * j
        qap, qbp = 2 * i + 1, 2 * j + 1
        self._su2_pair(theta=theta, q1=qa, q2=qb, full_su2=su2)
        self._su2_pair(theta=theta, q1=qap, q2=qbp, full_su2=su2)

    def _pair_hop(self, theta, i: int, j: int) -> None:
        qa, qb = 2 * i, 2 * j
        qap, qbp = 2 * i + 1, 2 * j + 1
        self._xy_pair(theta=theta, q1=qa, q2=qb)
        self._xy_pair(theta=theta, q1=qap, q2=qbp)

    def _prepare_hf(self) -> None:
        # Fill alpha (even wires) then beta (odd) according to electron counts
        for p in range(min(self.n_alpha, self.n_spatial)):
            qml.PauliX(wires=2 * p)
        for p in range(min(self.n_beta, self.n_spatial)):
            qml.PauliX(wires=2 * p + 1)

    # --------------- circuit ---------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Reference state
        self._prepare_hf()

        m = self.n_spatial
        if m <= 0:
            return
        occ = min(self.n_alpha, m)

        # Precompute even/odd matchings for NN chain
        even_pairs = [(i, i + 1) for i in range(0, m - 1, 2)]
        odd_pairs = [(i, i + 1) for i in range(1, m - 1, 2)]
        nn_flag_map = {edge: self.su2_nn_flags[k] for k, edge in enumerate(self.nn_edges)}

        idx = 0
        for _ in range(self.layers):
            # XY scaffold #1 (r_xy1 rounds; even/odd params per round)
            for _r in range(self.r_xy1):
                th_even = params[idx]
                th_odd = params[idx + 1]
                for (i, j) in even_pairs:
                    self._xy_pair(theta=th_even, q1=2 * i, q2=2 * j)
                    self._xy_pair(theta=th_even, q1=2 * i + 1, q2=2 * j + 1)
                for (i, j) in odd_pairs:
                    self._xy_pair(theta=th_odd, q1=2 * i, q2=2 * j)
                    self._xy_pair(theta=th_odd, q1=2 * i + 1, q2=2 * j + 1)
                idx += 2

            # IV boundary XY (mix frontier between occupied and virtual)
            has_iv = 1 if (occ > 0 and occ < m) else 0
            if has_iv:
                th = params[idx]
                i, j = occ - 1, occ
                self._xy_pair(theta=th, q1=2 * i, q2=2 * j)
                self._xy_pair(theta=th, q1=2 * i + 1, q2=2 * j + 1)
            idx += has_iv

            # DAH (intra-orbital ZZ): two knobs (occ vs virt)
            if m > 0:
                th_occ = params[idx]
                th_vir = params[idx + 1]
                for p in range(occ):
                    qml.IsingZZ(phi=th_occ, wires=[2 * p, 2 * p + 1])
                for p in range(occ, m):
                    qml.IsingZZ(phi=th_vir, wires=[2 * p, 2 * p + 1])
            idx += (2 if m > 0 else 0)

            # DIAG: three global Z-phase knobs (alpha, beta, shared)
            th_a = params[idx]
            th_b = params[idx + 1]
            th_g = params[idx + 2]
            for p in range(m):
                qml.RZ(phi=th_a + th_g, wires=2 * p)
                qml.RZ(phi=th_b + th_g, wires=2 * p + 1)
            idx += 3

            # Exchange FSN (SU2 selective) r_ex rounds, even/odd per round
            for _r in range(self.r_ex):
                th_even = params[idx]
                th_odd = params[idx + 1]
                for (i, j) in even_pairs:
                    su2 = nn_flag_map.get((i, j), False)
                    self._exchange_pair(theta=th_even, i=i, j=j, su2=su2)
                for (i, j) in odd_pairs:
                    su2 = nn_flag_map.get((i, j), False)
                    self._exchange_pair(theta=th_odd, i=i, j=j, su2=su2)
                idx += 2

            # Pair-hopping FSN r_pair rounds, even/odd per round (XY-only)
            for _r in range(self.r_pair):
                th_even = params[idx]
                th_odd = params[idx + 1]
                for (i, j) in even_pairs:
                    self._pair_hop(theta=th_even, i=i, j=j)
                for (i, j) in odd_pairs:
                    self._pair_hop(theta=th_odd, i=i, j=j)
                idx += 2

            # AGP per-bin star synthesis from anchor with fixed coefficients
            for b, mode in enumerate(self.agp_modes):
                th = params[idx + b]
                anchor = mode["anchor"]
                for j, c in mode["coeffs"].items():
                    self._pair_hop(theta=th * c, i=anchor, j=j)
            idx += len(self.agp_modes)

            # Bridges across bin boundaries (shared parameter)
            if len(self.bins_slices) > 1:
                th = params[idx]
                for b in range(len(self.bins_slices) - 1):
                    left = self.bins_slices[b].stop - 1
                    right = self.bins_slices[b + 1].start
                    self._xy_pair(theta=th, q1=2 * left, q2=2 * right)
                    self._xy_pair(theta=th, q1=2 * left + 1, q2=2 * right + 1)
                idx += 1

            # Boosters: local RY on alpha and -RY on beta (occ vs virt)
            if m > 0:
                th_bo_occ = params[idx]
                th_bo_vir = params[idx + 1]
                for p in range(occ):
                    qml.RY(phi=th_bo_occ, wires=2 * p)
                    qml.RY(phi=-th_bo_occ, wires=2 * p + 1)
                for p in range(occ, m):
                    qml.RY(phi=th_bo_vir, wires=2 * p)
                    qml.RY(phi=-th_bo_vir, wires=2 * p + 1)
            idx += (2 if m > 0 else 0)

            # XY scaffold #2 (post)
            for _r in range(self.r_xy2):
                th_even = params[idx]
                th_odd = params[idx + 1]
                for (i, j) in even_pairs:
                    self._xy_pair(theta=th_even, q1=2 * i, q2=2 * j)
                    self._xy_pair(theta=th_even, q1=2 * i + 1, q2=2 * j + 1)
                for (i, j) in odd_pairs:
                    self._xy_pair(theta=th_odd, q1=2 * i, q2=2 * j)
                    self._xy_pair(theta=th_odd, q1=2 * i + 1, q2=2 * j + 1)
                idx += 2

        # end circuit
