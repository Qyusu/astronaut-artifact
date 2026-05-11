from typing import List, Optional, Tuple, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ONBSU2AGPmodeBridgesBoosters(BaseVQEAnsatz):
    """ONB-SU2-AGPmode-Bridges-Boosters (resource-safe, SU(2)-selective).

    A modular, graph-structured SU(2)-aware ansatz independent of the number of qubits.

    The structure per layer follows the provided idea:
        U = U_OO/VV U_XY_scaf#1 U_IV_XY U_DAH U_diag U_ex U_pairEdges
            U_AGPmode U_bridges U_boost U_XY#2

    Defaults are chosen to be accurate yet resource-safe.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        avg_deg_target: int = 10,
        eps_H: float = 5e-4,
        bins: int = 4,
        tau_mode: float = 0.99,
        enforce_su2_selective: bool = True,
        rho_threshold: float = 5e-5,
        deltaE_abs: float = 5e-4,
        ancilla_budget: int = 0,
        weight_matrix: Optional[np.ndarray] = None,
        seed: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin = self.hamiltonian.get_spin_orbitals()
        if n_spin is None or n_spin == 0:
            n_spin = self.n_qubits
        self.n_spin = int(n_spin)

        # Align with device wires: cap to available wires and keep even pairing
        dev_wires = self._infer_device_wires()
        self._device_wires = dev_wires
        if len(dev_wires) > 0:
            self.n_spin = min(self.n_spin, len(dev_wires))
        self.n_spatial = max(1, self.n_spin // 2)
        # Use only the first 2*m device wires (pairwise alpha/beta ordering)
        self.spin_wires = list(dev_wires[: 2 * self.n_spatial])

        # Reference electron numbers (closed-shell default if possible)
        electrons = self.hamiltonian.get_electrons()
        if electrons is None:
            electrons = min(self.n_spin, 2 * (self.n_spatial // 2))
        electrons = int(electrons)
        self.n_alpha = electrons // 2 + (electrons % 2)
        self.n_beta = electrons // 2

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.avg_deg_target = max(1, int(avg_deg_target))
        self.eps_H = float(eps_H)
        self.bins = max(1, int(min(bins, self.n_spatial)))
        self.tau_mode = float(tau_mode)
        self.enforce_su2_selective = bool(enforce_su2_selective)
        self.rho_threshold = float(rho_threshold)
        self.deltaE_abs = float(deltaE_abs)
        self.ancilla_budget = max(0, int(ancilla_budget))
        self.rng = np.random.default_rng(seed)

        # Deterministic synthetic weights if not provided (decaying with distance)
        if weight_matrix is None:
            W = np.zeros((self.n_spatial, self.n_spatial), dtype=float)
            for i in range(self.n_spatial):
                for j in range(self.n_spatial):
                    if i != j:
                        W[i, j] = 1.0 / (1.0 + abs(i - j))
        else:
            W = np.array(weight_matrix, dtype=float)
            if W.shape != (self.n_spatial, self.n_spatial):
                # Resize conservatively if provided shape is inconsistent
                W = np.zeros((self.n_spatial, self.n_spatial), dtype=float)
                for i in range(self.n_spatial):
                    for j in range(self.n_spatial):
                        if i != j:
                            W[i, j] = 1.0 / (1.0 + abs(i - j))
        # Symmetrize and zero diagonal
        W = 0.5 * (W + W.T)
        np.fill_diagonal(W, 0.0)
        self.W = W

        # Edge selection via per-node top-K with deterministic adaptive restoration
        self.edges, self.su2_flags, self.C_eff = self._build_edge_set_with_restoration()

        # Bin partitioning (contiguous partitions)
        self.bins_slices = self._build_bins(self.n_spatial, self.bins)

        # Precompute AGP mode weights per bin (peaked around bin center)
        self.agp_modes = self._prepare_agp_modes(self.bins_slices, self.tau_mode)

        # Parameter accounting per layer
        self._sec_sizes = self._compute_section_sizes_per_layer()
        self._params_per_layer = sum(size for _, size in self._sec_sizes)
        self.n_params = self.layers * self._params_per_layer

    # ---------- Helpers: device wires ----------
    def _infer_device_wires(self) -> List[object]:
        # Try common locations for the underlying PennyLane device wires
        # Fallback to a simple range if unavailable
        candidates: List[object] = []
        # Direct attribute (PennyLane devices)
        if hasattr(self.device, "wires"):
            try:
                candidates = list(getattr(self.device, "wires"))  # type: ignore[arg-type]
            except Exception:
                candidates = []
        # Wrapped device
        if not candidates and hasattr(self.device, "device") and hasattr(self.device.device, "wires"):
            try:
                candidates = list(self.device.device.wires)  # type: ignore[attr-defined]
            except Exception:
                candidates = []
        if not candidates:
            # Last resort: assume 0..n_qubits-1
            candidates = list(range(int(self.n_qubits)))
        return candidates

    # ---------- Helpers: structure and schedules ----------
    def _build_bins(self, m: int, num_bins: int) -> List[slice]:
        sizes = [m // num_bins + (1 if k < (m % num_bins) else 0) for k in range(num_bins)]
        bins_slices: List[slice] = []
        s = 0
        for sz in sizes:
            bins_slices.append(slice(s, s + sz))
            s += sz
        return [sl for sl in bins_slices if (sl.stop - sl.start) > 0]

    def _topk_per_node_edges(self, K_node: int) -> List[Tuple[int, int]]:
        m = self.n_spatial
        W = self.W
        keep = set()
        for i in range(m):
            js = [j for j in range(m) if j != i]
            js.sort(key=lambda j: W[i, j], reverse=True)
            for j in js[: min(K_node, len(js))]:
                i0, j0 = (i, j) if i < j else (j, i)
                keep.add((i0, j0))
        return sorted(keep)

    def _edge_restoration(self, keep: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        m = self.n_spatial
        W = self.W
        keep_set = set(keep)
        all_edges = [(i, j) for i in range(m) for j in range(i + 1, m)]
        omit = [e for e in all_edges if e not in keep_set]
        def frob(edges: List[Tuple[int, int]]) -> float:
            return float(np.sqrt(sum(W[i, j] ** 2 for (i, j) in edges)))
        err = frob(omit)
        if err <= self.eps_H:
            return sorted(keep_set)
        # omitted mass per node
        mass = np.zeros(m)
        for (i, j) in omit:
            mass[i] += W[i, j] ** 2
            mass[j] += W[i, j] ** 2
        # deterministic order: nodes by mass desc, edges by weight desc
        node_order = list(range(m))
        node_order.sort(key=lambda p: mass[p], reverse=True)
        omit_sorted = sorted(omit, key=lambda e: W[e[0], e[1]] ** 2, reverse=True)
        # Greedy restore by node priority then by edge weight
        for p in node_order:
            for (i, j) in omit_sorted:
                if (i, j) in keep_set:
                    continue
                if i != p and j != p:
                    continue
                keep_set.add((i, j))
                err = frob([e for e in all_edges if e not in keep_set])
                if err <= self.eps_H:
                    return sorted(keep_set)
        return sorted(keep_set)

    def _build_edge_set_with_restoration(self) -> Tuple[List[Tuple[int, int]], List[bool], int]:
        m = self.n_spatial
        K_node = int(np.ceil(self.avg_deg_target / 2))
        keep = self._topk_per_node_edges(K_node)
        edges = self._edge_restoration(keep)
        # Degree and chromatic bound
        deg = np.zeros(m, dtype=int)
        for (i, j) in edges:
            deg[i] += 1
            deg[j] += 1
        delta_cap = int(deg.max()) if len(deg) > 0 else 0
        C_eff = delta_cap + 1
        # SU(2) selective enforcement flags per edge
        su2_flags: List[bool] = []
        if self.enforce_su2_selective and len(edges) > 0:
            C_enforce_per_pair = 4.0  # conservative extra CNOTs
            thr = max(self.deltaE_abs, self.rho_threshold * C_enforce_per_pair)
            for (i, j) in edges:
                sens = abs(self.W[i, j])
                su2_flags.append(sens >= thr)
        else:
            su2_flags = [False for _ in edges]
        return edges, su2_flags, C_eff

    def _prepare_agp_modes(
        self, bins_slices: List[slice], tau_mode: float
    ) -> List[dict]:
        modes = []
        for sl in bins_slices:
            idxs = np.arange(sl.start, sl.stop)
            s = len(idxs)
            if s == 0:
                continue
            center = (sl.start + sl.stop - 1) / 2.0
            sigma = max(1.0, 0.5 * s)
            w = np.exp(-((idxs - center) ** 2) / (2 * sigma * sigma))
            if np.allclose(w.sum(), 0.0):
                w = np.ones_like(w)
            # Normalize for selection
            w2 = w**2
            order = np.argsort(-w2)
            total = float(w2.sum())
            acc = 0.0
            topk = []
            for k in order:
                topk.append(k)
                acc += float(w2[k])
                if acc >= tau_mode * total:
                    break
            # Anchor is the highest-weight index in this bin
            anchor_local = int(order[0])
            anchor = int(idxs[anchor_local])
            chosen_locals = list(sorted(topk))
            chosen = [int(idxs[t]) for t in chosen_locals]
            # Fixed edge weights relative to anchor (star synthesis)
            coeffs = {}
            for j in chosen:
                if j == anchor:
                    continue
                # scaled coefficient (normalized to max 1)
                c = float(w[j - sl.start] * w[anchor_local])
                coeffs[j] = c / (max(1e-12, float(np.max(w) ** 2)))
            modes.append({"bin_slice": sl, "anchor": anchor, "chosen": chosen, "coeffs": coeffs})
        return modes

    def _compute_section_sizes_per_layer(self) -> List[Tuple[str, int]]:
        m = self.n_spatial
        sizes: List[Tuple[str, int]] = []
        # U_OO/VV: one parameter per spatial orbital
        sizes.append(("OO_VV", m))
        # U_XY_scaf#1: nearest-neighbour per spatial edge
        sizes.append(("XY1", max(0, m - 1)))
        # U_IV_XY: one parameter if both occ and virt exist
        occ = min(self.n_alpha, m)
        virt = m - occ
        sizes.append(("IV_XY", 1 if (occ > 0 and virt > 0) else 0))
        # U_DAH: intra-orbital ZZ per spatial orbital
        sizes.append(("DAH", m))
        # U_diag: single-qubit RZ on all spin orbitals
        sizes.append(("DIAG", 2 * m))
        # U_ex: exchange pairs on selected edges
        sizes.append(("EX", len(self.edges)))
        # U_pairEdges: XY on same edges
        sizes.append(("PAIR", len(self.edges)))
        # U_AGPmode: one parameter per bin/mode
        sizes.append(("AGP", len(self.agp_modes)))
        # U_bridges: one parameter per inter-bin boundary
        sizes.append(("BRIDGE", max(0, len(self.bins_slices) - 1)))
        # U_boost: one parameter per spatial orbital
        sizes.append(("BOOST", m))
        # U_XY#2: nearest-neighbour again
        sizes.append(("XY2", max(0, m - 1)))
        return sizes

    # ---------- Gate primitives ----------
    @staticmethod
    def _xy_couple(theta, q1: int, q2: int) -> None:
        qml.IsingXX(theta, wires=[q1, q2])
        qml.IsingYY(theta, wires=[q1, q2])

    @staticmethod
    def _su2_pair(theta, q1: int, q2: int, full_su2: bool) -> None:
        # XX + YY (+ ZZ if SU(2) enforced)
        qml.IsingXX(theta, wires=[q1, q2])
        qml.IsingYY(theta, wires=[q1, q2])
        if full_su2:
            qml.IsingZZ(theta, wires=[q1, q2])

    def _exchange_pair(self, theta, i: int, j: int, su2: bool) -> None:
        # Act on aligned spin channels of spatial orbitals i and j
        qa, qb = self.spin_wires[2 * i], self.spin_wires[2 * j]
        qap, qbp = self.spin_wires[2 * i + 1], self.spin_wires[2 * j + 1]
        self._su2_pair(theta=theta, q1=qa, q2=qb, full_su2=su2)
        self._su2_pair(theta=theta, q1=qap, q2=qbp, full_su2=su2)

    def _pair_hop(self, theta, i: int, j: int) -> None:
        # XY-only pair hopping on aligned spins
        qa, qb = self.spin_wires[2 * i], self.spin_wires[2 * j]
        qap, qbp = self.spin_wires[2 * i + 1], self.spin_wires[2 * j + 1]
        self._xy_couple(theta=theta, q1=qa, q2=qb)
        self._xy_couple(theta=theta, q1=qap, q2=qbp)

    # ---------- Initialization ----------
    def _prepare_hf(self) -> None:
        # Prepare a closed/open-shell HF reference: fill lowest orbitals
        # alpha on even wires, beta on odd wires
        for p in range(min(self.n_alpha, self.n_spatial)):
            qml.PauliX(wires=self.spin_wires[2 * p])
        for p in range(min(self.n_beta, self.n_spatial)):
            qml.PauliX(wires=self.spin_wires[2 * p + 1])

    # ---------- Circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Reference state
        self._prepare_hf()

        m = self.n_spatial
        if m <= 0:
            return
        occ = min(self.n_alpha, m)

        # Parameter pointer
        idx = 0
        # Convenience maps for modules sizes
        sec_sizes = self._sec_sizes

        for _layer in range(self.layers):
            # U_OO/VV: one parameter per spatial orbital, apply RY to alpha and -RY to beta
            size = sec_sizes[0][1]
            for i in range(size):
                th = params[idx + i]
                qml.RY(th, wires=self.spin_wires[2 * i])
                qml.RY(-th, wires=self.spin_wires[2 * i + 1])
            idx += size

            # U_XY_scaf#1: nearest-neighbour XY along chain on both spins (shared param per edge)
            size = sec_sizes[1][1]
            for e in range(size):
                th = params[idx + e]
                self._xy_couple(theta=th, q1=self.spin_wires[2 * e], q2=self.spin_wires[2 * (e + 1)])
                self._xy_couple(theta=th, q1=self.spin_wires[2 * e + 1], q2=self.spin_wires[2 * (e + 1) + 1])
            idx += size

            # U_IV_XY: boundary between last occupied and first virtual
            size = sec_sizes[2][1]
            if size == 1 and occ > 0 and occ < m:
                th = params[idx]
                i, j = occ - 1, occ
                self._xy_couple(theta=th, q1=self.spin_wires[2 * i], q2=self.spin_wires[2 * j])
                self._xy_couple(theta=th, q1=self.spin_wires[2 * i + 1], q2=self.spin_wires[2 * j + 1])
            idx += size

            # U_DAH: intra-orbital ZZ (alpha-beta) per spatial orbital
            size = sec_sizes[3][1]
            for i in range(size):
                th = params[idx + i]
                qml.IsingZZ(th, wires=[self.spin_wires[2 * i], self.spin_wires[2 * i + 1]])
            idx += size

            # U_diag: local RZ on all spin orbitals
            size = sec_sizes[4][1]
            for q in range(size):
                th = params[idx + q]
                qml.RZ(th, wires=self.spin_wires[q])
            idx += size

            # U_ex: exchange over selected edges with selective SU(2)
            size = sec_sizes[5][1]
            for k in range(size):
                (i, j) = self.edges[k]
                su2 = self.su2_flags[k]
                th = params[idx + k]
                self._exchange_pair(theta=th, i=i, j=j, su2=su2)
            idx += size

            # U_pairEdges: XY-only on same edge set
            size = sec_sizes[6][1]
            for k in range(size):
                (i, j) = self.edges[k]
                th = params[idx + k]
                self._pair_hop(theta=th, i=i, j=j)
            idx += size

            # U_AGPmode: per bin star synthesis from anchor with fixed coefficients
            size = sec_sizes[7][1]
            for b in range(size):
                th = params[idx + b]
                mode = self.agp_modes[b]
                anchor = mode["anchor"]
                coeffs = mode["coeffs"]
                for j, c in coeffs.items():
                    # scale parameter by fixed coefficient (classical constant)
                    self._pair_hop(theta=th * c, i=anchor, j=j)
            idx += size

            # U_bridges: connect bin boundaries
            size = sec_sizes[8][1]
            for b in range(size):
                th = params[idx + b]
                left = self.bins_slices[b].stop - 1
                right = self.bins_slices[b + 1].start
                self._xy_couple(theta=th, q1=self.spin_wires[2 * left], q2=self.spin_wires[2 * right])
                self._xy_couple(theta=th, q1=self.spin_wires[2 * left + 1], q2=self.spin_wires[2 * right + 1])
            idx += size

            # U_boost: orbital-local RY boost (alpha and -alpha)
            size = sec_sizes[9][1]
            for i in range(size):
                th = params[idx + i]
                qml.RY(th, wires=self.spin_wires[2 * i])
                qml.RY(-th, wires=self.spin_wires[2 * i + 1])
            idx += size

            # U_XY#2: repeat nearest-neighbour XY scaffold
            size = sec_sizes[10][1]
            for e in range(size):
                th = params[idx + e]
                self._xy_couple(theta=th, q1=self.spin_wires[2 * e], q2=self.spin_wires[2 * (e + 1)])
                self._xy_couple(theta=th, q1=self.spin_wires[2 * e + 1], q2=self.spin_wires[2 * (e + 1) + 1])
            idx += size

    # ---------- End circuit ----------
