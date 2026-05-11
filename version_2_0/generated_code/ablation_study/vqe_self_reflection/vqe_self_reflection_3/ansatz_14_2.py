from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DEGEchoNN_AXYsplit_RefinedAnsatz(BaseVQEAnsatz):
    """DEG‑EchoNN AXY‑split + Untied NN PairRing + d=2 PairRing (distance‑tied);
    then U_on, Sparse Jastrow, DAP(d=1), Anisotropic OV‑Dyad, optional PairTree(2) post‑OV,
    Butterfly, Screened Tail — Refined.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        enable_pairtree: bool = True,
        enable_butterfly: bool = False,
        enable_tail: bool = True,
        tail_max_distance: int = 3,
        jastrow_layers: int = 1,
        ov_bins: int = 2,
        butterfly_pairs: int = 4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)
        self.n_electrons_total: int = self.hamiltonian.get_electrons()
        self.n_occ_spatial: int = min(self.n_spatial_orbitals, self.n_electrons_total // 2)

        # Hyperparameters
        self.enable_pairtree: bool = bool(enable_pairtree)
        self.enable_butterfly: bool = bool(enable_butterfly)
        self.enable_tail: bool = bool(enable_tail)
        self.tail_max_distance: int = max(0, int(tail_max_distance))
        self.jastrow_layers: int = max(0, int(jastrow_layers))
        self.ov_bins: int = max(0, int(ov_bins))
        self.butterfly_pairs: int = max(0, int(butterfly_pairs))

        # Topology
        self._build_topology()

        # Parameter count
        self.n_params: int = self._count_params()

    # ---- helpers ----
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _pair_wires(self, i: int, j: int) -> List[int]:
        return [self._alpha(i), self._beta(i), self._alpha(j), self._beta(j)]

    def _build_topology(self) -> None:
        nS = self.n_spatial_orbitals
        occ = self.n_occ_spatial

        # Degenerate mixer pairs near HOMO/LUMO
        self.deg_pairs_spatial: List[Tuple[int, int]] = []
        if nS >= 2:
            homo = max(0, min(nS - 1, occ - 1))
            lumo = min(nS - 1, max(occ, 0))
            if homo - 1 >= 0:
                self.deg_pairs_spatial.append((homo - 1, homo))
            if lumo + 1 < nS:
                self.deg_pairs_spatial.append((lumo, lumo + 1))
            if homo != lumo:
                self.deg_pairs_spatial.append((homo, lumo))

        # NN edges and d=2 edges on spatial chain
        self.nn_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(max(0, nS - 1))]
        self.d2_edges: List[Tuple[int, int]] = [(i, i + 2) for i in range(max(0, nS - 2))]

        # Sparse Jastrow distances: 1 and powers of two
        dists: List[int] = []
        if nS >= 2:
            dists.append(1)
            p = 2
            while p < nS:
                dists.append(p)
                p *= 2
        self.jastrow_dists: List[int] = dists

        # OV dyad bins: pair occupied i with virtual occ+i+b
        self.ov_pairs_bins: List[List[Tuple[int, int]]] = []
        nvirt = max(0, nS - occ)
        for b in range(self.ov_bins):
            pairs_b: List[Tuple[int, int]] = []
            count = min(occ, max(0, nvirt - b))
            for i in range(count):
                j = occ + i + b
                if 0 <= i < occ and 0 <= j < nS:
                    pairs_b.append((i, j))
            self.ov_pairs_bins.append(pairs_b)

        # Optional pair-tree (2 levels), used post-OV
        self.tree_lvl1_edges: List[Tuple[int, int]] = [(2 * k, 2 * k + 1) for k in range(nS // 2)]
        self.tree_lvl2_edges: List[Tuple[int, int]] = []
        for b in range(0, nS - 2, 4):
            if b + 2 < nS:
                self.tree_lvl2_edges.append((b, b + 2))
            if b + 3 < nS:
                self.tree_lvl2_edges.append((b + 1, b + 3))

        # Butterfly long-range symmetric pairs
        self.butterfly_edges: List[Tuple[int, int]] = []
        max_pairs = min(self.butterfly_pairs, nS // 2)
        for i in range(max_pairs):
            j = nS - 1 - i
            if i < j:
                self.butterfly_edges.append((i, j))

        # Screened tail edges: distances >=3 up to tail_max_distance (sparse)
        self.tail_edges: List[Tuple[int, int]] = []
        if self.enable_tail and nS >= 4:
            max_d = min(self.tail_max_distance, nS - 1)
            for d in range(3, max_d + 1):
                for i in range(0, nS - d):
                    if i % d == 0:
                        self.tail_edges.append((i, i + d))

    def _count_params(self) -> int:
        n_params = 0
        # U_deg: one per degenerate spatial pair
        n_params += len(self.deg_pairs_spatial)
        # U_XY echo (Layer-1): 1 shared echo + 2 per NN edge
        n_params += 1 + 2 * len(self.nn_edges)
        # NN pair-ring: 1 per NN edge
        n_params += len(self.nn_edges)
        # d=2 pair ring (distance-tied): 1 if any edges
        if len(self.d2_edges) > 0:
            n_params += 1
        # U_on: 2 (occupied, virtual)
        if self.n_spatial_orbitals > 0:
            n_params += 2
        # Jastrow layer 1
        if self.jastrow_layers >= 1:
            n_params += len(self.jastrow_dists)
        # DAP(d=1): 1
        if self.n_spatial_orbitals >= 2:
            n_params += 1
        # OV dyad bins: 2 per non-empty bin
        for pairs_b in self.ov_pairs_bins:
            if len(pairs_b) > 0:
                n_params += 2
        # PairTree(2) post-OV: shared per level if enabled and edges exist
        if self.enable_pairtree and len(self.tree_lvl1_edges) > 0:
            n_params += 1
        if self.enable_pairtree and len(self.tree_lvl2_edges) > 0:
            n_params += 1
        # Butterfly: 1 shared if enabled and edges exist
        if self.enable_butterfly and len(self.butterfly_edges) > 0:
            n_params += 1
        # Tail: 3 shared if enabled and edges exist (XX, YY, pair)
        if self.enable_tail and len(self.tail_edges) > 0:
            n_params += 3
        # Optional second Jastrow layer at the end
        if self.jastrow_layers >= 2:
            n_params += len(self.jastrow_dists)
        return n_params

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define your ansatz here.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        N = self.n_spin_orbitals
        nS = self.n_spatial_orbitals
        occ = self.n_occ_spatial

        # Prepare HF reference |HF> in computational basis
        Ne = min(self.n_electrons_total, N)
        hf = [1 if w < Ne else 0 for w in range(N)]
        qml.BasisState(state=hf, wires=range(N))

        p = 0

        # 1) Degenerate mixer (tiny Givens-like) on both spins
        for (i, j) in self.deg_pairs_spatial:
            theta = params[p]; p += 1
            qml.SingleExcitation(phi=theta, wires=[self._alpha(i), self._alpha(j)])
            qml.SingleExcitation(phi=theta, wires=[self._beta(i), self._beta(j)])

        # 2) Echoed AXY (Layer-1): shared ZZ echo and untied XX/YY per NN edge
        if len(self.nn_edges) > 0:
            alpha1 = params[p]; p += 1
            for (i, j) in self.nn_edges:
                qml.IsingZZ(phi=alpha1, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingZZ(phi=alpha1, wires=[self._beta(i), self._beta(j)])
                th_xx = params[p]; p += 1
                th_yy = params[p]; p += 1
                qml.IsingXX(phi=th_xx, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingXX(phi=th_xx, wires=[self._beta(i), self._beta(j)])
                qml.IsingYY(phi=th_yy, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingYY(phi=th_yy, wires=[self._beta(i), self._beta(j)])
                qml.IsingZZ(phi=-alpha1, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingZZ(phi=-alpha1, wires=[self._beta(i), self._beta(j)])

        # 3) Untied NN PairRing
        for (i, j) in self.nn_edges:
            phi = params[p]; p += 1
            qml.DoubleExcitation(phi=phi, wires=self._pair_wires(i, j))

        # 4) d=2 PairRing (distance-tied)
        if len(self.d2_edges) > 0:
            phi_d2 = params[p]; p += 1
            for (i, j) in self.d2_edges:
                qml.DoubleExcitation(phi=phi_d2, wires=self._pair_wires(i, j))

        # 5) U_on: on-site phases (occupied vs virtual tied)
        if nS > 0:
            eta_occ = params[p]; p += 1
            eta_virt = params[p]; p += 1
            for s in range(nS):
                eta = eta_occ if s < occ else eta_virt
                qml.RZ(phi=eta, wires=self._alpha(s))
                qml.RZ(phi=eta, wires=self._beta(s))

        # 6) Sparse Jastrow (layer 1)
        if self.jastrow_layers >= 1:
            for d in self.jastrow_dists:
                phi_j = params[p]; p += 1
                for i in range(0, nS - d):
                    j = i + d
                    qml.IsingZZ(phi=phi_j, wires=[self._alpha(i), self._alpha(j)])
                    qml.IsingZZ(phi=phi_j, wires=[self._beta(i), self._beta(j)])

        # 7) DAP(d=1): tied nearest-neighbor pair exchange
        if nS >= 2:
            mu1 = params[p]; p += 1
            for (i, j) in self.nn_edges:
                qml.DoubleExcitation(phi=mu1, wires=self._pair_wires(i, j))

        # 8) Anisotropic OV‑Dyad (AXY), 2 params per active bin
        for pairs_b in self.ov_pairs_bins:
            if len(pairs_b) == 0:
                continue
            thx = params[p]; p += 1
            thy = params[p]; p += 1
            for (i_occ, j_virt) in pairs_b:
                qml.IsingXX(phi=thx, wires=[self._alpha(i_occ), self._alpha(j_virt)])
                qml.IsingXX(phi=thx, wires=[self._beta(i_occ), self._beta(j_virt)])
                qml.IsingYY(phi=thy, wires=[self._alpha(i_occ), self._alpha(j_virt)])
                qml.IsingYY(phi=thy, wires=[self._beta(i_occ), self._beta(j_virt)])

        # 9) Optional PairTree(2) post‑OV (shared per level)
        if self.enable_pairtree and len(self.tree_lvl1_edges) > 0:
            z1 = params[p]; p += 1
            for (i, j) in self.tree_lvl1_edges:
                qml.DoubleExcitation(phi=z1, wires=self._pair_wires(i, j))
        if self.enable_pairtree and len(self.tree_lvl2_edges) > 0:
            z2 = params[p]; p += 1
            for (i, j) in self.tree_lvl2_edges:
                qml.DoubleExcitation(phi=z2, wires=self._pair_wires(i, j))

        # 10) Optional Butterfly (shared)
        if self.enable_butterfly and len(self.butterfly_edges) > 0:
            kappa = params[p]; p += 1
            for (i, j) in self.butterfly_edges:
                qml.SingleExcitation(phi=kappa, wires=[self._alpha(i), self._alpha(j)])
                qml.SingleExcitation(phi=kappa, wires=[self._beta(i), self._beta(j)])

        # 11) Screened Tail (AXY + pair, shared)
        if self.enable_tail and len(self.tail_edges) > 0:
            t_xx = params[p]; p += 1
            t_yy = params[p]; p += 1
            for (i, j) in self.tail_edges:
                qml.IsingXX(phi=t_xx, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingXX(phi=t_xx, wires=[self._beta(i), self._beta(j)])
                qml.IsingYY(phi=t_yy, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingYY(phi=t_yy, wires=[self._beta(i), self._beta(j)])
            t_pair = params[p]; p += 1
            for (i, j) in self.tail_edges:
                qml.DoubleExcitation(phi=t_pair, wires=self._pair_wires(i, j))

        # 12) Optional Jastrow layer 2 (final)
        if self.jastrow_layers >= 2:
            for d in self.jastrow_dists:
                phi_j2 = params[p]; p += 1
                for i in range(0, nS - d):
                    j = i + d
                    qml.IsingZZ(phi=phi_j2, wires=[self._alpha(i), self._alpha(j)])
                    qml.IsingZZ(phi=phi_j2, wires=[self._beta(i), self._beta(j)])

        # End of circuit (no measurements)