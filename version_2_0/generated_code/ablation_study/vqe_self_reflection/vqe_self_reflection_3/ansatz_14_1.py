from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DEGEchoNNAXY_RefinedAnsatz(BaseVQEAnsatz):
    """DEG‑EchoNN‑AXY + Untied NN PairRing + d=2 PairRing (color‑tied) + PairTree(2);
    then U_on, Sparse Jastrow, DAP(d=1–2), Anisotropic OV‑Dyad, optional Butterfly, Screened Tail — (refined)

    Automatic, molecule-size independent ansatz. Builds topology from Hamiltonian
    (spin-orbitals count and electron count) and ties parameters per design.

    Hyperparameters are set to robust defaults. The trainable parameters are provided
    via the 'params' input to circuit().
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        enable_butterfly: bool = False,
        butterfly_pairs: int = 4,
        jastrow_layers: int = 2,
        ov_bins: int = 2,
        dap_max_distance: int = 2,
        enable_tail: bool = True,
        tail_max_distance: int = 3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes inferred from Hamiltonian (strictly via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)
        self.n_electrons_total: int = self.hamiltonian.get_electrons()
        # assume closed-shell default when possible; handle odd/even safely
        self.n_electrons_alpha: int = (self.n_electrons_total + 1) // 2
        self.n_electrons_beta: int = self.n_electrons_total // 2
        self.n_occ_spatial: int = min(self.n_spatial_orbitals, self.n_electrons_total // 2)

        # Hyperparameters
        self.enable_butterfly: bool = bool(enable_butterfly)
        self.butterfly_pairs: int = max(0, int(butterfly_pairs))
        self.jastrow_layers: int = max(0, int(jastrow_layers))
        self.ov_bins: int = max(0, int(ov_bins))
        self.dap_max_distance: int = max(0, int(dap_max_distance))
        self.enable_tail: bool = bool(enable_tail)
        self.tail_max_distance: int = max(0, int(tail_max_distance))

        # Precompute topology/edge sets following the design
        self._build_topology()

        # Count total number of variational parameters
        self.n_params: int = self._count_params()

    # --------------------------- Topology helpers ---------------------------
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _pair_wires(self, i: int, j: int) -> List[int]:
        return [self._alpha(i), self._beta(i), self._alpha(j), self._beta(j)]

    def _build_topology(self) -> None:
        nS = self.n_spatial_orbitals
        occ = self.n_occ_spatial

        # Degenerate mixer: pairs near the frontier (HOMO/LUMO)
        self.deg_pairs_spatial: List[Tuple[int, int]] = []
        if nS >= 2:
            homo = max(0, min(nS - 1, occ - 1))
            lumo = min(nS - 1, max(occ, 0))
            # (HOMO-1, HOMO)
            if homo - 1 >= 0:
                self.deg_pairs_spatial.append((homo - 1, homo))
            # (LUMO, LUMO+1)
            if lumo + 1 < nS:
                self.deg_pairs_spatial.append((lumo, lumo + 1))
            # (HOMO, LUMO)
            if homo < nS and lumo < nS and homo != lumo:
                self.deg_pairs_spatial.append((homo, lumo))

        # NN edges on spatial chain
        self.nn_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(max(0, nS - 1))]

        # d=2 edges (color-tied)
        self.d2_edges: List[Tuple[int, int]] = [(i, i + 2) for i in range(max(0, nS - 2))]

        # Pair-tree (2 levels): disjoint nearest neighbors then distance-2 interleaved
        self.tree_lvl1_edges: List[Tuple[int, int]] = [(2 * k, 2 * k + 1) for k in range(nS // 2)]
        self.tree_lvl2_edges: List[Tuple[int, int]] = []
        for b in range(0, nS - 2, 4):
            if b + 2 < nS:
                self.tree_lvl2_edges.append((b, b + 2))
            if b + 3 < nS:
                self.tree_lvl2_edges.append((b + 1, b + 3))

        # Sparse Jastrow distances: 1 plus log-spaced chords (powers of two)
        dists: List[int] = []
        if nS >= 2:
            dists.append(1)
            p = 2
            while p < nS:
                dists.append(p)
                p *= 2
        self.jastrow_dists: List[int] = dists

        # DAP distances (1..dap_max_distance, clipped by size)
        self.dap_dists: List[int] = [d for d in range(1, min(self.dap_max_distance, max(0, nS - 1)) + 1)]

        # OV dyad: pair occupied index i with virtual index (occ + i + bin)
        self.ov_pairs_bins: List[List[Tuple[int, int]]]= []
        nvirt = max(0, nS - occ)
        for b in range(self.ov_bins):
            pairs_b: List[Tuple[int, int]] = []
            if occ > 0 and nvirt - b > 0:
                count = min(occ, nvirt - b)
                for i in range(count):
                    pairs_b.append((i, occ + i + b))
            self.ov_pairs_bins.append(pairs_b)

        # Butterfly pairs: symmetric long-range pairs
        self.butterfly_edges: List[Tuple[int, int]] = []
        max_pairs = min(self.butterfly_pairs, nS // 2)
        for i in range(max_pairs):
            j = nS - 1 - i
            if i < j:
                self.butterfly_edges.append((i, j))

        # Screened tail: edges for distances >=3 up to tail_max_distance (sparse selection)
        self.tail_edges: List[Tuple[int, int]] = []
        if self.enable_tail and nS >= 4:
            max_d = min(self.tail_max_distance, nS - 1)
            for d in range(3, max_d + 1):
                for i in range(0, nS - d):
                    # sparse selection: one edge per block of size d
                    if i % d == 0:
                        self.tail_edges.append((i, i + d))

    def _count_params(self) -> int:
        n_params = 0
        # U_deg: 1 param per near-degenerate spatial pair (shared across spins)
        n_params += len(self.deg_pairs_spatial)
        # U_XY-echo, AXY (Layer-1): 1 shared echo + 2 untied per NN edge (xx, yy)
        n_params += 1 + 2 * len(self.nn_edges)
        # NN pair-ring: 1 per NN edge
        n_params += len(self.nn_edges)
        # d=2 color-tied pair ring: 2 shared (A/B) if edges exist
        if len(self.d2_edges) > 0:
            n_params += 2
        # Pair-tree (2 levels): one shared per level if level present
        if len(self.tree_lvl1_edges) > 0:
            n_params += 1
        if len(self.tree_lvl2_edges) > 0:
            n_params += 1
        # U_on: 2 (occupied, virtual)
        if self.n_spatial_orbitals > 0:
            n_params += 2
        # Jastrow layer 1: one per distance
        n_params += len(self.jastrow_dists) if self.jastrow_layers >= 1 else 0
        # DAP: one per distance (1..dap_max_distance)
        n_params += len(self.dap_dists)
        # OV dyad: 2 per bin (xx, yy) if bin has pairs
        for pairs_b in self.ov_pairs_bins:
            if len(pairs_b) > 0:
                n_params += 2
        # Butterfly: 1 shared if enabled and edges exist
        if self.enable_butterfly and len(self.butterfly_edges) > 0:
            n_params += 1
        # Tail layer-2 AXY + pair: 3 shared if enabled and edges exist
        if self.enable_tail and len(self.tail_edges) > 0:
            n_params += 3
        # Jastrow layer 2 (final layer): one per distance if jastrow_layers >=2
        if self.jastrow_layers >= 2:
            n_params += len(self.jastrow_dists)
        return n_params

    # ------------------------------ Circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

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

        # Prepare HF reference |HF> with first N_e electrons occupied
        Ne = min(self.n_electrons_total, N)
        hf = [1 if w < Ne else 0 for w in range(N)]
        qml.BasisState(state=hf, wires=range(N))

        p = 0  # parameter index cursor

        # 1) U_deg: near-degenerate Givens-like mixers (shared per spatial pair, applied on both spins)
        for (i, j) in self.deg_pairs_spatial:
            theta = params[p]; p += 1
            if 2 * j + 1 < N:  # safety
                qml.SingleExcitation(phi=theta, wires=[self._alpha(i), self._alpha(j)])
                qml.SingleExcitation(phi=theta, wires=[self._beta(i), self._beta(j)])

        # 2) U_XY-echo, AXY (Layer-1): shared echo alpha1 and untied XX/YY per NN edge
        if len(self.nn_edges) > 0:
            alpha1 = params[p]; p += 1
            for (i, j) in self.nn_edges:
                # Pre-echo ZZ (both spins)
                qml.IsingZZ(phi=alpha1, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingZZ(phi=alpha1, wires=[self._beta(i), self._beta(j)])
                # Untied XX / YY per edge (shared across spins)
                th_xx = params[p]; p += 1
                th_yy = params[p]; p += 1
                qml.IsingXX(phi=th_xx, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingXX(phi=th_xx, wires=[self._beta(i), self._beta(j)])
                qml.IsingYY(phi=th_yy, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingYY(phi=th_yy, wires=[self._beta(i), self._beta(j)])
                # Post-echo ZZ (reverse sign)
                qml.IsingZZ(phi=-alpha1, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingZZ(phi=-alpha1, wires=[self._beta(i), self._beta(j)])

        # 3) U_pair_ring (NN, untied)
        for (i, j) in self.nn_edges:
            phi = params[p]; p += 1
            qml.DoubleExcitation(phi=phi, wires=self._pair_wires(i, j))

        # 4) U_pair^{d=2} (color-tied A/B)
        if len(self.d2_edges) > 0:
            phi_A = params[p]; p += 1
            phi_B = params[p]; p += 1
            for (i, j) in self.d2_edges:
                ang = phi_A if (i % 2 == 0) else phi_B
                qml.DoubleExcitation(phi=ang, wires=self._pair_wires(i, j))

        # 5) U_pair_tree (2 levels, shared per level)
        if len(self.tree_lvl1_edges) > 0:
            z1 = params[p]; p += 1
            for (i, j) in self.tree_lvl1_edges:
                qml.DoubleExcitation(phi=z1, wires=self._pair_wires(i, j))
        if len(self.tree_lvl2_edges) > 0:
            z2 = params[p]; p += 1
            for (i, j) in self.tree_lvl2_edges:
                qml.DoubleExcitation(phi=z2, wires=self._pair_wires(i, j))

        # 6) U_on: on-site singlet phases (occupied vs virtual tied)
        if nS > 0:
            eta_occ = params[p]; p += 1
            eta_virt = params[p]; p += 1
            for s in range(nS):
                eta = eta_occ if s < occ else eta_virt
                qml.RZ(phi=eta, wires=self._alpha(s))
                qml.RZ(phi=eta, wires=self._beta(s))

        # 7) U_JLap^(1): sparse Jastrow, commuting ZZ per distance
        if self.jastrow_layers >= 1:
            for d in self.jastrow_dists:
                phi = params[p]; p += 1
                for i in range(0, nS - d):
                    j = i + d
                    qml.IsingZZ(phi=phi, wires=[self._alpha(i), self._alpha(j)])
                    qml.IsingZZ(phi=phi, wires=[self._beta(i), self._beta(j)])

        # 8) U_DAP(d=1..2) approximated as tied pair exchanges per distance
        for d in self.dap_dists:
            mu = params[p]; p += 1
            for i in range(0, nS - d):
                qml.DoubleExcitation(phi=mu, wires=self._pair_wires(i, i + d))

        # 9) U_OV,dyad^AXY: anisotropic occupied->virtual dyadic mixer (bins)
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

        # 10) U_bf optional: single butterfly stage (shared angle)
        if self.enable_butterfly and len(self.butterfly_edges) > 0:
            kappa = params[p]; p += 1
            for (i, j) in self.butterfly_edges:
                qml.SingleExcitation(phi=kappa, wires=[self._alpha(i), self._alpha(j)])
                qml.SingleExcitation(phi=kappa, wires=[self._beta(i), self._beta(j)])

        # 11) Optional Layer-2 screened tail: anisotropic XY and pair (shared, sparse)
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

        # 12) U_JLap^(2): final sparse Jastrow layer
        if self.jastrow_layers >= 2:
            for d in self.jastrow_dists:
                phi2 = params[p]; p += 1
                for i in range(0, nS - d):
                    j = i + d
                    qml.IsingZZ(phi=phi2, wires=[self._alpha(i), self._alpha(j)])
                    qml.IsingZZ(phi=phi2, wires=[self._beta(i), self._beta(j)])

        # End of ansatz. No measurements here.