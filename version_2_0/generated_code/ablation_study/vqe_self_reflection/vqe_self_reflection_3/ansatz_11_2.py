from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
import numpy as np
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFStrictEchoNNUntiedPairRingLateOVDyadPairTreeBoosterRefinedV2(BaseVQEAnsatz):
    """HF-Strict EchoNN + Untied PairRing; Late OV-Dyad + Pair-Tree Booster (Post-Diagonals) — refined v2

    Circuit (applied in this order):
      - HF preparation (Slater in computational basis)
      - Optional tiny PreRX on all qubits (disabled by default)
      - Layer-1: echoed NN spin-adapted XY (OrbitalRotation) with untied angles per NN edge
      - Layer-1: untied NN pair-ring via DoubleExcitation per NN edge
      - Diagonals: on-site U_on (block-tied) and sparse Jastrow U_JLap^(1) (block-aware bins)
      - OV-dyad: spin-adapted OrbitalRotation with ≤2 tied bins
      - Pair-tree booster: L_tree levels of block-tied DoubleExcitations across tree pairs
      - Optional Layer-2 tail: screened extra XY edges, extra pair-ring edges, Jastrow^(2)

    Notes:
      - No measurements are performed here.
      - Parameter vector layout is fixed and computed from the Hamiltonian size and hyperparameters.
      - All operations use explicit argument names for compatibility.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian

        mapping (str, optional): logical mapping hint ('parity' default; informational only)
        L (Optional[int], optional): number of layers (1 or 2). If None, chosen automatically (default depends on size)
        tau (float, optional): screening threshold for selecting Layer-2 candidates (default 0.8)
        w_cut (float, optional): OV-dyad strong-bin cumulative weight threshold (default 0.7)
        n_max_block (int, optional): max block size for automatic partition (default 6)
        D_max (Optional[int], optional): max number of inter-block chord bins; default min(3, ceil(log2 N_spatial))
        m_min (int, optional): minimum bin population to keep a Jastrow bin (default 3)
        alpha1 (float, optional): echo ZZ sandwich phase in Layer-1 XY (default 0.15)
        pre_rx_enable (bool, optional): enable optional PreRX layer (default False)
        pre_rx_tied (bool, optional): if True, one shared PreRX parameter for all qubits, else per-qubit (default True)
        pre_rx_scale (float, optional): small scale for PreRX initialization guidance (not used to set params) (default 0.004)
        delta_xy_cap (Optional[int], optional): per-node degree cap for extra XY edges in Layer-2 (default None -> auto)
        delta_pair_cap (Optional[int], optional): per-node degree cap for extra pair-ring edges in Layer-2 (default None -> auto)
        L_tree (Optional[int], optional): pair-tree depth levels (default None -> 1)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "parity",
        L: Optional[int] = None,
        tau: float = 0.8,
        w_cut: float = 0.7,
        n_max_block: int = 6,
        D_max: Optional[int] = None,
        m_min: int = 3,
        alpha1: float = 0.15,
        pre_rx_enable: bool = False,
        pre_rx_tied: bool = True,
        pre_rx_scale: float = 0.004,
        delta_xy_cap: Optional[int] = None,
        delta_pair_cap: Optional[int] = None,
        L_tree: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Active spin orbitals / spatial orbitals
        spin_act = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(spin_act, int) or spin_act <= 0:
            spin_act = self.hamiltonian.get_spin_orbitals()
            if not isinstance(spin_act, int) or spin_act <= 0:
                spin_act = self.n_qubits
        spin_act = min(spin_act, self.n_qubits)
        self.n_spatial: int = max(1, spin_act // 2)

        nelec = self.hamiltonian.get_active_electrons()
        if not isinstance(nelec, int) or nelec <= 0:
            nelec = self.hamiltonian.get_electrons()
            if not isinstance(nelec, int) or nelec <= 0:
                nelec = min(self.n_qubits, 2 * (self.n_spatial // 2))
        self.n_elec: int = max(0, min(nelec, self.n_qubits))

        # Hyperparameters
        self.mapping: str = mapping
        self.tau: float = float(tau)
        self.w_cut: float = float(w_cut)
        self.n_max_block: int = int(n_max_block) if n_max_block > 0 else 6
        self.alpha1: float = float(alpha1)
        self.pre_rx_enable: bool = bool(pre_rx_enable)
        self.pre_rx_tied: bool = bool(pre_rx_tied)
        self.pre_rx_scale: float = float(pre_rx_scale)
        # Auto caps if None
        if delta_xy_cap is None:
            cap = int(max(1, round(2 * np.log2(max(2, self.n_spatial)) / 3)))
            self.delta_xy_cap: int = min(3, cap)
        else:
            self.delta_xy_cap = int(delta_xy_cap)
        if delta_pair_cap is None:
            self.delta_pair_cap: int = 2
        else:
            self.delta_pair_cap = int(delta_pair_cap)
        # L (1 or 2)
        if L is None:
            self.L: int = 2 if self.n_spatial >= 4 else 1
        else:
            self.L = 2 if int(L) >= 2 else 1
        # L_tree
        self.L_tree: int = 1 if (L_tree is None or int(L_tree) <= 0) else int(L_tree)
        # D_max for Jastrow
        if D_max is None:
            D_default = int(np.ceil(np.log2(max(2, self.n_spatial))))
            self.D_max: int = max(1, min(3, D_default))
        else:
            self.D_max = int(D_max)
        self.m_min: int = int(m_min)

        # Blocks (simple contiguous fallback for localization-driven partition)
        self.blocks: List[List[int]] = self._auto_blocks(self.n_spatial, self.n_max_block)
        self.block_index_of: List[int] = self._invert_blocks(self.blocks, self.n_spatial)

        # NN backbone (chain)
        self.nn_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(self.n_spatial - 1)]
        self.nn_color0: List[Tuple[int, int]] = [(i, j) for (i, j) in self.nn_edges if (i % 2) == 0]
        self.nn_color1: List[Tuple[int, int]] = [(i, j) for (i, j) in self.nn_edges if (i % 2) == 1]

        # Screened Layer-2 edges (distance-based proxy)
        self.extra_xy_edges_L2: List[Tuple[int, int]] = []
        self.extra_pair_edges_L2: List[Tuple[int, int]] = []
        if self.L >= 2 and self.n_spatial >= 4:
            self.extra_xy_edges_L2 = self._screen_edges_L2(
                degree_cap=self.delta_xy_cap, tau=self.tau
            )
            self.extra_pair_edges_L2 = self._screen_edges_L2(
                degree_cap=self.delta_pair_cap, tau=self.tau
            )

        # Jastrow bins (sparse, block-aware)
        self.jastrow_bins_L1: List[Dict] = self._build_jastrow_bins()
        self.jastrow_bins_L2: List[Dict] = self._build_jastrow_bins() if self.L >= 2 else []

        # OV-dyad pairs and ≤2 tied bins
        self.ov_pairs: List[Tuple[int, int, int]] = []  # (i_occ, a_virt, bin_idx)
        self.ov_bin_labels: List[str] = []  # e.g., ['strong', 'weak']
        self._build_ov_dyad_bins()

        # Pair-tree booster: pairs per level, one tied parameter per level
        self.tree_levels: List[List[Tuple[int, int]]] = self._build_pair_tree_levels(self.L_tree)

        # Parameter counting
        self.n_params = 0
        # PreRX
        if self.pre_rx_enable:
            if self.pre_rx_tied:
                self.n_pre_rx = 1
            else:
                self.n_pre_rx = self.n_qubits
        else:
            self.n_pre_rx = 0
        self.n_params += self.n_pre_rx
        # Layer-1 XY + pair-ring
        self.n_xy_L1 = len(self.nn_edges)
        self.n_pair_L1 = len(self.nn_edges)
        self.n_params += self.n_xy_L1 + self.n_pair_L1
        # U_on per block
        self.n_on = len(self.blocks)
        self.n_params += self.n_on
        # Jastrow L1
        self.n_jastrow_L1 = len(self.jastrow_bins_L1)
        self.n_params += self.n_jastrow_L1
        # OV dyad bins
        self.n_ov_bins = len(self.ov_bin_labels)
        self.n_params += self.n_ov_bins
        # Pair-tree zetas (one per level)
        self.n_tree = len(self.tree_levels)
        self.n_params += self.n_tree
        # Layer-2 extras
        self.n_xy_L2 = len(self.extra_xy_edges_L2)
        self.n_pair_L2 = len(self.extra_pair_edges_L2)
        self.n_params += self.n_xy_L2 + self.n_pair_L2
        # Jastrow L2
        self.n_jastrow_L2 = len(self.jastrow_bins_L2)
        self.n_params += self.n_jastrow_L2

    # ---------------------------
    # Structure builders
    # ---------------------------
    def _auto_blocks(self, n_spatial: int, n_max: int) -> List[List[int]]:
        blocks: List[List[int]] = []
        start = 0
        while start < n_spatial:
            end = min(n_spatial, start + n_max)
            blocks.append(list(range(start, end)))
            start = end
        return blocks

    def _invert_blocks(self, blocks: List[List[int]], n_spatial: int) -> List[int]:
        idx = [-1] * n_spatial
        for b_id, blk in enumerate(blocks):
            for p in blk:
                idx[p] = b_id
        return idx

    def _distance_weight(self, i: int, j: int) -> float:
        d = abs(i - j)
        return 0.0 if d <= 1 else 1.0 / float(d * d)

    def _screen_edges_L2(self, degree_cap: int, tau: float) -> List[Tuple[int, int]]:
        candidates: List[Tuple[int, int, float]] = []
        for i in range(self.n_spatial):
            for j in range(i + 2, self.n_spatial):  # exclude NN and self
                w = self._distance_weight(i, j)
                if w > 0.0:
                    candidates.append((i, j, w))
        if not candidates:
            return []
        candidates.sort(key=lambda x: x[2], reverse=True)
        total_mass = sum(w for _, _, w in candidates)
        picked: List[Tuple[int, int]] = []
        deg: Dict[int, int] = {i: 0 for i in range(self.n_spatial)}
        mass = 0.0
        for i, j, w in candidates:
            if deg[i] >= degree_cap or deg[j] >= degree_cap:
                continue
            picked.append((i, j))
            deg[i] += 1
            deg[j] += 1
            mass += w
            if mass / total_mass >= tau:
                break
        return picked

    def _build_jastrow_bins(self) -> List[Dict]:
        bins: List[Dict] = []
        # Intra-block pairs
        intra_pairs: List[Tuple[int, int]] = []
        for blk in self.blocks:
            for a in range(len(blk)):
                for b in range(a + 1, len(blk)):
                    intra_pairs.append((blk[a], blk[b]))
        if len(intra_pairs) >= self.m_min:
            bins.append({"label": "intra", "pairs": intra_pairs})
        # Near-block boundary pairs
        near_pairs: List[Tuple[int, int]] = []
        for b in range(len(self.blocks) - 1):
            lb = self.blocks[b]
            rb = self.blocks[b + 1]
            if lb and rb:
                near_pairs.append((lb[-1], rb[0]))
        if len(near_pairs) >= self.m_min:
            bins.append({"label": "near", "pairs": near_pairs})
        # Log-spaced inter-block chords
        max_delta = min(self.D_max, max(1, len(self.blocks) - 1))
        deltas: List[int] = []
        d = 2
        while d <= max_delta and d <= len(self.blocks) - 1:
            deltas.append(d)
            d *= 2
        if not deltas and len(self.blocks) > 2:
            deltas = [len(self.blocks) - 1]
        for delta in deltas:
            chord_pairs: List[Tuple[int, int]] = []
            for b in range(len(self.blocks) - delta):
                p = self.blocks[b][0]
                q = self.blocks[b + delta][0]
                chord_pairs.append((p, q))
            if len(chord_pairs) >= self.m_min:
                bins.append({"label": f"delta{delta}", "pairs": chord_pairs})
        return bins

    def _build_ov_dyad_bins(self) -> None:
        n_occ = min(self.n_spatial, self.n_elec // 2)
        n_virt = max(0, self.n_spatial - n_occ)
        if n_occ <= 0 or n_virt <= 0:
            self.ov_pairs = []
            self.ov_bin_labels = []
            return
        virtuals = list(range(n_occ, self.n_spatial))

        # Score candidate a(i) by intra-block priority then by inverse distance
        cand_pairs: List[Tuple[int, int, float]] = []  # (i, a, score)
        for i in range(n_occ):
            bi = self.block_index_of[i]
            intras = [a for a in virtuals if self.block_index_of[a] == bi]
            rest = [a for a in virtuals if self.block_index_of[a] != bi]
            ordered = intras + rest
            if not ordered:
                continue
            a_best = ordered[0]
            score = 1.0 + self._distance_weight(i, a_best)  # intra gets boost
            cand_pairs.append((i, a_best, score))

        if not cand_pairs:
            self.ov_pairs = []
            self.ov_bin_labels = []
            return

        cand_pairs.sort(key=lambda x: x[2], reverse=True)
        total = sum(s for _, _, s in cand_pairs)
        strong_cut = self.w_cut * total
        acc = 0.0
        bin_assign: List[int] = []
        for _, _, s in cand_pairs:
            if acc < strong_cut:
                bin_assign.append(0)  # strong bin
                acc += s
            else:
                bin_assign.append(1)  # weak bin
        # Build pairs with bin indices; possibly collapse to single bin if weak bin too small
        weak_count = sum(1 for b in bin_assign if b == 1)
        if weak_count < self.m_min:
            self.ov_bin_labels = ["strong"]
            self.ov_pairs = [(i, a, 0) for (i, a, _), _b in zip(cand_pairs, bin_assign)]
        else:
            self.ov_bin_labels = ["strong", "weak"]
            self.ov_pairs = [(i, a, b) for (i, a, _), b in zip(cand_pairs, bin_assign)]

    def _build_pair_tree_levels(self, L_tree: int) -> List[List[Tuple[int, int]]]:
        levels: List[List[Tuple[int, int]]] = []
        if self.n_spatial <= 1:
            return levels
        for ell in range(L_tree):
            stride = 2 ** ell
            group = 2 * stride
            pairs: List[Tuple[int, int]] = []
            start = 0
            while start + group - 1 < self.n_spatial:
                p = start
                q = start + stride
                if q < self.n_spatial:
                    pairs.append((p, q))
                start += group
            if pairs:
                levels.append(pairs)
        return levels

    # ---------------------------
    # Wire helpers
    # ---------------------------
    def _alpha_wire(self, spatial: int) -> int:
        return 2 * spatial

    def _beta_wire(self, spatial: int) -> int:
        return 2 * spatial + 1

    def _orbital_wires(self, p: int, q: int) -> List[int]:
        return [self._alpha_wire(p), self._alpha_wire(q), self._beta_wire(p), self._beta_wire(q)]

    def _zz_echo(self, p: int, q: int, alpha: float) -> None:
        pa, qa = self._alpha_wire(p), self._alpha_wire(q)
        pb, qb = self._beta_wire(p), self._beta_wire(q)
        qml.IsingZZ(phi=2.0 * alpha, wires=[pa, qa])
        qml.IsingZZ(phi=2.0 * alpha, wires=[pb, qb])

    def _zz_echo_dag(self, p: int, q: int, alpha: float) -> None:
        pa, qa = self._alpha_wire(p), self._alpha_wire(q)
        pb, qb = self._beta_wire(p), self._beta_wire(q)
        qml.IsingZZ(phi=-2.0 * alpha, wires=[pa, qa])
        qml.IsingZZ(phi=-2.0 * alpha, wires=[pb, qb])

    def _apply_jastrow_bin(self, phi: float, bin_def: Dict) -> None:
        for (p, q) in bin_def["pairs"]:
            pa, qa = self._alpha_wire(p), self._alpha_wire(q)
            pb, qb = self._beta_wire(p), self._beta_wire(q)
            qml.IsingZZ(phi=2.0 * phi, wires=[pa, qa])
            qml.IsingZZ(phi=2.0 * phi, wires=[pb, qb])

    def _apply_on_site_block(self, eta: float, block: List[int]) -> None:
        for p in block:
            pa, pb = self._alpha_wire(p), self._beta_wire(p)
            qml.ControlledPhaseShift(phi=-eta, wires=[pa, pb])

    def _hf_prep(self) -> None:
        occ = np.zeros(self.n_qubits, dtype=int)
        for w in range(min(self.n_elec, self.n_qubits)):
            occ[w] = 1
        qml.BasisStatePreparation(basis_state=occ, wires=list(range(self.n_qubits)))

    # ---------------------------
    # Circuit
    # ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # HF reference
        self._hf_prep()

        idx = 0
        # Optional PreRX (tiny, non-diagonal); default disabled
        if self.pre_rx_enable and self.n_pre_rx > 0:
            if self.pre_rx_tied:
                rho = params[idx]
                idx += 1
                for w in range(self.n_qubits):
                    qml.RX(phi=rho, wires=w)
            else:
                for w in range(self.n_qubits):
                    rho_w = params[idx]
                    idx += 1
                    qml.RX(phi=rho_w, wires=w)

        # Layer-1: Echoed NN spin-adapted XY (two-color)
        for (p, q) in self.nn_color0:
            theta = params[idx]
            idx += 1
            self._zz_echo(p, q, self.alpha1)
            qml.OrbitalRotation(phi=theta, wires=self._orbital_wires(p, q))
            self._zz_echo_dag(p, q, self.alpha1)
        for (p, q) in self.nn_color1:
            theta = params[idx]
            idx += 1
            self._zz_echo(p, q, self.alpha1)
            qml.OrbitalRotation(phi=theta, wires=self._orbital_wires(p, q))
            self._zz_echo_dag(p, q, self.alpha1)

        # Layer-1: Untied NN pair-ring
        for (p, q) in self.nn_edges:
            varphi = params[idx]
            idx += 1
            qml.DoubleExcitation(phi=varphi, wires=[self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)])

        # Diagonals: U_on per block
        for blk in self.blocks:
            eta = params[idx]
            idx += 1
            self._apply_on_site_block(eta=eta, block=blk)

        # Jastrow Layer-1
        for b in range(self.n_jastrow_L1):
            phi = params[idx]
            idx += 1
            self._apply_jastrow_bin(phi=phi, bin_def=self.jastrow_bins_L1[b])

        # OV-dyad with ≤2 tied bins
        ov_offset = idx
        for (i, a, bin_idx) in self.ov_pairs:
            theta_ov = params[ov_offset + bin_idx]
            qml.OrbitalRotation(phi=theta_ov, wires=self._orbital_wires(i, a))
        idx += self.n_ov_bins

        # Pair-tree booster: one parameter per level, tied across level pairs
        for ell, pairs in enumerate(self.tree_levels):
            zeta = params[idx]
            idx += 1
            for (p, q) in pairs:
                qml.DoubleExcitation(phi=zeta, wires=[self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)])

        # Optional Layer-2 tail: extra XY, extra pair-ring, Jastrow^(2)
        for (p, q) in self.extra_xy_edges_L2:
            theta2 = params[idx]
            idx += 1
            self._zz_echo(p, q, self.alpha1)
            qml.OrbitalRotation(phi=theta2, wires=self._orbital_wires(p, q))
            self._zz_echo_dag(p, q, self.alpha1)

        for (p, q) in self.extra_pair_edges_L2:
            varphi2 = params[idx]
            idx += 1
            qml.DoubleExcitation(phi=varphi2, wires=[self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)])

        for b in range(self.n_jastrow_L2):
            phi2 = params[idx]
            idx += 1
            self._apply_jastrow_bin(phi=phi2, bin_def=self.jastrow_bins_L2[b])

        # End of circuit (no measurements)
