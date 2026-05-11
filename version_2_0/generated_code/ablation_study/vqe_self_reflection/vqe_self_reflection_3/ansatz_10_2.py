from typing import cast, Dict, List, Tuple, Optional

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Silence NumPy 2.0 __array_wrap__ deprecation warnings originating from upstream dependencies
warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__.*",
    category=DeprecationWarning,
)


class PCFirstPassPairTreeOVDyadicFinalRefined(BaseVQEAnsatz):
    """PC-FirstPass + Pair-Tree + OV-Dyadic (Final Refined) ansatz.

    Blocks (in application order from reference |HF>):
    - U_fiber (Givens/OrbitalRotation chain)
    - U_core (two-color NN IsingXY per spin)
    - U_XY-echo,edge (untied per-edge IsingXY with global echo phases)
    - U_pc,NN (pair-conditioned on-site ZZ with a single chi)
    - U_pair-ring (DoubleExcitation along NN backbone)
    - U_pair-tree (binary-tree non-overlapping pair edges; level-global or per-edge params)
    - U_OV,dyad (occupied-virtual dyadic XY mixer, shared per bin)
    - U_on (on-site Z phases; even/odd tying optional)
    - U_JLap (sparse Jastrow ZZ on ring ∪ dyadic chords)
    - Tail layers l=2..L: (AXY ring, pair ring, Jastrow), lightly tied

    Notes:
    - Spin wires are interleaved: [a0, b0, a1, b1, ..., a_{N-1}, b_{N-1}].
    - All trainable angles are provided externally via `params` at runtime.
    - Hyperparameters are auto-computed from Hamiltonian sizes with safe defaults.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "parity",
        L: int = 2,
        L_tree: Optional[int] = None,
        D_max: Optional[int] = None,
        D_ov: Optional[int] = None,
        irrep_tying: bool = True,
        eq_tying_level: bool = False,
        ring_closure: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from the Hamiltonian (strictly via allowed getters)
        n_qubits_from_h = int(self.hamiltonian.get_n_qubits())
        n_spin_orbs = int(self.hamiltonian.get_spin_orbitals())
        self.n_qubits: int = n_spin_orbs if n_spin_orbs > 0 else n_qubits_from_h

        # Robustly obtain device wires (and count) to avoid WireError if Ham size > device size
        dev_wires_list: List = []
        dev_num_wires: Optional[int] = None
        # Search common attributes where a PennyLane device might be stored
        candidate_objs = [self.device]
        for attr in ("qml_device", "pl_device", "device", "dev", "_device", "_qml_device"):
            obj = getattr(self.device, attr, None)
            if obj is not None:
                candidate_objs.append(obj)
        for obj in candidate_objs:
            wires_obj = getattr(obj, "wires", None)
            if wires_obj is not None:
                try:
                    wlist = list(wires_obj)
                    if len(wlist) > 0:
                        dev_wires_list = wlist
                        break
                except Exception:
                    pass
            num_attr = getattr(obj, "num_wires", None)
            if isinstance(num_attr, int) and num_attr > 0 and dev_num_wires is None:
                dev_num_wires = num_attr
        if len(dev_wires_list) == 0 and isinstance(dev_num_wires, int) and dev_num_wires > 0:
            dev_wires_list = list(range(dev_num_wires))

        # Clamp to device wire count if available
        if len(dev_wires_list) > 0:
            self.n_qubits = min(self.n_qubits, len(dev_wires_list))

        self.n_spatial: int = max(self.n_qubits // 2, 0)
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        self.n_occ: int = min(self.n_spatial, max(self.n_electrons // 2, 0))
        self.n_virt: int = max(self.n_spatial - self.n_occ, 0)

        # Hyperparameters
        self.mapping: str = mapping if mapping in {"parity", "jw"} else "parity"
        self.L: int = max(int(L), 1)
        # Tree levels: default 1 for N>=2, else 0
        if L_tree is None:
            self.L_tree: int = 0 if self.n_spatial < 2 else min(2, int(math.ceil(math.log2(max(self.n_spatial, 1)))))
        else:
            self.L_tree = max(int(L_tree), 0)
        # Jastrow dyadic max distance exponent
        if D_max is None:
            self.D_max: int = 0 if self.n_spatial < 2 else int(min(3, math.ceil(math.log2(self.n_spatial))))
        else:
            self.D_max = max(int(D_max), 0)
        # OV bins
        if D_ov is None:
            self.D_ov: int = 0 if self.n_virt < 2 else int(min(4, math.ceil(math.log2(self.n_virt))))
        else:
            self.D_ov = max(int(D_ov), 0)
        self.irrep_tying: bool = bool(irrep_tying)
        self.eq_tying_level: bool = bool(eq_tying_level)  # if True: one param per tree level; else per edge
        self.ring_closure: bool = bool(ring_closure)

        # Wire helpers (interleaved spins) — use device wires to avoid wires not on device
        if len(dev_wires_list) > 0:
            self._wires = dev_wires_list[: self.n_qubits]
        else:
            self._wires = list(range(self.n_qubits))
        self._alpha = lambda p: self._wires[2 * p]
        self._beta = lambda p: self._wires[2 * p + 1]

        # Backbone ring edges over spatial orbitals
        self.ring_edges: List[Tuple[int, int]] = self._make_backbone_edges(self.n_spatial, self.ring_closure)
        # Givens chain edges (open chain for Slater prep)
        self.givens_chain_edges: List[Tuple[int, int]] = [(s, s + 1) for s in range(max(self.n_spatial - 1, 0))]
        # Pair-tree levels (non-overlapping per level)
        self.tree_levels: List[List[Tuple[int, int]]] = self._make_tree_levels(self.n_spatial, self.L_tree)
        # OV-dyadic bins (shared per bin)
        self.ov_bins: List[List[Tuple[int, int]]] = self._make_ov_dyadic_bins(self.n_occ, self.n_virt, self.D_ov)
        # Jastrow edges (ring ∪ dyadic chords)
        self.jastrow_edges: List[Tuple[int, int]] = self._make_jastrow_edges(self.n_spatial, self.ring_edges, self.D_max)

        # On-site tying groups: even/odd or per-site
        self.n_eta: int = (2 if self.irrep_tying else self.n_spatial) if self.n_spatial > 0 else 0

        # Parameter bookkeeping
        self.param_slices: Dict[str, slice] = {}
        self.pair_tree_slices: List[Dict[str, slice]] = []  # per level: either {'level':slice} or {'edges':slice}
        self.tail_layer_slices: List[Dict[str, slice]] = []  # per tail layer l>=2

        cursor = 0

        # U_fiber (Givens chain): one angle per neighbor pair
        self.n_givens = len(self.givens_chain_edges)
        if self.n_givens > 0:
            self.param_slices["fiber_givens"] = slice(cursor, cursor + self.n_givens)
            cursor += self.n_givens

        # U_core (two-color XY): two shared angles
        self.n_core = 2 if len(self.ring_edges) > 0 else 0
        if self.n_core > 0:
            self.param_slices["core_AB"] = slice(cursor, cursor + self.n_core)
            cursor += self.n_core

        # XY-echo per ring edge + two global echo phases
        self.n_xy_edges = len(self.ring_edges)
        if self.n_xy_edges > 0:
            self.param_slices["xy_echo_edges"] = slice(cursor, cursor + self.n_xy_edges)
            cursor += self.n_xy_edges
            self.param_slices["xy_echo_globals"] = slice(cursor, cursor + 2)
            cursor += 2

        # Pair-conditioned NN (single chi)
        self.n_pc = 1 if self.n_spatial > 0 else 0
        if self.n_pc > 0:
            self.param_slices["pc_nn"] = slice(cursor, cursor + 1)
            cursor += 1

        # Pair ring: per ring edge
        self.n_pair_edges = len(self.ring_edges)
        if self.n_pair_edges > 0:
            self.param_slices["pair_ring_edges"] = slice(cursor, cursor + self.n_pair_edges)
            cursor += self.n_pair_edges

        # Pair-tree: per level (1 param) if eq_tying_level else per edge
        for lvl, edges in enumerate(self.tree_levels):
            level_slices: Dict[str, slice] = {}
            if len(edges) == 0:
                self.pair_tree_slices.append(level_slices)
                continue
            if self.eq_tying_level:
                level_slices["level"] = slice(cursor, cursor + 1)
                cursor += 1
            else:
                level_slices["edges"] = slice(cursor, cursor + len(edges))
                cursor += len(edges)
            self.pair_tree_slices.append(level_slices)

        # OV-dyad: per-bin shared angle
        self.n_ov_bins = len(self.ov_bins)
        if self.n_ov_bins > 0:
            self.param_slices["ov_bins"] = slice(cursor, cursor + self.n_ov_bins)
            cursor += self.n_ov_bins

        # On-site phases: either 2 (even/odd) or N sites
        if self.n_eta > 0:
            self.param_slices["onsite_eta"] = slice(cursor, cursor + self.n_eta)
            cursor += self.n_eta

        # Jastrow L1: per jastrow edge
        self.n_j1 = len(self.jastrow_edges)
        if self.n_j1 > 0:
            self.param_slices["jastrow_L1"] = slice(cursor, cursor + self.n_j1)
            cursor += self.n_j1

        # Tail layers (l=2..L): AXY ring + pair ring + Jastrow
        for _ in range(max(self.L - 1, 0)):
            layer: Dict[str, slice] = {}
            if self.n_xy_edges > 0:
                layer["axy_ring_edges"] = slice(cursor, cursor + self.n_xy_edges)
                cursor += self.n_xy_edges
            if self.n_pair_edges > 0:
                layer["pair_ring_edges"] = slice(cursor, cursor + self.n_pair_edges)
                cursor += self.n_pair_edges
            if self.n_j1 > 0:
                layer["jastrow_edges"] = slice(cursor, cursor + self.n_j1)
                cursor += self.n_j1
            self.tail_layer_slices.append(layer)

        # Total params
        self.n_params: int = cursor

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the ansatz circuit using the provided parameter vector.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # HF reference state (closed shell) in interleaved spin ordering
        if self.n_qubits > 0:
            occ = np.zeros(self.n_qubits, dtype=np.int8)
            for p in range(self.n_occ):
                a = self._alpha(p)
                b = self._beta(p)
                # Map wire labels back to positions in self._wires for occupancy vector
                try:
                    ia = self._wires.index(a)
                    if ia < self.n_qubits:
                        occ[ia] = 1
                except ValueError:
                    pass
                try:
                    ib = self._wires.index(b)
                    if ib < self.n_qubits:
                        occ[ib] = 1
                except ValueError:
                    pass
            qml.BasisState(occ, wires=self._wires)

        # U_fiber: Givens (spin-adapted) via OrbitalRotation along open chain
        if self.n_givens > 0:
            sl = self.param_slices["fiber_givens"]
            for k, (p, q) in enumerate(self.givens_chain_edges):
                phi = params[sl.start + k]
                qml.OrbitalRotation(phi=phi, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])

        # U_core: two-color NN XY (shared theta_A/theta_B by site parity)
        if self.n_core > 0:
            sl = self.param_slices["core_AB"]
            theta_A = params[sl.start + 0]
            theta_B = params[sl.start + 1]
            for (p, q) in self.ring_edges:
                th = theta_A if (p % 2 == 0) else theta_B
                qml.IsingXY(phi=th, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=th, wires=[self._beta(p), self._beta(q)])

        # U_XY-echo,edge: per-edge XY with global echo phases
        if self.n_xy_edges > 0:
            sl_e = self.param_slices["xy_echo_edges"]
            sl_g = self.param_slices["xy_echo_globals"]
            alpha_1 = params[sl_g.start + 0]
            alpha_1_tilde = params[sl_g.start + 1]
            for idx, (p, q) in enumerate(self.ring_edges):
                theta_e = params[sl_e.start + idx]
                # pre-echo local Z on site p (both spins)
                qml.RZ(phi=alpha_1, wires=self._alpha(p))
                qml.RZ(phi=alpha_1, wires=self._beta(p))
                # XY per spin
                qml.IsingXY(phi=theta_e, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=theta_e, wires=[self._beta(p), self._beta(q)])
                # post-echo
                qml.RZ(phi=-alpha_1_tilde, wires=self._alpha(p))
                qml.RZ(phi=-alpha_1_tilde, wires=self._beta(p))

        # U_pc,NN: on-site ZZ conditioning (shared chi_1)
        if self.n_pc > 0:
            chi_1 = params[self.param_slices["pc_nn"].start]
            for p in range(self.n_spatial):
                qml.IsingZZ(phi=chi_1, wires=[self._alpha(p), self._beta(p)])

        # U_pair-ring: DoubleExcitation on backbone ring
        if self.n_pair_edges > 0:
            sl = self.param_slices["pair_ring_edges"]
            for idx, (p, q) in enumerate(self.ring_edges):
                phi_pair = params[sl.start + idx]
                qml.DoubleExcitation(phi=phi_pair, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])

        # U_pair-tree: level-wise non-overlapping pair exchanges
        for lvl, edges in enumerate(self.tree_levels):
            if len(edges) == 0:
                continue
            sl_map = self.pair_tree_slices[lvl]
            if "level" in sl_map:
                zeta = params[sl_map["level"].start]
                for (p, q) in edges:
                    qml.DoubleExcitation(phi=zeta, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])
            else:
                sl = sl_map["edges"]
                for k, (p, q) in enumerate(edges):
                    zeta_k = params[sl.start + k]
                    qml.DoubleExcitation(phi=zeta_k, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])

        # U_OV,dyad: occupied-virtual mixers (shared per dyadic bin)
        if self.n_ov_bins > 0:
            sl = self.param_slices["ov_bins"]
            for b, pairs in enumerate(self.ov_bins):
                theta_b = params[sl.start + b]
                for (i_occ, a_virt_spatial) in pairs:
                    qml.IsingXY(phi=theta_b, wires=[self._alpha(i_occ), self._alpha(a_virt_spatial)])
                    qml.IsingXY(phi=theta_b, wires=[self._beta(i_occ), self._beta(a_virt_spatial)])

        # U_on: on-site Z phases (even/odd tying optional)
        if self.n_eta > 0:
            sl = self.param_slices["onsite_eta"]
            for p in range(self.n_spatial):
                eta = params[sl.start + (p % 2)] if self.irrep_tying else params[sl.start + p]
                qml.RZ(phi=eta, wires=self._alpha(p))
                qml.RZ(phi=eta, wires=self._beta(p))

        # U_JLap (L1): Jastrow ZZ across selected edges
        if self.n_j1 > 0:
            sl = self.param_slices["jastrow_L1"]
            for idx, (p, q) in enumerate(self.jastrow_edges):
                phi_j = params[sl.start + idx]
                qml.IsingZZ(phi=phi_j, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=phi_j, wires=[self._beta(p), self._beta(q)])

        # Tail layers l=2..L: AXY ring + pair ring + Jastrow
        for layer_slices in self.tail_layer_slices:
            if "axy_ring_edges" in layer_slices:
                sl_xy = layer_slices["axy_ring_edges"]
                for idx, (p, q) in enumerate(self.ring_edges):
                    theta_l = params[sl_xy.start + idx]
                    qml.IsingXY(phi=theta_l, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingXY(phi=theta_l, wires=[self._beta(p), self._beta(q)])
            if "pair_ring_edges" in layer_slices:
                sl_pr = layer_slices["pair_ring_edges"]
                for idx, (p, q) in enumerate(self.ring_edges):
                    phi_l = params[sl_pr.start + idx]
                    qml.DoubleExcitation(phi=phi_l, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])
            if "jastrow_edges" in layer_slices:
                sl_j = layer_slices["jastrow_edges"]
                for idx, (p, q) in enumerate(self.jastrow_edges):
                    phi_lj = params[sl_j.start + idx]
                    qml.IsingZZ(phi=phi_lj, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingZZ(phi=phi_lj, wires=[self._beta(p), self._beta(q)])

    # -----------------------------
    # helpers
    # -----------------------------
    @staticmethod
    def _make_backbone_edges(n: int, ring: bool) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n <= 1:
            return edges
        for s in range(n - 1):
            edges.append((s, s + 1))
        if ring and n >= 3:
            edges.append((n - 1, 0))
        uniq: List[Tuple[int, int]] = []
        seen = set()
        for (p, q) in edges:
            a, b = (p, q) if p < q else (q, p)
            if a != b and (a, b) not in seen:
                uniq.append((a, b))
                seen.add((a, b))
        return uniq

    @staticmethod
    def _make_tree_levels(n: int, L_tree: int) -> List[List[Tuple[int, int]]]:
        """Binary-tree style non-overlapping pairings per level using dyadic offsets d=2^{l-1}.
        Within each level, use p in [0, 2d, 4d, ...] to avoid overlap. For odd n, some orbitals may be unused.
        """
        levels: List[List[Tuple[int, int]]] = []
        if n <= 1 or L_tree <= 0:
            return levels
        for l in range(1, L_tree + 1):
            d = 2 ** (l - 1)
            if d >= n:
                levels.append([])
                continue
            edges: List[Tuple[int, int]] = []
            p = 0
            visited = set()
            while p < n:
                q = (p + d) % n
                a, b = (p, q) if p < q else (q, p)
                if a != b and (a not in visited) and (b not in visited):
                    edges.append((a, b))
                    visited.add(a)
                    visited.add(b)
                p += 2 * d
            levels.append(edges)
        return levels

    @staticmethod
    def _make_jastrow_edges(n: int, ring_edges: List[Tuple[int, int]], D_max: int) -> List[Tuple[int, int]]:
        edges_set = set((min(p, q), max(p, q)) for (p, q) in ring_edges)
        if n <= 1:
            return sorted(list(edges_set))
        for k in range(1, max(int(D_max), 0) + 1):
            d = 2 ** k
            if d >= n:
                continue
            for p in range(n):
                q = (p + d) % n
                a, b = (p, q) if p < q else (q, p)
                if a != b:
                    edges_set.add((a, b))
        return sorted(list(edges_set))

    @staticmethod
    def _make_ov_dyadic_bins(n_occ: int, n_virt: int, D_ov: int) -> List[List[Tuple[int, int]]]:
        bins: List[List[Tuple[int, int]]] = []
        if n_occ <= 0 or n_virt <= 0:
            return bins
        for k in range(0, max(int(D_ov), 0)):
            d = 2 ** k
            pairs: List[Tuple[int, int]] = []
            for i in range(n_occ):
                a = (i + d) % n_virt
                # map to spatial index of virtual orbital = n_occ + a
                pairs.append((i, n_occ + a))
            bins.append(pairs)
        return bins
