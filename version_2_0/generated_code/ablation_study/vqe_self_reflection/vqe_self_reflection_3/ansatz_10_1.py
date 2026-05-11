from typing import cast, Dict, List, Tuple, Optional

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PCFirstPassOVDyadicRefined(BaseVQEAnsatz):
    """PC-FirstPass + OV-Dyadic (refined) ansatz: depth-efficient Slater pre-pass,
    clean edge-local echoed XY, pair ring, OV-dyadic mixer; then on-site U and sparse Jastrow.

    Notes:
    - The ansatz is device- and size-independent; all wire indexing is derived from the provided Hamiltonian.
    - This implementation assumes an interleaved spin-wire ordering per spatial orbital:
      wires = [alpha(0), beta(0), alpha(1), beta(1), ..., alpha(n-1), beta(n-1)].
    - All trainable rotation angles are supplied via the `params` argument of `circuit`.
    - Hyperparameters are automatically computed from Hamiltonian sizes with sensible defaults and can be overridden.

    Args:
        device (BaseDevice): backend device wrapper (unused directly here).
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor.
        mapping (str, optional): logical mapping label in {"parity","jw"}. Only affects internal choices
            (no measurement operators are inserted here). Defaults to "parity".
        L (int, optional): total number of layers (>=1). Defaults to 2.
        D_max (Optional[int], optional): max dyadic chord exponent for Jastrow distances. If None, set to
            min(3, ceil(log2(n_spatial))) when n_spatial >= 2, else 0. Defaults to None.
        D_ov (Optional[int], optional): number of OV dyadic bins. If None, set to min(3, ceil(log2(n_virt)))
            when n_virt >= 2, else 0. Defaults to None.
        irrep_tying (bool, optional): tie on-site phases by even/odd spatial index. Defaults to True.
        ring_closure (bool, optional): use ring (closed chain) for backbone; if False, uses open chain.
            Defaults to True.
        delta_xy (int, optional): degree cap placeholder for XY screening (unused here, kept for API). Defaults to 3.
        delta_pair (int, optional): degree cap placeholder for pair screening (unused here, kept for API). Defaults to 2.
        tau (float, optional): percentile threshold placeholder for screening (unused here). Defaults to 0.8.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "parity",
        L: int = 2,
        D_max: Optional[int] = None,
        D_ov: Optional[int] = None,
        irrep_tying: bool = True,
        ring_closure: bool = True,
        delta_xy: int = 3,
        delta_pair: int = 2,
        tau: float = 0.8,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes and electron counts
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        # guard: prefer the Hamiltonian-reported spin orbitals when consistent
        if self.n_spin_orbs != self.n_qubits and self.n_spin_orbs > 0:
            # ensure coherence; fall back to n_qubits
            self.n_spin_orbs = self.n_qubits
        self.n_spatial: int = max(self.n_spin_orbs // 2, 0)
        self.n_electrons: int = max(self.hamiltonian.get_electrons(), 0)
        self.n_occ: int = min(self.n_spatial, max(self.n_electrons // 2, 0))  # closed-shell assumption by default
        self.n_virt: int = max(self.n_spatial - self.n_occ, 0)

        # hyperparameters
        self.mapping: str = mapping if mapping in {"parity", "jw"} else "parity"
        self.L: int = max(int(L), 1)
        if D_max is None:
            self.D_max: int = 0 if self.n_spatial < 2 else int(min(3, math.ceil(math.log2(self.n_spatial))))
        else:
            self.D_max = max(int(D_max), 0)
        if D_ov is None:
            if self.n_virt >= 2:
                self.D_ov: int = int(min(3, math.ceil(math.log2(self.n_virt))))
            else:
                self.D_ov = 0
        else:
            self.D_ov = max(int(D_ov), 0)
        self.irrep_tying: bool = bool(irrep_tying)
        self.ring_closure: bool = bool(ring_closure)
        self.delta_xy: int = max(int(delta_xy), 0)
        self.delta_pair: int = max(int(delta_pair), 0)
        self.tau: float = float(tau)

        # precompute wire index helpers for interleaved spin ordering
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1
        self._all_wires = list(range(self.n_qubits))

        # build backbone edges (spatial)
        self.ring_edges: List[Tuple[int, int]] = self._make_backbone_edges(self.n_spatial, self.ring_closure)

        # Givens/Slater prep neighbors (open chain for depth efficiency)
        self.givens_chain_edges: List[Tuple[int, int]] = [(s, s + 1) for s in range(max(self.n_spatial - 1, 0))]

        # OV dyadic bins: each bin has a set of (i_occ, a_virt) pairs
        self.ov_bins: List[List[Tuple[int, int]]] = self._make_ov_dyadic_bins(self.n_occ, self.n_virt, self.D_ov)

        # Jastrow chords: dyadic distances for spatial ring; E_J = ring ∪ chords
        self.jastrow_edges: List[Tuple[int, int]] = self._make_jastrow_edges(self.n_spatial, self.ring_edges, self.D_max)

        # on-site parameter tying (even/odd) count
        self.n_eta: int = (2 if self.irrep_tying else self.n_spatial) if self.n_spatial > 0 else 0

        # parameter bookkeeping: assign contiguous slices for each block
        self.param_slices: Dict[str, slice] = {}
        cursor = 0

        # U_fiber: one Givens angle per neighbor pair in open chain
        self.n_givens = len(self.givens_chain_edges)
        if self.n_givens > 0:
            self.param_slices["fiber_givens"] = slice(cursor, cursor + self.n_givens)
            cursor += self.n_givens

        # U_core: two shared angles (A/B coloring) if at least one edge exists
        self.n_core = 2 if len(self.ring_edges) > 0 else 0
        if self.n_core > 0:
            self.param_slices["core_AB"] = slice(cursor, cursor + self.n_core)
            cursor += self.n_core

        # XY-echo along ring edges: per-edge angle + two global echo phases
        self.n_xy_edges = len(self.ring_edges)
        if self.n_xy_edges > 0:
            self.param_slices["xy_echo_edges"] = slice(cursor, cursor + self.n_xy_edges)
            cursor += self.n_xy_edges
            # two global echo params
            self.param_slices["xy_echo_globals"] = slice(cursor, cursor + 2)
            cursor += 2

        # Pair-conditioned NN (on-site conditioning parameter)
        self.n_pc = 1 if self.n_spatial > 0 else 0
        if self.n_pc > 0:
            self.param_slices["pc_nn"] = slice(cursor, cursor + 1)
            cursor += 1

        # Pair ring: per-edge parameter
        self.n_pair_edges = len(self.ring_edges)
        if self.n_pair_edges > 0:
            self.param_slices["pair_ring_edges"] = slice(cursor, cursor + self.n_pair_edges)
            cursor += self.n_pair_edges

        # OV-dyad: per-bin shared parameter
        self.n_ov_bins = len(self.ov_bins)
        if self.n_ov_bins > 0:
            self.param_slices["ov_bins"] = slice(cursor, cursor + self.n_ov_bins)
            cursor += self.n_ov_bins

        # On-site U: per irrep or per site
        if self.n_eta > 0:
            self.param_slices["onsite_eta"] = slice(cursor, cursor + self.n_eta)
            cursor += self.n_eta

        # Jastrow layer-1: per-edge parameter over jastrow_edges
        self.n_j1 = len(self.jastrow_edges)
        if self.n_j1 > 0:
            self.param_slices["jastrow_L1"] = slice(cursor, cursor + self.n_j1)
            cursor += self.n_j1

        # Additional layers l=2..L: for each layer, XY ring per-edge + pair ring per-edge + Jastrow per-edge
        self.tail_layer_slices: List[Dict[str, slice]] = []
        for l in range(2, self.L + 1):
            layer_slices: Dict[str, slice] = {}
            if self.n_xy_edges > 0:
                layer_slices["axy_ring_edges"] = slice(cursor, cursor + self.n_xy_edges)
                cursor += self.n_xy_edges
            if self.n_pair_edges > 0:
                layer_slices["pair_ring_edges"] = slice(cursor, cursor + self.n_pair_edges)
                cursor += self.n_pair_edges
            if self.n_j1 > 0:
                layer_slices["jastrow_edges"] = slice(cursor, cursor + self.n_j1)
                cursor += self.n_j1
            self.tail_layer_slices.append(layer_slices)

        # total parameters
        self.n_params: int = cursor

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PC-FirstPass + OV-Dyadic (refined) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Prepare closed-shell HF as computational basis state (interleaved spin ordering)
        if self.n_qubits > 0:
            occ = np.zeros(self.n_qubits, dtype=int)
            for p in range(self.n_occ):
                occ[self._alpha(p)] = 1
                if self._beta(p) < self.n_qubits:
                    occ[self._beta(p)] = 1
            qml.BasisState(state=occ, wires=self._all_wires)

        # U_fiber: spin-adapted Givens via qml.OrbitalRotation nearest neighbors (open chain)
        if self.n_givens > 0:
            sl = self.param_slices["fiber_givens"]
            for (k, (p, q)) in enumerate(self.givens_chain_edges):
                phi = params[sl.start + k]
                wires4 = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
                qml.OrbitalRotation(phi=phi, wires=wires4)

        # U_core: two-color XY over backbone (A/B)
        if self.n_core > 0:
            sl = self.param_slices["core_AB"]
            theta_A = params[sl.start + 0]
            theta_B = params[sl.start + 1]
            for (p, q) in self.ring_edges:
                theta = theta_A if (p % 2 == 0) else theta_B
                # spin-preserving XY on both spins
                qml.IsingXY(phi=theta, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=theta, wires=[self._beta(p), self._beta(q)])

        # XY-echo along ring edges: per-edge angles + two global echo phases
        if self.n_xy_edges > 0:
            sl_edges = self.param_slices["xy_echo_edges"]
            sl_glob = self.param_slices["xy_echo_globals"]
            alpha_1 = params[sl_glob.start + 0]
            alpha_1_tilde = params[sl_glob.start + 1]
            for idx, (p, q) in enumerate(self.ring_edges):
                theta_e = params[sl_edges.start + idx]
                # pre-echo (local Z phases on site p)
                qml.RZ(phi=alpha_1, wires=self._alpha(p))
                qml.RZ(phi=alpha_1, wires=self._beta(p))
                # XY on both spins
                qml.IsingXY(phi=theta_e, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=theta_e, wires=[self._beta(p), self._beta(q)])
                # post-echo
                qml.RZ(phi=-alpha_1_tilde, wires=self._alpha(p))
                qml.RZ(phi=-alpha_1_tilde, wires=self._beta(p))

        # Pair-conditioned NN (on-site ZZ as conditioning proxy), shared chi_1
        if self.n_pc > 0:
            sl = self.param_slices["pc_nn"]
            chi_1 = params[sl.start]
            for p in range(self.n_spatial):
                qml.IsingZZ(phi=chi_1, wires=[self._alpha(p), self._beta(p)])

        # Pair ring: seniority-zero exchange along backbone
        if self.n_pair_edges > 0:
            sl = self.param_slices["pair_ring_edges"]
            for idx, (p, q) in enumerate(self.ring_edges):
                phi_pair = params[sl.start + idx]
                wires4 = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
                qml.DoubleExcitation(phi=phi_pair, wires=wires4)

        # OV-dyadic sweep: shared angle per dyadic bin
        if self.n_ov_bins > 0:
            sl = self.param_slices["ov_bins"]
            for b, pairs in enumerate(self.ov_bins):
                theta_bin = params[sl.start + b]
                for (i_occ, a_virt) in pairs:
                    # XY hopping per spin
                    qml.IsingXY(phi=theta_bin, wires=[self._alpha(i_occ), self._alpha(a_virt)])
                    qml.IsingXY(phi=theta_bin, wires=[self._beta(i_occ), self._beta(a_virt)])

        # On-site U: diagonal Z phases (tied by even/odd if enabled)
        if self.n_eta > 0:
            sl = self.param_slices["onsite_eta"]
            for p in range(self.n_spatial):
                if self.irrep_tying:
                    eta = params[sl.start + (p % 2)]
                else:
                    eta = params[sl.start + p]
                qml.RZ(phi=eta, wires=self._alpha(p))
                qml.RZ(phi=eta, wires=self._beta(p))

        # Jastrow L1: sparse ZZ couplings across dyadic chords + ring
        if self.n_j1 > 0:
            sl = self.param_slices["jastrow_L1"]
            for idx, (p, q) in enumerate(self.jastrow_edges):
                phi_j = params[sl.start + idx]
                qml.IsingZZ(phi=phi_j, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=phi_j, wires=[self._beta(p), self._beta(q)])

        # Tail layers (l=2..L): AXY (ring XY), Pair ring, Jastrow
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
                    wires4 = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
                    qml.DoubleExcitation(phi=phi_l, wires=wires4)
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
        # unique with p<q
        uniq: List[Tuple[int, int]] = []
        seen = set()
        for (p, q) in edges:
            a, b = (p, q) if p < q else (q, p)
            if (a, b) not in seen:
                uniq.append((a, b))
                seen.add((a, b))
        # for ring and n>=3, count is n; for n=2, it is 1
        return uniq

    @staticmethod
    def _make_jastrow_edges(n: int, ring_edges: List[Tuple[int, int]], D_max: int) -> List[Tuple[int, int]]:
        edges_set = set((min(p, q), max(p, q)) for (p, q) in ring_edges)
        if n <= 1:
            return list(edges_set)
        # dyadic chord distances 2^k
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
                pairs.append((i, n_occ + a))
            bins.append(pairs)
        return bins
