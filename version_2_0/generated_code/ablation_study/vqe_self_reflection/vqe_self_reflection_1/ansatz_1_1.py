from typing import List, Tuple, Dict, Set, Optional, cast
import math
import itertools

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SBJS2PE(BaseVQEAnsatz):
    """Spin-scalar Jastrow + S^2-preserving exchanges with second-order BCH sandwich (SBJ-S2-PE).

    Deterministic, non-adaptive ansatz with:
      - Spin-scalar Jastrow layer built from distances between spatial orbitals
      - Mixer layer with selected single-spin O<->V exchanges and paired (seniority-zero) exchanges
      - Second-order BCH-style block composition: U_mix(φ/2) U_JZ(γ/2) U_mix(-φ) U_JZ(γ/2) U_mix(φ/2)

    Selection rules are deterministic heuristics based on orbital distances and occupancy only
    (stand-in for offline HC/MP2/MI scoring). Works for any number of qubits.

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only allowed getters used)
        B (Optional[int], default=None): number of BCH blocks; if None and B_auto=True, set automatically
        B_auto (bool, default=True): if True and B is None, select B via heuristic thresholds (defaults to 2)
        k_edge (int, default=3): max number of virtual partners per occupied spatial orbital for single-spin exchanges
        c_pair (float, default=1.5): factor to determine number of paired OV exchanges, P = min(ceil(c_pair*|O|), |V|)
        distances (Optional[List[int]], default=None): explicit distance set D between spatial orbitals; if None, choose [1,2] if possible
        include_hf_sublayer (bool, default=False): optional HF-like one-body exponential sublayer inside mixer (disabled by default)
        k_comm (int, default=0): number of optional commutator exponentials inside mixer (disabled by default)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: Optional[int] = None,
        B_auto: bool = True,
        k_edge: int = 3,
        c_pair: float = 1.5,
        distances: Optional[List[int]] = None,
        include_hf_sublayer: bool = False,
        k_comm: int = 0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes (use only allowed getter methods)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Prefer active counts when available, otherwise fall back to global counts
        try:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
            if n_spin_orb is None or n_spin_orb == 0:
                n_spin_orb = self.hamiltonian.get_spin_orbitals()
        except Exception:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb == 0:
            n_spin_orb = self.n_qubits
        self.n_spin_orb: int = int(n_spin_orb)
        self.n_spatial_orb: int = max(0, self.n_spin_orb // 2)

        try:
            nelec = self.hamiltonian.get_active_electrons()
            if nelec is None or nelec == 0:
                nelec = self.hamiltonian.get_electrons()
        except Exception:
            nelec = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(min(max(0, nelec), self.n_qubits))

        # Occupied/virtual partition (closed-shell default)
        self.n_occ_spatial: int = max(0, min(self.n_spatial_orb, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial_orb - self.n_occ_spatial)

        # Distance set D
        if distances is None:
            if self.n_spatial_orb <= 1:
                self.D: List[int] = []
            elif self.n_spatial_orb == 2:
                self.D = [1]
            else:
                self.D = [1, 2]
        else:
            # Sanitize and cap distances to valid range
            self.D = sorted(list({d for d in distances if 1 <= d < self.n_spatial_orb}))
        self.num_distances: int = len(self.D)

        # Build deterministic OV selections
        self.single_edges: List[Tuple[int, int]] = self._build_single_spin_edges(k_edge)
        self.paired_edges: List[Tuple[int, int]] = self._build_paired_edges(c_pair)

        # Precompute greedy matchings (edge colorings) for parallel groups
        self.single_matchings: List[List[int]] = self._edge_color_matchings(self.single_edges)
        self.paired_matchings: List[List[int]] = self._paired_edge_color_matchings(self.paired_edges)

        # Optional sublayers (kept disabled by default as we don't compute HC scores here)
        self.include_hf_sublayer: bool = bool(include_hf_sublayer)
        self.k_comm: int = int(max(0, k_comm))

        # Automatic B selection heuristic (fallback to 2)
        if B is not None:
            self.B: int = int(max(1, B))
        else:
            if B_auto:
                # Simple heuristic proxy: near-equilibrium default
                # s_bar thresholds (not computed here) -> default B=2
                self.B = 2
            else:
                self.B = 2

        # Parameter accounting per block
        self.num_single_edges: int = len(self.single_edges)
        self.num_pair_edges: int = len(self.paired_edges)

        # Optional layers would add parameters; here kept zero unless enabled
        opt_hf_params = 1 if self.include_hf_sublayer else 0
        opt_comm_params = self.k_comm

        self.params_per_block: int = (
            self.num_distances  # Jastrow gamma_d
            + self.num_single_edges  # single-spin exchange thetas
            + self.num_pair_edges  # paired exchange thetas (double excitation)
            + opt_hf_params
            + opt_comm_params
        )

        self.n_params: int = self.B * self.params_per_block

    def _spin_wires(self, p: int) -> Tuple[int, int]:
        """Return (alpha, beta) wires for spatial orbital p under interleaved ordering."""
        return 2 * p, 2 * p + 1

    def _build_single_spin_edges(self, k_edge: int) -> List[Tuple[int, int]]:
        """Deterministic selection of single-spin O<->V edges by shortest spatial distance.
        Returns a list of (wire_i, wire_a) for SingleExcitation.
        """
        edges: List[Tuple[int, int]] = []
        if self.n_spatial_orb == 0 or self.n_virt_spatial == 0 or self.n_occ_spatial == 0:
            return edges

        k_edge = max(0, int(k_edge))
        occ_list = list(range(self.n_occ_spatial))
        virt_list = list(range(self.n_occ_spatial, self.n_spatial_orb))

        for i in occ_list:
            # Rank virtuals by |a - i|
            ranked_vs = sorted(virt_list, key=lambda a: abs(a - i))[: k_edge or None]
            for a in ranked_vs:
                ia_alpha, ia_beta = self._spin_wires(i)
                aa_alpha, aa_beta = self._spin_wires(a)
                # Single-spin exchanges for both spins (independent parameters)
                edges.append((ia_alpha, aa_alpha))
                edges.append((ia_beta, aa_beta))
        return edges

    def _build_paired_edges(self, c_pair: float) -> List[Tuple[int, int]]:
        """Deterministic selection of paired OV edges by shortest distance across all i in O and a in V.
        Returns list of (i_spatial, a_spatial) to be used with DoubleExcitation.
        """
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial_orb == 0 or self.n_virt_spatial == 0 or self.n_occ_spatial == 0:
            return pairs

        O = list(range(self.n_occ_spatial))
        V = list(range(self.n_occ_spatial, self.n_spatial_orb))
        candidate = sorted(((abs(a - i), i, a) for i in O for a in V), key=lambda x: (x[0], x[1], x[2]))

        P = min(int(math.ceil(max(0.0, float(c_pair)) * len(O))), len(V))
        P = max(0, P)
        selected: List[Tuple[int, int]] = []
        used: Set[Tuple[int, int]] = set()
        for _, i, a in candidate:
            if (i, a) in used:
                continue
            selected.append((i, a))
            used.add((i, a))
            if len(selected) >= P:
                break
        pairs = selected
        return pairs

    def _edge_color_matchings(self, edges: List[Tuple[int, int]]) -> List[List[int]]:
        """Greedy edge coloring: partition edges (two-wire) into matchings with no shared wire.
        Returns a list of matchings; each matching is a list of edge indices.
        """
        matchings: List[List[int]] = []
        for idx, (u, v) in enumerate(edges):
            placed = False
            for m in matchings:
                occupied: Set[int] = set()
                for eidx in m:
                    a, b = edges[eidx]
                    occupied.add(a)
                    occupied.add(b)
                if (u not in occupied) and (v not in occupied):
                    m.append(idx)
                    placed = True
                    break
            if not placed:
                matchings.append([idx])
        return matchings

    def _paired_edge_color_matchings(self, pairs: List[Tuple[int, int]]) -> List[List[int]]:
        """Greedy edge coloring for paired edges; each edge uses four wires {iα,iβ,aα,aβ}."""
        matchings: List[List[int]] = []
        for idx, (i, a) in enumerate(pairs):
            i_alpha, i_beta = self._spin_wires(i)
            a_alpha, a_beta = self._spin_wires(a)
            wires_set = {i_alpha, i_beta, a_alpha, a_beta}
            placed = False
            for m in matchings:
                occupied: Set[int] = set()
                for eidx in m:
                    ii, aa = pairs[eidx]
                    ia, ib = self._spin_wires(ii)
                    aa_a, aa_b = self._spin_wires(aa)
                    occupied.update([ia, ib, aa_a, aa_b])
                if wires_set.isdisjoint(occupied):
                    m.append(idx)
                    placed = True
                    break
            if not placed:
                matchings.append([idx])
        return matchings

    def _apply_jastrow_layer(self, gammas: qml.numpy.ndarray, scale: float) -> None:
        """Apply spin-scalar Jastrow U_JZ with parameters per distance in D.
        Implements e^{-i gamma_d n_p n_q} as commuting products over spin pairs.
        """
        if self.num_distances == 0 or self.n_spatial_orb <= 1:
            return
        # For each distance value
        for d_idx, d in enumerate(self.D):
            gamma_d = scale * gammas[d_idx]
            if gamma_d == 0:
                continue
            # For all spatial pairs with |p - q| = d
            for p in range(self.n_spatial_orb - d):
                q = p + d
                pa, pb = self._spin_wires(p)
                qa, qb = self._spin_wires(q)
                # four spin combinations
                for i in (pa, pb):
                    for j in (qa, qb):
                        # e^{-i gamma/4 ZZ} * local Z phases e^{+i gamma/4 Z} on each qubit
                        # Implement via RZ(phi=-gamma/2) and IsingZZ(phi=gamma/2)
                        qml.RZ(phi=-gamma_d / 2.0, wires=i)
                        qml.RZ(phi=-gamma_d / 2.0, wires=j)
                        qml.IsingZZ(phi=gamma_d / 2.0, wires=[i, j])

    def _apply_mixer_layer(
        self,
        theta_single: qml.numpy.ndarray,
        theta_pair: qml.numpy.ndarray,
        scale: float,
    ) -> None:
        """Apply mixer U_mix composed of single-spin exchanges and paired exchanges.
        Single-spin channel uses qml.SingleExcitation; paired channel uses qml.DoubleExcitation.
        """
        # Single-spin channel in matchings
        if self.num_single_edges > 0:
            for matching in self.single_matchings:
                for eidx in matching:
                    w1, w2 = self.single_edges[eidx]
                    angle = scale * theta_single[eidx]
                    if angle != 0:
                        qml.SingleExcitation(phi=angle, wires=[w1, w2])
        # Paired channel in matchings
        if self.num_pair_edges > 0:
            for matching in self.paired_matchings:
                for pidx in matching:
                    i, a = self.paired_edges[pidx]
                    ia, ib = self._spin_wires(i)
                    aa, ab = self._spin_wires(a)
                    angle = scale * theta_pair[pidx]
                    if angle != 0:
                        # Seniority-zero pair mover
                        qml.DoubleExcitation(phi=angle, wires=[ia, ib, aa, ab])
        # Optional HF/commutator sublayers (disabled by default)
        # Placeholders to keep parameter layout consistent if enabled in future

    def _apply_bch_block(self, block_params: qml.numpy.ndarray) -> None:
        """Apply one BCH block with parameter layout [gammas | single_thetas | pair_thetas | (optional...)]"""
        idx = 0
        # Jastrow parameters
        gammas = block_params[idx : idx + self.num_distances]
        idx += self.num_distances
        # Mixer parameters
        theta_single = block_params[idx : idx + self.num_single_edges]
        idx += self.num_single_edges
        theta_pair = block_params[idx : idx + self.num_pair_edges]
        idx += self.num_pair_edges
        # Optional layers (not used but advance index if ever enabled)
        if self.include_hf_sublayer:
            # η
            _ = block_params[idx]
            idx += 1
        if self.k_comm > 0:
            _ = block_params[idx : idx + self.k_comm]
            idx += self.k_comm

        # Second-order BCH composition
        self._apply_mixer_layer(theta_single=theta_single, theta_pair=theta_pair, scale=0.5)
        self._apply_jastrow_layer(gammas=gammas, scale=0.5)
        self._apply_mixer_layer(theta_single=theta_single, theta_pair=theta_pair, scale=-1.0)
        self._apply_jastrow_layer(gammas=gammas, scale=0.5)
        self._apply_mixer_layer(theta_single=theta_single, theta_pair=theta_pair, scale=0.5)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SBJ-S2-PE ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened trainable parameters of shape (n_params,).
                Layout per block: [γ_d for d in D | θ_single for each single edge | ϑ_pair for each paired edge]
        """
        # HF reference state |HF>
        hf_state = [1 if i < self.n_electrons else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=hf_state, wires=list(range(self.n_qubits)))

        if self.params_per_block == 0 or self.B == 0:
            return

        # Apply B blocks
        offset = 0
        for _ in range(self.B):
            block_slice = params[offset : offset + self.params_per_block]
            self._apply_bch_block(block_params=block_slice)
            offset += self.params_per_block
