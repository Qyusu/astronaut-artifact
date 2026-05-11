from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HK3C_AB_iSEP_PSJ_PF_pF_RefinedV2(BaseVQEAnsatz):
    """HK-3C-AB-iSEP-PSJ-PF-pF refined v2 ansatz.

    This ansatz implements the following gate order per layer (independent of qubit count):
      HF-kick → 3-cycle backbone singles → pair-doubles → A/B independent plaquettes → per-occupied Star-J →
      sparse mixer → pair-forest → pFSWAP brickwork (2 half-layers) → optional intra-space Givens (tree).

    All selections are automatically computed from the Hamiltonian's sizes. Defaults are chosen to be
    expressive yet compact; users can override with arguments.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int | None): number of repeating layers L. If None, picked heuristically in [2, 6].
        top_k_max (int): max number of virtuals connected to each occupied in Star-J.
        mixer_density (float): density of selected occupied-virtual edges in sparse mixer (0<rho<=1).
        include_tree (bool): if True, include intra-occupied and intra-virtual XY Givens layers per cycle.
        include_pair_forest (bool): if True, include pair-forest DoubleExcitation bridges.
        include_pfswap (bool): if True, include two-layer fermionic swap brickwork per layer.
        spin_tied (bool): if True, uses symmetric patterns across putative spin pairs (heuristic pairing by adjacency).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = None,
        top_k_max: int = 3,
        mixer_density: float = 0.5,
        include_tree: bool = True,
        include_pair_forest: bool = True,
        include_pfswap: bool = True,
        spin_tied: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes strictly via allowed methods
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # prefer active electrons if available/meaningful
        ne_active = int(self.hamiltonian.get_active_electrons())
        ne_total = int(self.hamiltonian.get_electrons())
        self.n_elec: int = ne_active if (0 < ne_active <= self.n_qubits) else min(ne_total, self.n_qubits)

        # hyperparameters
        self.top_k_max: int = max(1, int(top_k_max))
        self.mixer_density: float = float(max(0.05, min(1.0, mixer_density)))
        self.include_tree: bool = bool(include_tree)
        self.include_pair_forest: bool = bool(include_pair_forest)
        self.include_pfswap: bool = bool(include_pfswap)
        self.spin_tied: bool = bool(spin_tied)

        # heuristic layer count in [2,6]
        if layers is None:
            # light heuristic: more layers for larger active space
            base = 1 + (self.n_qubits / 8.0)
            L = int(max(2, min(6, round(base))))
        else:
            L = int(max(1, layers))
        self.layers: int = L

        # build static layout/sets
        (
            self.occ_qubits,
            self.virt_qubits,
            self.occ_pairs,
            self.virt_pairs,
        ) = self._build_occupations()

        # 3-cycle backbone matchings between occupied and virtual
        self.backbone_cycles: List[List[Tuple[int, int]]] = self._build_backbone_cycles()

        # Pair-doubles edges (core) and A/B plaquettes (independent square plaquettes)
        self.pair_doubles_edges: List[Tuple[int, int, int, int]] = self._build_pair_doubles_edges()
        self.plaquettes_A: List[Tuple[int, int, int, int]] = self._build_plaquettes(set_type="A")
        self.plaquettes_B: List[Tuple[int, int, int, int]] = self._build_plaquettes(set_type="B")

        # Star-J: for each occupied, connect to up to top_k_max virtuals
        self.starJ_map: Dict[int, List[int]] = self._build_starJ()

        # Sparse mixer edges base pool
        self.mixer_edges_base: List[Tuple[int, int]] = self._build_mixer_edges_base()

        # Pair-forest (bridges between pairs)
        self.pair_forest_edges: List[Tuple[int, int, int, int]] = self._build_pair_forest_edges()

        # pFSWAP brickwork bonds
        self.pfswap_even_bonds, self.pfswap_odd_bonds = self._build_pfswap_bonds()

        # Intra-space Givens (tree) neighbor pairs for occ/virt, alternating even/odd each layer
        self.occ_tree_even, self.occ_tree_odd = self._build_tree_pairs(self.occ_qubits)
        self.virt_tree_even, self.virt_tree_odd = self._build_tree_pairs(self.virt_qubits)

        # Precompute per-layer selections for pieces that alternate
        self.layer_backbone: List[List[Tuple[int, int]]] = []
        self.layer_plaquettes: List[List[Tuple[int, int, int, int]]] = []
        self.layer_mixer_edges: List[List[Tuple[int, int]]] = []
        self.layer_occ_tree: List[List[Tuple[int, int]]] = []
        self.layer_virt_tree: List[List[Tuple[int, int]]] = []

        for l in range(self.layers):
            cyc = l % 3
            self.layer_backbone.append(self.backbone_cycles[cyc])

            # A on odd (1-indexed), B on even
            use_A = ((l + 1) % 2 == 1)
            self.layer_plaquettes.append(self.plaquettes_A if use_A else self.plaquettes_B)

            # rotate mixer edges base deterministically
            if len(self.mixer_edges_base) > 0:
                shift = (l * max(1, len(self.mixer_edges_base) // max(1, self.layers))) % len(
                    self.mixer_edges_base
                )
                edges = self.mixer_edges_base[shift:] + self.mixer_edges_base[:shift]
            else:
                edges = []
            self.layer_mixer_edges.append(edges)

            # alternate even/odd intra-space networks
            occ_pairs_l = self.occ_tree_even if (l % 2 == 0) else self.occ_tree_odd
            virt_pairs_l = self.virt_tree_even if (l % 2 == 0) else self.virt_tree_odd
            self.layer_occ_tree.append(occ_pairs_l)
            self.layer_virt_tree.append(virt_pairs_l)

        # Count parameters
        self.n_params = self._count_total_params()

    # -------------------------------
    # Build helpers
    # -------------------------------
    def _build_occupations(self) -> Tuple[List[int], List[int], List[Tuple[int, int]], List[Tuple[int, int]]]:
        occ = list(range(self.n_elec))
        virt = list(range(self.n_elec, self.n_qubits))

        # heuristic spin pairs: consecutive qubits
        pairs: List[Tuple[int, int]] = []
        for k in range(0, self.n_qubits - 1, 2):
            pairs.append((k, k + 1))

        occ_pairs = [(i, j) for (i, j) in pairs if (i in occ and j in occ)]
        virt_pairs = [(a, b) for (a, b) in pairs if (a in virt and b in virt)]
        return occ, virt, occ_pairs, virt_pairs

    def _build_backbone_cycles(self) -> List[List[Tuple[int, int]]]:
        # map k-th occupied to (k+offset)-th virtual (cyclic) to form 3 disjoint matchings
        matchings: List[List[Tuple[int, int]]] = []
        nv = len(self.virt_qubits)
        no = len(self.occ_qubits)
        n = min(no, nv)
        for off in [0, 1, 2]:
            pairs = []
            if n > 0 and nv > 0:
                for k in range(n):
                    i = self.occ_qubits[k]
                    a = self.virt_qubits[(k + off) % nv]
                    pairs.append((i, a))
            matchings.append(pairs)
        return matchings

    def _build_pair_doubles_edges(self) -> List[Tuple[int, int, int, int]]:
        m = min(len(self.occ_pairs), len(self.virt_pairs))
        edges: List[Tuple[int, int, int, int]] = []
        for k in range(m):
            i, j = self.occ_pairs[k]
            a, b = self.virt_pairs[k]
            edges.append((i, j, a, b))
        return edges

    def _build_plaquettes(self, set_type: str) -> List[Tuple[int, int, int, int]]:
        m = min(len(self.occ_pairs), len(self.virt_pairs))
        if m == 0:
            return []
        pairs: List[Tuple[int, int, int, int]] = []
        if set_type == "A":
            for k in range(m):
                i, j = self.occ_pairs[k]
                a, b = self.virt_pairs[k]
                pairs.append((i, j, a, b))
        else:  # "B"
            for k in range(m):
                i, j = self.occ_pairs[k]
                a, b = self.virt_pairs[m - 1 - k]
                pairs.append((i, j, a, b))
        return pairs

    def _build_starJ(self) -> Dict[int, List[int]]:
        star: Dict[int, List[int]] = {}
        nv = len(self.virt_qubits)
        if nv == 0:
            return {i: [] for i in self.occ_qubits}
        kmax = min(self.top_k_max, nv)
        for idx, i in enumerate(self.occ_qubits):
            # deterministically rotate which virtuals each occupied connects to
            start = (idx * 1) % nv
            conn = [self.virt_qubits[(start + t) % nv] for t in range(kmax)]
            star[i] = conn
        return star

    def _build_mixer_edges_base(self) -> List[Tuple[int, int]]:
        # lexicographic pool
        pool: List[Tuple[int, int]] = []
        for i in self.occ_qubits:
            for a in self.virt_qubits:
                pool.append((i, a))
        if not pool:
            return []
        target = int(round(self.mixer_density * len(pool)))
        target = max(0, min(len(pool), target))
        return pool[:target]

    def _build_pair_forest_edges(self) -> List[Tuple[int, int, int, int]]:
        m = min(len(self.occ_pairs), len(self.virt_pairs))
        edges: List[Tuple[int, int, int, int]] = []
        if m == 0:
            return edges
        for k in range(m):
            # bridge occ_pair[k] to virt_pair[(k+1)%m] for a sparse forest structure
            i, j = self.occ_pairs[k]
            a, b = self.virt_pairs[(k + 1) % m]
            edges.append((i, j, a, b))
        return edges

    def _build_pfswap_bonds(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even = [(w, w + 1) for w in range(0, self.n_qubits - 1, 2)]
        odd = [(w, w + 1) for w in range(1, self.n_qubits - 1, 2)]
        return even, odd

    def _build_tree_pairs(self, wires: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        if len(wires) < 2:
            return [], []
        # even neighbor pairs
        even_pairs = []
        for k in range(0, len(wires) - 1, 2):
            even_pairs.append((wires[k], wires[k + 1]))
        # odd neighbor pairs
        odd_pairs = []
        for k in range(1, len(wires) - 1, 2):
            odd_pairs.append((wires[k], wires[k + 1]))
        return even_pairs, odd_pairs

    def _count_total_params(self) -> int:
        count = 0
        # HF-kick: 1 per occupied qubit
        count += len(self.occ_qubits)

        for l in range(self.layers):
            # backbone singles
            count += len(self.layer_backbone[l])
            # pair-doubles
            count += len(self.pair_doubles_edges)
            # A/B plaquettes: 3 params per plaquette (eta, zeta, chi)
            count += 3 * len(self.layer_plaquettes[l])
            # Star-J: one parameter per occupied site, shared across its star edges
            if len(self.virt_qubits) > 0:
                count += len(self.occ_qubits)
            # sparse mixer: one per selected edge
            count += len(self.layer_mixer_edges[l])
            # pair-forest bridges
            if self.include_pair_forest:
                count += len(self.pair_forest_edges)
            # pFSWAP bonds (two half-layers)
            if self.include_pfswap:
                count += len(self.pfswap_even_bonds) + len(self.pfswap_odd_bonds)
            # intra-space Givens (tree) for occ and virt
            if self.include_tree:
                count += len(self.layer_occ_tree[l]) + len(self.layer_virt_tree[l])
        return count

    # -------------------------------
    # Circuit definition
    # -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK-3C-AB-iSEP-PSJ-PF-pF refined v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        p = 0

        # Prepare HF reference |1...1 0...0>, first n_elec qubits occupied
        for w in self.occ_qubits:
            qml.PauliX(wires=w)

        # HF-kick: small RY on each occupied to break stationarity
        for w in self.occ_qubits:
            qml.RY(phi=params[p], wires=w)
            p += 1

        # Repeat layers
        for l in range(self.layers):
            # 3-cycle backbone: particle-conserving single excitations
            for (i, a) in self.layer_backbone[l]:
                qml.SingleExcitation(phi=params[p], wires=[i, a])
                p += 1

            # Pair-doubles (seniority-0 dominant channels)
            for (i, j, a, b) in self.pair_doubles_edges:
                qml.DoubleExcitation(phi=params[p], wires=[i, j, a, b])
                p += 1

            # A/B Independent Square-Plaquettes
            for (i, j, a, b) in self.layer_plaquettes[l]:
                # shared XY angle eta on (i,a) and (j,b)
                eta = params[p]
                p += 1
                qml.IsingXY(phi=eta, wires=[i, a])
                qml.IsingXY(phi=eta, wires=[j, b])
                # content phase: +zeta on (i,j), -zeta on (a,b)
                zeta = params[p]
                p += 1
                qml.IsingZZ(phi=zeta, wires=[i, j])
                qml.IsingZZ(phi=-zeta, wires=[a, b])
                # cross XY with chi on (i,b) and (j,a)
                chi = params[p]
                p += 1
                qml.IsingXY(phi=chi, wires=[i, b])
                qml.IsingXY(phi=chi, wires=[j, a])

            # per-Occupied Star-J: ZZ to selected virtuals using one shared angle per occupied
            if len(self.virt_qubits) > 0:
                for i in self.occ_qubits:
                    zi = params[p]
                    p += 1
                    neigh = self.starJ_map.get(i, [])
                    scale = 1.0 / max(1, len(neigh))
                    for a in neigh:
                        qml.IsingZZ(phi=zi * scale, wires=[i, a])

            # Sparse mixer on selected edges
            for (i, a) in self.layer_mixer_edges[l]:
                qml.SingleExcitation(phi=params[p], wires=[i, a])
                p += 1

            # Pair-forest bridges (Givens-like redistribution in pair subspace)
            if self.include_pair_forest:
                for (i, j, a, b) in self.pair_forest_edges:
                    qml.DoubleExcitation(phi=params[p], wires=[i, j, a, b])
                    p += 1

            # pFSWAP brickwork (two half-layers)
            if self.include_pfswap:
                for (u, v) in self.pfswap_even_bonds:
                    qml.FermionicSWAP(phi=params[p], wires=[u, v])
                    p += 1
                for (u, v) in self.pfswap_odd_bonds:
                    qml.FermionicSWAP(phi=params[p], wires=[u, v])
                    p += 1

            # Optional intra-space Givens (tree) for occ and virt spaces
            if self.include_tree:
                for (u, v) in self.layer_occ_tree[l]:
                    qml.IsingXY(phi=params[p], wires=[u, v])
                    p += 1
                for (u, v) in self.layer_virt_tree[l]:
                    qml.IsingXY(phi=params[p], wires=[u, v])
                    p += 1

        # end of circuit
        return
