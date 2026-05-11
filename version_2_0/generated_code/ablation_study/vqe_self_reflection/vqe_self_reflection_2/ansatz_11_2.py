from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFKick_StarJ_T8_ABPlaquettes_PairForest_Refined(BaseVQEAnsatz):
    """HF-Kick + per-Occupied Star-J Preamble, then Trial-8 Core with A/B Independent Plaquettes and Pair-Forest (refined).

    Structure (per layer after preamble):
      backbone (3-cycle singles) → pair-doubles → A/B independent square plaquettes → Star-J → sparse mixer → pair-forest.

    Hyperparameters are sized automatically from the Hamiltonian via allowed getters. Defaults target good accuracy while
    keeping O(N) trainables per layer and device-layout independence.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        layers: number of repeating layers; default 4
        top_k_max: per-occupied Star-J: max virtual neighbors per occupied (default 2)
        mixer_density: fraction of occ-vir edges used by sparse mixer per layer in [0,1] (default 0.5)
        include_pair_forest: include pair-forest DoubleExcitation bridges (default True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = 4,
        top_k_max: int = 2,
        mixer_density: float = 0.5,
        include_pair_forest: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # strictly use allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        ne_active = int(self.hamiltonian.get_active_electrons())
        ne_total = int(self.hamiltonian.get_electrons())
        self.n_elec: int = ne_active if (0 < ne_active <= self.n_qubits) else min(ne_total, self.n_qubits)

        # hyperparameters
        self.layers: int = int(max(1, layers if layers is not None else 4))
        self.top_k_max: int = max(1, int(top_k_max))
        self.mixer_density: float = float(max(0.05, min(1.0, mixer_density)))
        self.include_pair_forest: bool = bool(include_pair_forest)

        # partition wires into occupied and virtual segments (HalfUp ordering)
        self.occ_qubits: List[int] = list(range(self.n_elec))
        self.virt_qubits: List[int] = list(range(self.n_elec, self.n_qubits))

        # make spin-pair lists by adjacency, filtered into occ/virt
        all_pairs: List[Tuple[int, int]] = [(w, w + 1) for w in range(0, self.n_qubits - 1, 2)]
        self.occ_pairs: List[Tuple[int, int]] = [p for p in all_pairs if p[0] in self.occ_qubits and p[1] in self.occ_qubits]
        self.virt_pairs: List[Tuple[int, int]] = [p for p in all_pairs if p[0] in self.virt_qubits and p[1] in self.virt_qubits]

        # 3-cycle backbone matchings (occupied→virtual)
        self.backbone_cycles: List[List[Tuple[int, int]]] = self._build_backbone_cycles()

        # Pair-doubles base edges
        self.pair_doubles_edges: List[Tuple[int, int, int, int]] = self._build_pair_doubles_edges()

        # A/B independent square plaquettes
        self.plaquettes_A: List[Tuple[int, int, int, int]] = self._build_plaquettes(set_type="A")
        self.plaquettes_B: List[Tuple[int, int, int, int]] = self._build_plaquettes(set_type="B")

        # Star-J neighborhood per occupied (Top-k selection heuristic)
        self.starJ_map: Dict[int, List[int]] = self._build_starJ()

        # Sparse mixer edge base pool (lexicographic subset according to density)
        self.mixer_edges_base: List[Tuple[int, int]] = self._build_mixer_edges_base()

        # Pair-forest bridges (sparse cross-pair redistribution)
        self.pair_forest_edges: List[Tuple[int, int, int, int]] = self._build_pair_forest_edges()

        # Precompute per-layer alternations
        self.layer_backbone: List[List[Tuple[int, int]]] = []
        self.layer_plaquettes: List[List[Tuple[int, int, int, int]]] = []
        self.layer_mixer_edges: List[List[Tuple[int, int]]] = []
        for l in range(self.layers):
            self.layer_backbone.append(self.backbone_cycles[l % 3])
            use_A = ((l + 1) % 2 == 1)  # A on odd (1-indexed)
            self.layer_plaquettes.append(self.plaquettes_A if use_A else self.plaquettes_B)
            # rotate mixer edges deterministically per layer
            if len(self.mixer_edges_base) > 0:
                shift = (l * max(1, len(self.mixer_edges_base) // max(1, self.layers))) % len(self.mixer_edges_base)
                edges = self.mixer_edges_base[shift:] + self.mixer_edges_base[:shift]
            else:
                edges = []
            self.layer_mixer_edges.append(edges)

        # count parameters exactly as used in circuit()
        self.n_params = self._count_total_params()

    # -------------------------------
    # Build helpers
    # -------------------------------
    def _build_backbone_cycles(self) -> List[List[Tuple[int, int]]]:
        matchings: List[List[Tuple[int, int]]] = []
        nv = len(self.virt_qubits)
        no = len(self.occ_qubits)
        n = min(no, nv)
        for off in [0, 1, 2]:
            pairs: List[Tuple[int, int]] = []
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
        else:  # B
            for k in range(m):
                i, j = self.occ_pairs[k]
                a, b = self.virt_pairs[(m - 1 - k)]
                pairs.append((i, j, a, b))
        return pairs

    def _build_starJ(self) -> Dict[int, List[int]]:
        star: Dict[int, List[int]] = {}
        nv = len(self.virt_qubits)
        if nv == 0:
            return {i: [] for i in self.occ_qubits}
        kmax = min(self.top_k_max, nv)
        for idx, i in enumerate(self.occ_qubits):
            start = (idx * 1) % nv
            conn = [self.virt_qubits[(start + t) % nv] for t in range(kmax)]
            star[i] = conn
        return star

    def _build_mixer_edges_base(self) -> List[Tuple[int, int]]:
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
            i, j = self.occ_pairs[k]
            a, b = self.virt_pairs[(k + 1) % m]
            edges.append((i, j, a, b))
        return edges

    def _count_total_params(self) -> int:
        count = 0
        # preamble: HF-kick + Star-J pre layer
        count += len(self.occ_qubits)  # HF-kick RY per occupied
        if len(self.virt_qubits) > 0:
            count += len(self.occ_qubits)  # Star-J per occupied (shared across its neighbors)

        # core layers
        for l in range(self.layers):
            # backbone singles
            count += len(self.layer_backbone[l])
            # pair-doubles
            count += len(self.pair_doubles_edges)
            # A/B plaquettes: 3 params each (eta, zeta, chi)
            count += 3 * len(self.layer_plaquettes[l])
            # Star-J per layer
            if len(self.virt_qubits) > 0:
                count += len(self.occ_qubits)
            # sparse mixer
            count += len(self.layer_mixer_edges[l])
            # pair-forest
            if self.include_pair_forest:
                count += len(self.pair_forest_edges)
        return count

    # -------------------------------
    # Circuit definition
    # -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,)
        """
        p = 0

        # Prepare HF reference |1...1 0...0>: set first n_elec to 1
        for w in self.occ_qubits:
            qml.PauliX(wires=w)

        # Preamble: HF-kick (break HF stationarity)
        for w in self.occ_qubits:
            qml.RY(phi=params[p], wires=w)
            p += 1

        # Preamble: per-occupied Star-J (density-assisted ZZ to selected virtuals)
        if len(self.virt_qubits) > 0:
            for i in self.occ_qubits:
                z0 = params[p]
                p += 1
                neigh = self.starJ_map.get(i, [])
                if len(neigh) > 0:
                    scale = 1.0 / len(neigh)
                    for a in neigh:
                        qml.IsingZZ(phi=z0 * scale, wires=[i, a])

        # Core layers
        for l in range(self.layers):
            # backbone (3-cycle) singles
            for (i, a) in self.layer_backbone[l]:
                qml.SingleExcitation(phi=params[p], wires=[i, a])
                p += 1

            # pair-doubles
            for (i, j, a, b) in self.pair_doubles_edges:
                qml.DoubleExcitation(phi=params[p], wires=[i, j, a, b])
                p += 1

            # A/B independent square plaquettes
            for (i, j, a, b) in self.layer_plaquettes[l]:
                # shared XY on parallel legs
                eta = params[p]
                p += 1
                qml.IsingXY(phi=eta, wires=[i, a])
                qml.IsingXY(phi=eta, wires=[j, b])
                # content phase with opposite signs between occ and virt pairs
                zeta = params[p]
                p += 1
                qml.IsingZZ(phi=zeta, wires=[i, j])
                qml.IsingZZ(phi=-zeta, wires=[a, b])
                # cross XY on diagonals
                chi = params[p]
                p += 1
                qml.IsingXY(phi=chi, wires=[i, b])
                qml.IsingXY(phi=chi, wires=[j, a])

            # Star-J per layer (shared per occupied)
            if len(self.virt_qubits) > 0:
                for i in self.occ_qubits:
                    zL = params[p]
                    p += 1
                    neigh = self.starJ_map.get(i, [])
                    if len(neigh) > 0:
                        scale = 1.0 / len(neigh)
                        for a in neigh:
                            qml.IsingZZ(phi=zL * scale, wires=[i, a])

            # sparse mixer
            for (i, a) in self.layer_mixer_edges[l]:
                qml.SingleExcitation(phi=params[p], wires=[i, a])
                p += 1

            # pair-forest bridges
            if self.include_pair_forest:
                for (i, j, a, b) in self.pair_forest_edges:
                    qml.DoubleExcitation(phi=params[p], wires=[i, j, a, b])
                    p += 1

        return
