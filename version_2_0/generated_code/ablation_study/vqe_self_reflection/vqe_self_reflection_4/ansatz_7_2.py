from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class MinimalGaussianRank2DualSandwichAnsatz(BaseVQEAnsatz):
    """Minimal-Gaussian Input + Distance-Binned Dual-Matching Sandwiches + Tied Ring-Exchange +
    Rank-2 Global Density Jastrow + Fully-Untied L1 + Alternating-Sign Trainable Stirs +
    Brickwork d=1–3 + Compact Pair-Hopping (refined v2)

    Fixed-structure, size-independent ansatz. Parameters are provided via `params` at runtime.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian wrapper (uses only allowed get_* methods)
        L: total sandwich depth including the fully-untied L1 (default: min(4, ceil(m/12)))
        brickwork_depth: number of brickwork bands d used (1..3, default auto: min(3, max(1, m//10)))
        deg_cap: degree cap for per-orbital retained edges (default: min(8, max(4, ceil(log2(m)+1))))
        use_rank2: whether to include the rank-2 global density Jastrow
        mg_phi1: minimal-Gaussian nearest-neighbor mixing angle (fixed init)
        mg_phi2: minimal-Gaussian next-nearest-neighbor mixing angle (fixed init)
        k_pair_total: number of compact pair-hopping (double-excitation) blocks (auto if None)
        use_rings: whether to include tied ring-exchange blocks
        verbosity: diagnostics level (0 silent)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        brickwork_depth: Optional[int] = None,
        deg_cap: Optional[int] = None,
        use_rank2: bool = True,
        mg_phi1: float = 0.28,
        mg_phi2: float = 0.16,
        k_pair_total: Optional[int] = None,
        use_rings: bool = True,
        verbosity: int = 0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem size and electron count
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        ne_act = self.hamiltonian.get_active_electrons()
        ne_tot = self.hamiltonian.get_electrons()
        ne = int(ne_act if (isinstance(ne_act, int) and ne_act > 0) else ne_tot)
        self.n_elec: int = max(0, min(self.n_qubits, ne))

        m = self.n_qubits
        # Defaults derived from idea
        if L is None:
            L = min(4, max(1, math.ceil(m / 12)))
        self.L: int = int(L)
        if brickwork_depth is None:
            brickwork_depth = min(3, max(1, m // 10))
        self.brickwork_depth: int = int(max(1, min(3, brickwork_depth)))
        if deg_cap is None:
            deg_cap = min(8, max(4, math.ceil(math.log2(max(2, m)) + 1)))
        self.deg_cap: int = int(deg_cap)

        self.use_rank2: bool = bool(use_rank2)
        self.mg_phi1: float = float(mg_phi1)
        self.mg_phi2: float = float(mg_phi2)
        self.use_rings: bool = bool(use_rings)
        self.verbosity: int = int(verbosity)

        # Distance-binned edge selection with degree cap (bins: d=1, d=2, d>=3)
        self.edges_bins: Dict[str, List[Tuple[int, int]]] = {"d1": [], "d2": [], "d3p": []}
        self._select_binned_edges()
        # Union for L1 fully-untied layer
        self.L1_edges: List[Tuple[int, int]] = (
            self.edges_bins["d1"] + self.edges_bins["d2"] + self.edges_bins["d3p"]
        )

        # Dual-sandwich layers count excluding the L1 block
        self.L_dual: int = max(0, self.L - 1)
        # Active bins for parameter counting
        self.active_bins: List[str] = [b for b in ("d1", "d2", "d3p") if len(self.edges_bins[b]) > 0]

        # Rank-2 vectors v^(1), v^(2)
        self.v1, self.v2 = self._default_rank2_vectors()

        # Compact pair-hopping selection: use adjacent occupied and virtual pairs
        occ_pairs = [(i, i + 1) for i in range(0, max(0, self.n_elec - 1), 2)]
        virt_pairs = [
            (self.n_elec + j, self.n_elec + j + 1) for j in range(0, max(0, m - self.n_elec - 1), 2)
        ]
        feasible = min(len(occ_pairs), len(virt_pairs))
        if k_pair_total is None:
            k_pair_total = min(max(1, m // 6), feasible) if feasible > 0 else 0
        k_pair_total = max(0, min(int(k_pair_total), feasible))
        self.pair_list: List[Tuple[Tuple[int, int], Tuple[int, int]]] = list(
            zip(occ_pairs[:k_pair_total], virt_pairs[:k_pair_total])
        )

        # Disjoint ring-exchange quads (tied parameter)
        self.ring_quads: List[Tuple[int, int, int, int]] = []
        if self.use_rings and m >= 4:
            # disjoint windows of size 4 with stride 4
            for s in range(0, m - 3, 4):
                self.ring_quads.append((s, s + 1, s + 2, s + 3))

        # Brickwork bands d = 1..brickwork_depth
        self.brick_d_list: List[int] = list(range(1, self.brickwork_depth + 1))

        # Parameter counts
        self._count_dualsand: int = self.L_dual * (3 * len(self.active_bins))  # per bin: A, lambda, B
        self._count_ring: int = 1 if len(self.ring_quads) > 0 else 0
        self._count_stirs: int = self.n_qubits  # alternating-sign per qubit
        self._count_pairs: int = len(self.pair_list)
        self._count_rank2: int = 2 if (self.use_rank2 and self.n_qubits >= 2) else 0
        self._count_brick: int = len(self.brick_d_list)  # one shared angle per band d
        self._count_L1: int = 2 * len(self.L1_edges)  # SingleExcitation + ZZ per retained edge

        self.n_params = (
            self._count_dualsand
            + self._count_ring
            + self._count_stirs
            + self._count_pairs
            + self._count_rank2
            + self._count_brick
            + self._count_L1
        )

    # ----------------------- helper construction -----------------------
    def _select_binned_edges(self) -> None:
        m = self.n_qubits
        if m <= 1:
            return
        # Greedy degree-capped selection prioritizing small distances
        deg = [0] * m
        def try_add(i: int, j: int) -> None:
            if deg[i] < self.deg_cap and deg[j] < self.deg_cap:
                if j - i == 1:
                    self.edges_bins["d1"].append((i, j))
                elif j - i == 2:
                    self.edges_bins["d2"].append((i, j))
                else:
                    self.edges_bins["d3p"].append((i, j))
                deg[i] += 1
                deg[j] += 1
        # distances in order
        for d in [1, 2]:
            for i in range(0, m - d):
                try_add(i, i + d)
        # sparse sampling for >=3
        for d in range(3, min(6, m)):
            for i in range(0, m - d, 2):
                try_add(i, i + d)

    def _default_rank2_vectors(self) -> Tuple[qml.numpy.ndarray, qml.numpy.ndarray]:
        m = self.n_qubits
        if m == 0:
            return qml.numpy.array([], dtype=float), qml.numpy.array([], dtype=float)
        v1 = qml.numpy.array([1.0 if i < self.n_elec else -1.0 for i in range(m)], dtype=float)
        v1 = v1 / (float(qml.numpy.linalg.norm(v1)) if m > 0 else 1.0)
        alt = qml.numpy.array([1.0 if (i % 2 == 0) else -1.0 for i in range(m)], dtype=float)
        # orthogonalize alt against v1
        proj = float(qml.numpy.dot(alt, v1))
        v2 = alt - proj * v1
        nrm = float(qml.numpy.linalg.norm(v2))
        if nrm > 0:
            v2 = v2 / nrm
        else:
            v2 = alt / (float(qml.numpy.linalg.norm(alt)) if m > 0 else 1.0)
        return v1, v2

    def _apply_hf_reference(self) -> None:
        for i in range(self.n_elec):
            qml.PauliX(wires=i)

    def _apply_minimal_gaussian(self) -> None:
        # Two passes of FermionicSWAP mixers with small angles
        m = self.n_qubits
        if m <= 1:
            return
        # nearest-neighbor even-odd then odd-even
        for i in range(0, m - 1, 2):
            qml.FermionicSWAP(phi=self.mg_phi1, wires=[i, i + 1])
        for i in range(1, m - 1, 2):
            qml.FermionicSWAP(phi=self.mg_phi1, wires=[i, i + 1])
        # next-nearest neighbors, sparse pattern
        for i in range(0, m - 2, 4):
            qml.FermionicSWAP(phi=self.mg_phi2, wires=[i, i + 2])

    def _matchings(self, edges: List[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # simple bipartition by parity of the left endpoint
        m1 = [(i, j) for (i, j) in edges if (i % 2 == 0)]
        m2 = [(i, j) for (i, j) in edges if (i % 2 == 1)]
        return m1, m2

    # ----------------------- circuit -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        idx = 0
        # U_ref
        self._apply_hf_reference()
        # U_G^{min}
        self._apply_minimal_gaussian()
        # U_{L1_full}: per retained edge, untied SingleExcitation and ZZ
        for (i, j) in self.L1_edges:
            qml.SingleExcitation(phi=params[idx], wires=[i, j])
            idx += 1
            qml.IsingZZ(phi=params[idx], wires=[i, j])
            idx += 1
        # U_{BW}^{(1..D)}: brickwork bands by distance d with shared angle per band
        for d in self.brick_d_list:
            if self.n_qubits <= d:
                # still consume parameter for consistency
                theta_d = params[idx]
                idx += 1
                continue
            theta_d = params[idx]
            idx += 1
            # even-start matching
            for i in range(0, self.n_qubits - d, 2):
                qml.SingleExcitation(phi=theta_d, wires=[i, i + d])
            # odd-start matching
            for i in range(1, self.n_qubits - d, 2):
                qml.SingleExcitation(phi=theta_d, wires=[i, i + d])
        # U_{rank2}
        if self.use_rank2 and self.n_qubits >= 2:
            lam1 = params[idx]
            lam2 = params[idx + 1]
            idx += 2
            # implement via pairwise ZZ rotations (global phase ignored)
            for p in range(self.n_qubits):
                for q in range(p + 1, self.n_qubits):
                    if p == q:
                        continue
                    theta1 = 4.0 * lam1 * float(self.v1[p]) * float(self.v1[q])
                    theta2 = 4.0 * lam2 * float(self.v2[p]) * float(self.v2[q])
                    tot = theta1 + theta2
                    if abs(tot) > 0.0:
                        qml.PauliRot(theta=tot, pauli_word="ZZ", wires=[p, q])
        # U_{pair}: compact pair-hopping (double excitations)
        for (occ, virt) in self.pair_list:
            qml.DoubleExcitation(phi=params[idx], wires=[occ[0], occ[1], virt[0], virt[1]])
            idx += 1
        # U_{PD}^{alt-stir}: per-qubit RZ with alternating sign
        for q in range(self.n_qubits):
            sgn = 1.0 if (q % 2 == 0) else -1.0
            qml.RZ(phi=sgn * params[idx], wires=q)
            idx += 1
        # U_{ring}(zeta): tied ring-exchange on disjoint 4-cycles
        if len(self.ring_quads) > 0:
            zeta = params[idx]
            idx += 1
            for (a, b, c, d) in self.ring_quads:
                qml.PauliRot(theta=zeta, pauli_word="XXXX", wires=[a, b, c, d])
        # Product over dual-sandwich distance-binned layers (ℓ = 2..L)
        for _ in range(self.L_dual):
            for bin_key in self.active_bins:
                edges = self.edges_bins[bin_key]
                if len(edges) == 0:
                    # still consume placeholders to keep indexing consistent
                    theta_A = params[idx]
                    lam = params[idx + 1]
                    theta_B = params[idx + 2]
                    idx += 3
                    continue
                m1, m2 = self._matchings(edges)
                theta_A = params[idx]
                idx += 1
                for (i, j) in m1:
                    qml.SingleExcitation(phi=theta_A, wires=[i, j])
                lam = params[idx]
                idx += 1
                for (i, j) in edges:
                    qml.IsingZZ(phi=lam, wires=[i, j])
                theta_B = params[idx]
                idx += 1
                for (i, j) in m2:
                    qml.SingleExcitation(phi=theta_B, wires=[i, j])
        return None
