from typing import List, Tuple, Dict, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVkHybridEchoSXCompactAnsatz(BaseVQEAnsatz):
    """OV-kHybrid+Echo-SX-Compact ansatz.

    Number- and Sz-conserving, independent of qubit count. Implements the compact
    pipeline: FLO + two seeds + XY(1) + distance-binned spin-exchange + XY(2) +
    clustered k-hybrid with k-pair echo + single-angle inter-cluster pair-hopping +
    NN-XY booster + (optional) chain-aware tails + late pair hopping.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bravyi_kitaev",
        delta_flo: int = 3,
        delta_main: int = 3,
        delta_sx: int = 2,
        delta_pair: int = 1,
        max_clusters: int = 3,
        enable_xc_pair: bool = True,
        enable_tails: bool = False,
        enable_tail_d2: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Determine register size using only allowed getters
        n_qubits = self.hamiltonian.get_active_spin_orbitals()
        if n_qubits is None or n_qubits <= 0:
            n_qubits = self.hamiltonian.get_spin_orbitals()
        if n_qubits is None or n_qubits <= 0:
            n_qubits = self.hamiltonian.get_n_qubits()
        self.n_qubits: int = int(n_qubits)
        self.M: int = max(0, self.n_qubits // 2)  # number of spatial orbitals

        # Electrons
        ne = self.hamiltonian.get_active_electrons()
        if ne is None or ne <= 0:
            ne = self.hamiltonian.get_electrons()
        if ne is None:
            ne = min(self.n_qubits, 2 * max(1, self.M // 2))
        self.nelec: int = int(min(max(ne, 0), self.n_qubits))
        self.nalpha: int = self.nelec // 2
        self.nbeta: int = self.nelec - self.nalpha
        self.n_occ_spatial: int = min(self.M, self.nalpha)

        # Hyperparameters
        self.mapping: str = mapping
        self.delta_flo: int = max(1, int(delta_flo))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_sx: int = max(1, int(delta_sx))
        self.delta_pair: int = max(1, int(delta_pair))
        self.max_clusters: int = max(1, int(max_clusters))
        self.enable_xc_pair: bool = bool(enable_xc_pair)
        self.enable_tails: bool = bool(enable_tails)
        self.enable_tail_d2: bool = bool(enable_tail_d2)

        # Build screened graphs, bins, clusters, and connectors
        self._build_topology()

        # Parameter bookkeeping
        self.param_slices: Dict[str, slice] = {}
        n_params = 0

        # 1) FLO: per (i->a) edge
        self.flo_pairs: List[Tuple[int, int]] = self._build_flo_pairs()
        self.param_slices["flo"] = slice(n_params, n_params + len(self.flo_pairs))
        n_params += len(self.flo_pairs)

        # 2) seed A (global) and 3) seed B (global)
        self.seedA_pairs, self.seedB_pairs = self._build_seed_matchings()
        self.param_slices["seedA"] = slice(n_params, n_params + 1)
        n_params += 1
        self.param_slices["seedB"] = slice(n_params, n_params + 1)
        n_params += 1

        # 4) XY(1): per O* edge
        self.param_slices["xy1"] = slice(n_params, n_params + len(self.O_edges))
        n_params += len(self.O_edges)

        # 5) SX micro-layer: distance-binned (few bins)
        self.param_slices["sx"] = slice(n_params, n_params + len(self.sx_bins))
        n_params += len(self.sx_bins)

        # 6) XY(2): per O* edge
        self.param_slices["xy2"] = slice(n_params, n_params + len(self.O_edges))
        n_params += len(self.O_edges)

        # 7) k-Hybrid+Echo: shared |k| angles and small/boundary circulants
        self.param_slices["kappa"] = slice(n_params, n_params + len(self.k_distances))
        n_params += len(self.k_distances)
        self.param_slices["eta_k"] = slice(n_params, n_params + len(self.k_distances))
        n_params += len(self.k_distances)
        # small cluster circulants (2 per small cluster)
        self.param_slices["gamma_small"] = slice(n_params, n_params + 2 * len(self.small_clusters))
        n_params += 2 * len(self.small_clusters)
        # boundary circulant (2 params if meaningful)
        bnd_params = 2 if len(self.clusters) > 1 and self.M >= 3 else 0
        self.param_slices["gamma_boundary"] = slice(n_params, n_params + bnd_params)
        n_params += bnd_params

        # 8) Inter-cluster pair hopping: single shared angle if enabled and connectors exist
        xc_pair_count = 1 if (self.enable_xc_pair and (self.connectors_len1 or self.connectors_len2)) else 0
        self.param_slices["xc_pair"] = slice(n_params, n_params + xc_pair_count)
        n_params += xc_pair_count

        # 9) NN-XY booster: single scalar if chain length>1
        nn_count = 1 if self.M > 1 else 0
        self.param_slices["xy_nn"] = slice(n_params, n_params + nn_count)
        n_params += nn_count

        # 10) Tail pair-J (default-off; chain-aware)
        tail_count = 0
        if self.enable_tails and self.M > 1:
            tail_count = 1
            if self.enable_tail_d2 and self.M > 2:
                tail_count += 1
        self.param_slices["tail_pairJ"] = slice(n_params, n_params + tail_count)
        n_params += tail_count

        # 11) Late pair hopping: per O* distance bin
        self.param_slices["pair_late"] = slice(n_params, n_params + len(self.late_pair_bins))
        n_params += len(self.late_pair_bins)

        self.n_params = int(n_params)

    # ------------------------------- helpers: indices and topology -------------------------------
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _build_topology(self) -> None:
        M = self.M
        # O*: screened graph with distances 1 and 2, degree cap
        deg = [0] * M
        O_edges: List[Tuple[int, int]] = []
        for d in [1, 2]:
            if M - d <= 0:
                continue
            for i in range(M - d):
                j = i + d
                if deg[i] < self.delta_main and deg[j] < self.delta_main:
                    O_edges.append((i, j))
                    deg[i] += 1
                    deg[j] += 1
        # safety augmentation if sparse
        if len(O_edges) < max(1, min(2, M)) and M > 2:
            for i in range(M - 2):
                j = i + 2
                if deg[i] < self.delta_main and deg[j] < self.delta_main:
                    O_edges.append((i, j))
                    deg[i] += 1
                    deg[j] += 1
                    if len(O_edges) >= 2:
                        break
        self.O_edges: List[Tuple[int, int]] = O_edges

        # SX bins: tie by distance bins present in O* (compact)
        self.sx_bins: List[int] = sorted({j - i for (i, j) in O_edges})
        if not self.sx_bins and M > 1:
            self.sx_bins = [1]

        # Late pair bins: reuse O* distances
        self.late_pair_bins: List[int] = list(self.sx_bins)

        # Clusters: contiguous partition into up to K blocks
        K = min(self.max_clusters, max(1, M))
        sizes = [M // K + (1 if x < (M % K) else 0) for x in range(K)]
        clusters: List[List[int]] = []
        start = 0
        for sz in sizes:
            if sz <= 0:
                continue
            clusters.append(list(range(start, start + sz)))
            start += sz
        if not clusters:
            clusters = [list(range(M))]
        self.clusters: List[List[int]] = clusters
        self.small_clusters: List[List[int]] = [c for c in clusters if len(c) < 4]

        # Shared-|k| distances (emulated by real-space circulants inside clusters)
        self.k_distances: List[int] = [1] if M >= 4 else []
        if M >= 6:
            self.k_distances.append(2)

        # Inter-cluster connectors: up to 2 per boundary (length 1 and 2 if available)
        connectors_len1: List[Tuple[int, int]] = []
        connectors_len2: List[Tuple[int, int]] = []
        for ci in range(len(clusters) - 1):
            left = clusters[ci]
            right = clusters[ci + 1]
            if left and right:
                a = left[-1]
                b = right[0]
                connectors_len1.append((a, b))
                a2 = left[-1] - 1 if len(left) >= 2 else None
                b2 = right[0] + 1 if len(right) >= 2 else None
                if a2 is not None and b2 is not None and 0 <= a2 < M and 0 <= b2 < M:
                    connectors_len2.append((a2, b2))
        self.connectors_len1 = connectors_len1
        self.connectors_len2 = connectors_len2

    def _build_flo_pairs(self) -> List[Tuple[int, int]]:
        M = self.M
        if M <= 0:
            return []
        s = min(3, max(1, math.ceil(math.log2(max(2, M)))))
        max_deg = self.delta_flo
        nocc = self.n_occ_spatial
        deg = [0] * M
        pairs: List[Tuple[int, int]] = []
        for i in range(nocc):
            added = 0
            for a in range(nocc, M):
                if deg[i] < max_deg and deg[a] < max_deg:
                    pairs.append((i, a))
                    deg[i] += 1
                    deg[a] += 1
                    added += 1
                    if added >= s:
                        break
            if added == 0 and nocc < M:
                # safety: at least one edge per occupied orbital
                a = nocc
                pairs.append((i, a))
                deg[i] += 1
                deg[a] += 1
        return pairs

    def _build_seed_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        nocc = self.n_occ_spatial
        M = self.M
        if nocc <= 0 or M - nocc <= 0:
            return [], []
        # Seed A: greedy diagonal matching i -> nocc + i (cap by availability)
        seedA: List[Tuple[int, int]] = []
        used_i = set()
        used_a = set()
        for i in range(min(nocc, M - nocc)):
            p = i
            q = nocc + i
            seedA.append((p, q))
            used_i.add(p)
            used_a.add(q)
        # Seed B: shifted matching, greedy disjoint fill
        seedB: List[Tuple[int, int]] = []
        for i in range(min(nocc, M - nocc)):
            p = i
            q = nocc + (i + 1)
            if q >= M:
                q = nocc
            if p in used_i or q in used_a:
                found = False
                for ii in range(nocc):
                    if ii in used_i:
                        continue
                    for aa in range(nocc, M):
                        if aa in used_a:
                            continue
                        seedB.append((ii, aa))
                        used_i.add(ii)
                        used_a.add(aa)
                        found = True
                        break
                    if found:
                        break
                if not found:
                    continue
            else:
                seedB.append((p, q))
                used_i.add(p)
                used_a.add(q)
        if not seedA and nocc > 0 and M - nocc > 0:
            seedA = [(0, nocc)]
        if not seedB and nocc > 1 and M - nocc > 1:
            seedB = [(1, nocc + 1)]
        return seedA, seedB

    # ------------------------------- primitive channels -------------------------------
    def _single_excitation_tied(self, p: int, q: int, angle) -> None:
        # alpha channel
        wa0 = self._alpha(p)
        wa1 = self._alpha(q)
        wires_a = list(range(min(wa0, wa1), max(wa0, wa1) + 1))
        if len(wires_a) >= 2:
            qml.FermionicSingleExcitation(weight=angle, wires=wires_a)
        # beta channel
        wb0 = self._beta(p)
        wb1 = self._beta(q)
        wires_b = list(range(min(wb0, wb1), max(wb0, wb1) + 1))
        if len(wires_b) >= 2:
            qml.FermionicSingleExcitation(weight=angle, wires=wires_b)

    def _pair_hopping_tied(self, p: int, q: int, angle) -> None:
        # singlet pair hopping S_p^\dagger S_q + h.c. via DoubleExcitation
        wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
        qml.DoubleExcitation(phi=angle, wires=wires)

    def _spin_exchange(self, p: int, q: int, angle) -> None:
        # compact spin-exchange XY (alpha and beta tied)
        self._single_excitation_tied(p, q, angle)

    def _circulant_xy(self, orb_list: List[int], distances: List[int], angles: List) -> None:
        for idx_d, d in enumerate(distances):
            if d <= 0:
                continue
            ang = angles[idx_d]
            for i in orb_list:
                j = i + d
                if j in orb_list:
                    self._single_excitation_tied(i, j, ang)

    def _circulant_pair(self, orb_list: List[int], distances: List[int], angles: List) -> None:
        for idx_d, d in enumerate(distances):
            if d <= 0:
                continue
            ang = angles[idx_d]
            for i in orb_list:
                j = i + d
                if j in orb_list:
                    self._pair_hopping_tied(i, j, ang)

    # ------------------------------- circuit -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-kHybrid+Echo-SX-Compact circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        M = self.M
        if M <= 0:
            return

        # Prepare HF reference |HF> (fill first nelec spin-orbitals)
        for w in range(self.nelec):
            qml.PauliX(wires=w)

        # 1) U_FLO
        flo_slice = self.param_slices["flo"]
        for k, (i, a) in enumerate(self.flo_pairs):
            theta = params[flo_slice.start + k]
            self._single_excitation_tied(i, a, theta)

        # 2) U_seed^A and 3) U_seed^B (global angles applied over matchings)
        if self.seedA_pairs:
            lamA = params[self.param_slices["seedA"].start]
            for (i, a) in self.seedA_pairs:
                self._single_excitation_tied(i, a, lamA)
        if self.seedB_pairs:
            lamB = params[self.param_slices["seedB"].start]
            for (i, a) in self.seedB_pairs:
                self._single_excitation_tied(i, a, lamB)

        # 4) U_XY^(1)
        xy1_slice = self.param_slices["xy1"]
        for k, (i, j) in enumerate(self.O_edges):
            ang = params[xy1_slice.start + k]
            self._single_excitation_tied(i, j, ang)

        # 5) U_SX (distance-binned)
        sx_slice = self.param_slices["sx"]
        for bi, d in enumerate(self.sx_bins):
            ang = params[sx_slice.start + bi]
            # degree cap <=2 via parity coloring
            for parity in (0, 1):
                for i in range(parity, M - d, 2):
                    j = i + d
                    self._spin_exchange(i, j, ang)

        # 6) U_XY^(2)
        xy2_slice = self.param_slices["xy2"]
        for k, (i, j) in enumerate(self.O_edges):
            ang = params[xy2_slice.start + k]
            self._single_excitation_tied(i, j, ang)

        # 7) U_k^Hybrid+Echo (shared-|k| inside clusters + echo; small/boundary circulants)
        kappa_slice = self.param_slices["kappa"]
        eta_k_slice = self.param_slices["eta_k"]
        if (kappa_slice.stop - kappa_slice.start) == len(self.k_distances):
            kappa_angles = [params[kappa_slice.start + i] for i in range(len(self.k_distances))]
            eta_angles = [params[eta_k_slice.start + i] for i in range(len(self.k_distances))]
            for c in self.clusters:
                if len(c) >= 4:
                    self._circulant_xy(c, self.k_distances, kappa_angles)
                    self._circulant_pair(c, self.k_distances, eta_angles)
                    # echo: repeat pair with same angles
                    self._circulant_pair(c, self.k_distances, eta_angles)
        # small clusters: real-space circulants
        g_small_slice = self.param_slices["gamma_small"]
        off = 0
        for c in self.small_clusters:
            if len(c) >= 2:
                g1 = params[g_small_slice.start + off] if (g_small_slice.stop - g_small_slice.start) >= off + 1 else 0.0
                g2 = params[g_small_slice.start + off + 1] if (g_small_slice.stop - g_small_slice.start) >= off + 2 else 0.0
                off += 2
                dists = [1] + ([2] if len(c) >= 4 else [])
                angs = [g1] + ([g2] if len(c) >= 4 else [])
                self._circulant_xy(c, dists, angs)
        # boundary circulant coupling distances 1 and 2 across cluster boundaries
        gb_slice = self.param_slices["gamma_boundary"]
        if (gb_slice.stop - gb_slice.start) == 2 and len(self.clusters) > 1:
            gb1 = params[gb_slice.start]
            gb2 = params[gb_slice.start + 1]
            for (i, j) in self.connectors_len1:
                self._single_excitation_tied(i, j, gb1)
            for (i, j) in self.connectors_len2:
                self._single_excitation_tied(i, j, gb2)

        # 8) Inter-cluster pair hopping (single shared angle)
        xc_slice = self.param_slices["xc_pair"]
        if xc_slice.stop > xc_slice.start:
            eta_xc = params[xc_slice.start]
            for (i, j) in (self.connectors_len1 + self.connectors_len2):
                self._pair_hopping_tied(i, j, eta_xc)

        # 9) U_XY^NN booster (two-color NN)
        nn_slice = self.param_slices["xy_nn"]
        if nn_slice.stop > nn_slice.start and M > 1:
            lam = params[nn_slice.start]
            for parity in (0, 1):
                for i in range(parity, M - 1, 2):
                    self._single_excitation_tied(i, i + 1, lam)

        # 10) Tail diagonals (pair-J), hard-gated by flags
        tail_slice = self.param_slices["tail_pairJ"]
        if tail_slice.stop > tail_slice.start:
            # distance 1
            xi1 = params[tail_slice.start]
            for i in range(0, M - 1):
                self._pair_hopping_tied(i, i + 1, xi1)
            # optional distance 2
            if (tail_slice.stop - tail_slice.start) >= 2 and M > 2:
                xi2 = params[tail_slice.start + 1]
                for i in range(0, M - 2):
                    self._pair_hopping_tied(i, i + 2, xi2)

        # 11) U_pair^(2): late pair hopping over O* distance bins
        pl_slice = self.param_slices["pair_late"]
        for bi, d in enumerate(self.late_pair_bins):
            eta = params[pl_slice.start + bi]
            for i in range(0, M - d):
                self._pair_hopping_tied(i, i + d, eta)
