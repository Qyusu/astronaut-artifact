from typing import List, Tuple, Dict, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVkHybridEchoXCPHAnsatz(BaseVQEAnsatz):
    """OV-kHybrid+Echo+XC-PH ansatz (simplified, BK/JW-agnostic, JW-compiled operators).

    Design goals
    - Particle number and Sz conserved (alpha/beta tied operations)
    - Independent of qubit count; O(N)–O(N log N) parameter/gate scaling
    - Safe fallbacks ensure non-empty early layers

    Hyperparameters are defaulted to robust values consistent with the idea.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bravyi_kitaev",  # accepted but operators compiled via JW templates
        delta_flo: int = 3,
        delta_main: int = 3,
        delta_sx: int = 2,
        delta_pair: int = 1,
        max_clusters: int = 3,
        enable_inter_pair: bool = False,
        enable_tails: bool = False,
        enable_tail_d2: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use only allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.hamiltonian.get_active_spin_orbitals()
        if self.n_spin_orb is None or self.n_spin_orb <= 0:
            self.n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if self.n_spin_orb is None or self.n_spin_orb <= 0:
            self.n_spin_orb = self.n_qubits
        self.n_qubits = int(self.n_spin_orb)
        self.M: int = self.n_qubits // 2  # number of spatial orbitals

        # Electrons (active if available)
        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        if ne_act is None:
            ne_act = min(self.n_qubits, 2 * max(1, self.M // 2))
        self.nelec: int = int(min(max(ne_act, 0), self.n_qubits))
        self.nalpha: int = self.nelec // 2
        self.nbeta: int = self.nelec - self.nalpha
        # Closed-shell tie (ordering 1a,1b,2a,2b,...)
        self.n_occ_spatial: int = min(self.M, self.nalpha)

        # Store hyperparameters
        self.mapping: str = mapping
        self.delta_flo: int = max(1, int(delta_flo))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_sx: int = max(1, int(delta_sx))
        self.delta_pair: int = max(1, int(delta_pair))
        self.max_clusters: int = max(1, int(max_clusters))
        self.enable_inter_pair: bool = bool(enable_inter_pair)
        self.enable_tails: bool = bool(enable_tails)
        self.enable_tail_d2: bool = bool(enable_tail_d2)

        # Build orbital graphs and edge sets
        self._build_topology()

        # Parameter bookkeeping
        self.param_slices: Dict[str, slice] = {}
        n_params = 0

        # 1) FLO: one param per (i -> a) edge (alpha/beta tied)
        self.flo_pairs: List[Tuple[int, int]] = self._build_flo_pairs()
        self.param_slices["flo"] = slice(n_params, n_params + len(self.flo_pairs))
        n_params += len(self.flo_pairs)

        # 2) seed A (global) and 3) seed B (global)
        self.seedA_pairs, self.seedB_pairs = self._build_seed_matchings()
        self.param_slices["seedA"] = slice(n_params, n_params + 1)
        n_params += 1
        self.param_slices["seedB"] = slice(n_params, n_params + 1)
        n_params += 1

        # 4) XY(1): per-pair params on O* edges
        self.param_slices["xy1"] = slice(n_params, n_params + len(self.O_edges))
        n_params += len(self.O_edges)

        # 5) early pair hopping: per-distance-bin (O(log M))
        self.param_slices["pair_early"] = slice(n_params, n_params + len(self.early_pair_bins))
        n_params += len(self.early_pair_bins)

        # 6) spin-exchange micro-layer: tied by distance bins
        self.param_slices["sx"] = slice(n_params, n_params + len(self.sx_bins))
        n_params += len(self.sx_bins)

        # 7) XY(2): per-pair params on O* edges
        self.param_slices["xy2"] = slice(n_params, n_params + len(self.O_edges))
        n_params += len(self.O_edges)

        # 8) k-Hybrid+Echo: shared |k| angles (here emulate via intraclust. circulants)
        self.param_slices["kappa"] = slice(n_params, n_params + len(self.k_distances))
        n_params += len(self.k_distances)
        self.param_slices["eta_k"] = slice(n_params, n_params + len(self.k_distances))
        n_params += len(self.k_distances)
        # small clusters real-space circulants: 2 per small cluster
        self.param_slices["gamma_small"] = slice(n_params, n_params + 2 * len(self.small_clusters))
        n_params += 2 * len(self.small_clusters)
        # boundary circulant (2 params if boundary exists)
        bnd_params = 2 if len(self.clusters) > 1 and self.M >= 3 else 0
        self.param_slices["gamma_boundary"] = slice(n_params, n_params + bnd_params)
        n_params += bnd_params

        # 9) inter-cluster XY connectors: two bins (if exist)
        xc_bins_count = 2 if (self.connectors_len1 or self.connectors_len2) else 0
        self.param_slices["xc_xy"] = slice(n_params, n_params + xc_bins_count)
        n_params += xc_bins_count

        # 10) gated inter-cluster pair hopping: single angle if enabled and connectors exist
        xc_pair_count = 1 if (self.enable_inter_pair and (self.connectors_len1 or self.connectors_len2)) else 0
        self.param_slices["xc_pair"] = slice(n_params, n_params + xc_pair_count)
        n_params += xc_pair_count

        # 11) nearest-neighbor XY booster: one scalar if M>1
        nn_count = 1 if self.M > 1 else 0
        self.param_slices["xy_nn"] = slice(n_params, n_params + nn_count)
        n_params += nn_count

        # 12) tail diagonals: pair-J distances 1 (and 2 optional)
        tail_count = 0
        if self.enable_tails and self.M > 1:
            tail_count = 1
            if self.enable_tail_d2 and self.M > 2:
                tail_count += 1
        self.param_slices["tail_pairJ"] = slice(n_params, n_params + tail_count)
        n_params += tail_count

        # 13) late pair hopping: per-distance-bin over O* distances
        self.param_slices["pair_late"] = slice(n_params, n_params + len(self.late_pair_bins))
        n_params += len(self.late_pair_bins)

        self.n_params = int(n_params)

    # ------------------------------- topology builders -------------------------------
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _build_topology(self) -> None:
        M = self.M
        # O* screened graph: prefer distances 1 and 2 with degree cap
        candidate_dists = [d for d in [1, 2] if M - d > 0]
        deg: List[int] = [0] * M
        O_edges: List[Tuple[int, int]] = []
        for d in candidate_dists:
            for i in range(0, M - d):
                j = i + d
                if deg[i] < self.delta_main and deg[j] < self.delta_main:
                    O_edges.append((i, j))
                    deg[i] += 1
                    deg[j] += 1
        # Safety augmentation if too small
        if len(O_edges) < 2 and M > 2:
            for i in range(M - 2):
                if deg[i] < self.delta_main and deg[i + 2] < self.delta_main:
                    O_edges.append((i, i + 2))
                    deg[i] += 1
                    deg[i + 2] += 1
                    if len(O_edges) >= 2:
                        break
        self.O_edges = O_edges

        # Early pair bins: shortest distance only
        self.early_pair_bins: List[int] = [1] if M > 1 else []

        # SX micro-layer bins: distance-1 only (tied by bins)
        self.sx_bins: List[int] = [1] if M > 1 else []

        # Late pair bins: use the distinct distances present in O*
        self.late_pair_bins: List[int] = sorted({j - i for (i, j) in self.O_edges})

        # Clusters: contiguous partition into up to max_clusters blocks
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

        # k-space shared distances (emulated as real-space circulants per cluster)
        self.k_distances: List[int] = [1] if M >= 4 else []
        if M >= 6:
            self.k_distances.append(2)

        # Inter-cluster connectors (two bins: length-1 and length-2 across boundaries)
        connectors_len1: List[Tuple[int, int]] = []
        connectors_len2: List[Tuple[int, int]] = []
        for ci in range(len(clusters) - 1):
            left = clusters[ci]
            right = clusters[ci + 1]
            if left and right:
                a = left[-1]
                b = right[0]
                if abs(b - a) == 1:
                    connectors_len1.append((a, b))
                elif abs(b - a) > 1:
                    # bridge path; still treat as len1 logical connector
                    connectors_len1.append((a, b))
                # optional second connector (offset by one) if within bounds
                a2 = left[-1] - 1 if len(left) >= 2 else None
                b2 = right[0] + 1 if len(right) >= 2 else None
                if a2 is not None and b2 is not None and a2 >= 0 and b2 < M:
                    if abs(b2 - a2) == 2:
                        connectors_len2.append((a2, b2))
        # Cap connectors per cluster side to at most 2
        self.connectors_len1 = connectors_len1[: 2 * max(1, len(clusters) - 1)]
        self.connectors_len2 = connectors_len2[: 2 * max(0, len(clusters) - 1)]

    def _build_flo_pairs(self) -> List[Tuple[int, int]]:
        # s = min(3, ceil(log2 M)); degree cap per occupied orbital
        M = self.M
        if M <= 0:
            return []
        s = min(3, max(1, math.ceil(math.log2(max(2, M)))))
        max_deg = self.delta_flo
        nocc = self.n_occ_spatial
        deg = [0] * M
        pairs: List[Tuple[int, int]] = []
        # connect each occupied i to the first s virtuals
        for i in range(nocc):
            added = 0
            a_start = nocc
            for a in range(a_start, M):
                if deg[i] < max_deg and deg[a] < max_deg:
                    pairs.append((i, a))
                    deg[i] += 1
                    deg[a] += 1
                    added += 1
                    if added >= s:
                        break
            if added == 0 and nocc < M:
                # safety: at least one edge per occupied
                a = nocc
                pairs.append((i, a))
                deg[i] += 1
                deg[a] += 1
        return pairs

    def _build_seed_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        nocc = self.n_occ_spatial
        M = self.M
        nvirt = max(0, M - nocc)
        if nocc == 0 or nvirt == 0:
            return [], []
        # Seed A: greedy i -> nocc + i
        seedA: List[Tuple[int, int]] = []
        used_i = set()
        used_a = set()
        for i in range(min(nocc, nvirt)):
            p = i
            q = nocc + i
            seedA.append((p, q))
            used_i.add(p)
            used_a.add(q)
        # Seed B: offset by 1 to be disjoint if possible
        seedB: List[Tuple[int, int]] = []
        for i in range(min(nocc, nvirt)):
            p = i
            q = nocc + (i + 1)
            if q >= M:
                q = nocc  # wrap
            if p in used_i or q in used_a:
                # try next
                found = False
                for ii in range(nocc):
                    for aa in range(nocc, M):
                        if ii not in used_i and aa not in used_a:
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
        # safety ensure non-empty
        if not seedA and nocc > 0 and nvirt > 0:
            seedA = [(0, nocc)]
        if not seedB and nocc > 1 and nvirt > 1:
            seedB = [(1, nocc + 1)]
        return seedA, seedB

    # ------------------------------- low-level ops -------------------------------
    def _single_excitation_tied(self, p: int, q: int, angle) -> None:
        # alpha path
        a1 = self._alpha(p)
        a2 = self._alpha(q)
        wires_a = list(range(min(a1, a2), max(a1, a2) + 1))
        if len(wires_a) >= 2:
            qml.FermionicSingleExcitation(weight=angle, wires=wires_a)
        # beta path
        b1 = self._beta(p)
        b2 = self._beta(q)
        wires_b = list(range(min(b1, b2), max(b1, b2) + 1))
        if len(wires_b) >= 2:
            qml.FermionicSingleExcitation(weight=angle, wires=wires_b)

    def _pair_hopping_tied(self, p: int, q: int, angle) -> None:
        # approximate singlet pair hopping via two tied single-excitations (alpha and beta)
        self._single_excitation_tied(p, q, angle)
        self._single_excitation_tied(p, q, angle)

    def _spin_exchange(self, p: int, q: int, angle) -> None:
        # SU(2)-consistent exchange channel (alpha/beta tied XY)
        self._single_excitation_tied(p, q, angle)
        self._single_excitation_tied(p, q, angle)

    def _circulant_xy(self, orb_list: List[int], distances: List[int], angles: List) -> None:
        # apply XY with shared angle per distance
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
        """Define the OV-kHybrid+Echo+XC-PH ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        M = self.M
        if M <= 0:
            return

        # Prepare HF reference |HF> by flipping first nelec spin orbitals
        for w in range(self.nelec):
            qml.PauliX(wires=w)

        p = 0  # parameter pointer

        # 1) U_FLO: screened occ<->vir Givens (alpha/beta tied)
        flo_slice = self.param_slices["flo"]
        for idx, (i, a) in enumerate(self.flo_pairs):
            theta = params[flo_slice.start + idx]
            self._single_excitation_tied(i, a, theta)
        p = flo_slice.stop

        # 2) U_seed^A (global) and 3) U_seed^B (global)
        if self.seedA_pairs:
            lamA = params[self.param_slices["seedA"].start]
            for (i, a) in self.seedA_pairs:
                self._single_excitation_tied(i, a, lamA)
        if self.seedB_pairs:
            lamB = params[self.param_slices["seedB"].start]
            for (i, a) in self.seedB_pairs:
                self._single_excitation_tied(i, a, lamB)

        # 4) U_XY^(1): per-pair on O*
        xy1_slice = self.param_slices["xy1"]
        for k, (i, j) in enumerate(self.O_edges):
            ang = params[xy1_slice.start + k]
            self._single_excitation_tied(i, j, ang)

        # 5) U_pair^(1): early pair-hopping on shortest bins
        pe_slice = self.param_slices["pair_early"]
        for bi, d in enumerate(self.early_pair_bins):
            ang = params[pe_slice.start + bi]
            # degree cap 1: use alternating matching (i,i+1) with step 2
            for i in range(0, M - d, 2):
                j = i + d
                self._pair_hopping_tied(i, j, ang)

        # 6) U_SX: spin-exchange micro-layer (tied by bins)
        sx_slice = self.param_slices["sx"]
        for bi, d in enumerate(self.sx_bins):
            ang = params[sx_slice.start + bi]
            # degree cap <=2 via parity coloring
            for start in (0, 1):
                for i in range(start, M - d, 2):
                    j = i + d
                    self._spin_exchange(i, j, ang)

        # 7) U_XY^(2)
        xy2_slice = self.param_slices["xy2"]
        for k, (i, j) in enumerate(self.O_edges):
            ang = params[xy2_slice.start + k]
            self._single_excitation_tied(i, j, ang)

        # 8) U_k^Hybrid+Echo (emulated: per-cluster circulant with shared |k| angles)
        kappa_slice = self.param_slices["kappa"]
        eta_k_slice = self.param_slices["eta_k"]
        # large clusters: use shared |k| angles across all clusters
        if self.k_distances:
            kappa_angles = [params[kappa_slice.start + i] for i in range(len(self.k_distances))]
            eta_angles = [params[eta_k_slice.start + i] for i in range(len(self.k_distances))]
            for c in self.clusters:
                if len(c) >= 4:
                    self._circulant_xy(c, self.k_distances, kappa_angles)
                    self._circulant_pair(c, self.k_distances, eta_angles)
                    # echo: second pass of pair hopping with same angles
                    self._circulant_pair(c, self.k_distances, eta_angles)
        # small clusters: 2-parameter real-space circulant per cluster
        g_small_slice = self.param_slices["gamma_small"]
        off = 0
        for c in self.small_clusters:
            if len(c) >= 2:
                g1 = params[g_small_slice.start + off]
                g2 = params[g_small_slice.start + off + 1] if len(c) >= 4 else 0.0
                off += 2
                dists = [1] + ([2] if len(c) >= 4 else [])
                angs = [g1] + ([g2] if len(c) >= 4 else [])
                self._circulant_xy(c, dists, angs)
        # boundary circulant
        gb_slice = self.param_slices["gamma_boundary"]
        if gb_slice.stop - gb_slice.start == 2 and len(self.clusters) > 1:
            gb1 = params[gb_slice.start]
            gb2 = params[gb_slice.start + 1]
            # length-1 across boundaries
            for (i, j) in self.connectors_len1:
                self._single_excitation_tied(i, j, gb1)
            # length-2 across boundaries (if any)
            for (i, j) in self.connectors_len2:
                self._single_excitation_tied(i, j, gb2)

        # 9) U_XY^xc: inter-cluster XY connectors (two bins)
        xc_slice = self.param_slices["xc_xy"]
        if xc_slice.stop > xc_slice.start:
            if (xc_slice.stop - xc_slice.start) >= 1:
                lam1 = params[xc_slice.start]
                for (i, j) in self.connectors_len1:
                    self._single_excitation_tied(i, j, lam1)
            if (xc_slice.stop - xc_slice.start) >= 2:
                lam2 = params[xc_slice.start + 1]
                for (i, j) in self.connectors_len2:
                    self._single_excitation_tied(i, j, lam2)

        # 10) Gated inter-cluster pair-hopping (shared)
        xc_pair_slice = self.param_slices["xc_pair"]
        if xc_pair_slice.stop > xc_pair_slice.start:
            eta_xc = params[xc_pair_slice.start]
            for (i, j) in (self.connectors_len1 + self.connectors_len2):
                self._pair_hopping_tied(i, j, eta_xc)

        # 11) U_XY^NN booster (two-color)
        nn_slice = self.param_slices["xy_nn"]
        if nn_slice.stop > nn_slice.start and self.M > 1:
            lam = params[nn_slice.start]
            for parity in (0, 1):
                for i in range(parity, M - 1, 2):
                    self._single_excitation_tied(i, i + 1, lam)

        # 12) Tail diagonals (pair-J)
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

        # 13) U_pair^(2): late pair-hopping on O* distance bins
        pl_slice = self.param_slices["pair_late"]
        for bi, d in enumerate(self.late_pair_bins):
            eta = params[pl_slice.start + bi]
            for i in range(0, M - d):
                self._pair_hopping_tied(i, i + d, eta)
