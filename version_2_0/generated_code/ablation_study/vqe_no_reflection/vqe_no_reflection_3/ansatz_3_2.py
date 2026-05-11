from typing import List, Tuple, Dict, Optional, Set, Deque, cast
from collections import deque
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FLO2XYlrJPHCirc(BaseVQEAnsatz):
    """FLO-2XY-lrJ-PH-Circ ansatz.

    Order: U_circ * U_pair^bin * U_XY^(2) * U_J^lr * U_XY^(1) * U_FLO on |HF>.

    All hyperparameters have safe defaults and are set from system size when possible.
    Parameters are O(M) with M = number of spatial orbitals.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "jw",  # {"jw","bk"}; JW default for template robustness
        s_flo: Optional[int] = None,  # virtuals per occupied in FLO (defaults to min(3, ceil(log2 M)))
        delta_flo: int = 3,  # per-orbital degree cap for FLO selection
        delta_main: int = 3,  # per-orbital degree cap for XY layers
        delta_j: int = 3,  # per-orbital degree cap for Jastrow graph
        delta_pair: int = 1,  # per-orbital degree cap for pair-hopping graph
        tau_pair: float = 0.2,  # kept for API; selection is distance-based heuristic
        flo_prescale: bool = True,  # enable distance-based pre-scaling for FLO angles
        flo_eps: float = 1.0,  # small positive denominator in FLO pre-scaling
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        self.mapping = mapping.lower().strip()
        if self.mapping not in ("jw", "bk"):
            self.mapping = "jw"

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # spatial orbitals

        # Electrons: prefer active if available
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        # closed-shell default
        self.n_alpha: int = max(0, min(self.M, nelec // 2))
        self.n_beta: int = self.n_alpha

        # Defaults dependent on size
        if s_flo is None:
            s_flo = min(3, max(1, math.ceil(math.log2(self.M)) if self.M > 1 else 1))
        self.s_flo = int(max(1, s_flo))
        self.delta_flo = int(max(1, delta_flo))
        self.delta_main = int(max(1, delta_main))
        self.delta_j = int(max(1, delta_j))
        self.delta_pair = int(max(1, delta_pair))
        self.tau_pair = float(max(0.0, min(1.0, tau_pair)))
        self.flo_prescale = bool(flo_prescale)
        self.flo_eps = float(max(1e-6, flo_eps))

        # Spin wire helpers
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Orbital sets
        occ = list(range(self.n_alpha))
        vir = list(range(self.n_alpha, self.M))

        # Graph constructions (distance/degree heuristics only; Hamiltonian details unavailable)
        self.flo_edges: List[Tuple[int, int]] = self._build_flo_edges(occ, vir)
        self.flo_gains: List[float] = self._build_flo_gains(self.flo_edges)  # pre-scaling factors
        self.o_pairs: List[Tuple[int, int]] = self._build_xy_pairs()
        self.j_pairs: List[Tuple[int, int]] = self._build_jastrow_pairs()
        self.graph_adj: Dict[int, Set[int]] = self._adjacency_from_pairs(self.o_pairs)
        self.ph_bins: Dict[int, List[Tuple[int, int]]] = self._build_pair_hopping_bins(occ, vir, self.graph_adj)
        self.circ_dists: List[int] = self._build_circulant_dists()

        # Parameter counts and offsets
        n_flo = len(self.flo_edges)
        n_xy1 = len(self.o_pairs)
        n_j_lr = 2 * self.M  # mu_p and nu_p per orbital
        n_xy2 = len(self.o_pairs)
        n_ph = len(self.ph_bins)  # eta_d per bin
        n_circ = len(self.circ_dists)  # gamma_d per chord distance

        self._offset_flo = 0
        self._offset_xy1 = self._offset_flo + n_flo
        self._offset_jlr = self._offset_xy1 + n_xy1
        self._offset_xy2 = self._offset_jlr + n_j_lr
        self._offset_ph = self._offset_xy2 + n_xy2
        self._offset_circ = self._offset_ph + n_ph

        self.n_params = self._offset_circ + n_circ

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FLO-2XY-lrJ-PH-Circ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        # Prepare |HF> reference
        hf_bits_jw = self._hartree_fock_bitstring_jw()
        if self.mapping == "bk":
            hf_bits = self._jw_to_bk_bits(hf_bits_jw)
        else:
            hf_bits = hf_bits_jw
        qml.BasisState(state=qml.numpy.array(hf_bits, dtype=int), wires=list(range(self.n_qubits)))

        ptr = 0

        # 1) U_FLO: screened single excitations i->a, spin-tied (α and β)
        for idx, (i, a) in enumerate(self.flo_edges):
            raw = params[ptr]
            ptr += 1
            theta = self.flo_gains[idx] * raw if self.flo_prescale else raw
            self._apply_single_excitation(theta=theta, r=self._alpha(i), p=self._alpha(a))
            self._apply_single_excitation(theta=theta, r=self._beta(i), p=self._beta(a))

        # 2) U_XY^(1): screened XY layer (per-pair angles), spin-tied
        for (p, q) in self.o_pairs:
            theta = params[ptr]
            ptr += 1
            self._apply_xy_pair(theta=theta, p=p, q=q)

        # 3) U_J^lr: low-rank spin-resolved Jastrow using per-orbital mus and nus
        mu = [params[self._offset_jlr + k] for k in range(self.M)]
        nu = [params[self._offset_jlr + self.M + k] for k in range(self.M)]
        ptr = self._offset_jlr + 2 * self.M  # ensure ptr is consistent for next section
        for (p, q) in self.j_pairs:
            zeta = mu[p] + mu[q]
            xi = nu[p] + nu[q]
            self._apply_jastrow_pair(p=p, q=q, zeta=zeta, xi=xi)

        # 4) U_XY^(2): second XY layer
        for (p, q) in self.o_pairs:
            theta = params[ptr]
            ptr += 1
            self._apply_xy_pair(theta=theta, p=p, q=q)

        # 5) U_pair^bin: binned singlet pair-hopping with one angle per bin
        for d in self._sorted_bins(self.ph_bins):
            eta = params[ptr]
            ptr += 1
            for (p, q) in self.ph_bins[d]:
                self._apply_pair_hopping(eta=eta, p=p, q=q)

        # 6) U_circ: circulant real-space XY delocalizer (powers-of-two chords)
        for d in self.circ_dists:
            gamma = params[ptr]
            ptr += 1
            used: Set[Tuple[int, int]] = set()
            for p in range(self.M):
                q = (p + d) % self.M
                if p == q:
                    continue
                key = (min(p, q), max(p, q))
                if key in used:
                    continue
                used.add(key)
                self._apply_xy_pair(theta=gamma, p=p, q=q)

    # -------------------- selection builders --------------------
    def _build_flo_edges(self, occ: List[int], vir: List[int]) -> List[Tuple[int, int]]:
        deg_occ = {i: 0 for i in occ}
        deg_vir = {a: 0 for a in vir}
        edges: List[Tuple[int, int]] = []
        for i in occ:
            cands = sorted(vir, key=lambda a: abs(a - i))
            cnt = 0
            for a in cands:
                if cnt >= self.s_flo:
                    break
                if deg_occ[i] >= self.delta_flo or deg_vir[a] >= self.delta_flo:
                    continue
                edges.append((i, a))
                deg_occ[i] += 1
                deg_vir[a] += 1
                cnt += 1
        return edges

    def _build_flo_gains(self, edges: List[Tuple[int, int]]) -> List[float]:
        if not edges:
            return []
        scores = [1.0 / (abs(a - i) + self.flo_eps) for (i, a) in edges]
        m = max(scores)
        if m <= 0:
            return [1.0 for _ in edges]
        # normalize to [0,1], nearest pairs get gain ~1
        return [s / m for s in scores]

    def _build_xy_pairs(self) -> List[Tuple[int, int]]:
        # Local connectivity up to span with degree cap
        span = min(3, max(1, math.ceil(math.log2(self.M)) if self.M > 1 else 1))
        deg = {p: 0 for p in range(self.M)}
        pairs: List[Tuple[int, int]] = []
        for d in range(1, span + 1):
            for p in range(self.M - d):
                q = p + d
                if deg[p] >= self.delta_main or deg[q] >= self.delta_main:
                    continue
                pairs.append((p, q))
                deg[p] += 1
                deg[q] += 1
        return pairs

    def _build_jastrow_pairs(self) -> List[Tuple[int, int]]:
        # Slightly wider than XY to capture diagonal long-range terms
        span = min(4, max(1, (math.ceil(math.log2(self.M)) + 1) if self.M > 1 else 1))
        deg = {p: 0 for p in range(self.M)}
        pairs: List[Tuple[int, int]] = []
        for d in range(1, span + 1):
            for p in range(self.M - d):
                q = p + d
                if deg[p] >= self.delta_j or deg[q] >= self.delta_j:
                    continue
                pairs.append((p, q))
                deg[p] += 1
                deg[q] += 1
        return pairs

    def _adjacency_from_pairs(self, pairs: List[Tuple[int, int]]) -> Dict[int, Set[int]]:
        adj: Dict[int, Set[int]] = {p: set() for p in range(self.M)}
        for u, v in pairs:
            adj[u].add(v)
            adj[v].add(u)
        return adj

    def _shortest_path_length(self, adj: Dict[int, Set[int]], s: int, t: int) -> Optional[int]:
        if s == t:
            return 0
        seen = {s}
        q: Deque[Tuple[int, int]] = deque([(s, 0)])
        while q:
            u, d = q.popleft()
            for v in adj.get(u, set()):
                if v in seen:
                    continue
                if v == t:
                    return d + 1
                seen.add(v)
                q.append((v, d + 1))
        return None

    def _build_pair_hopping_bins(
        self, occ: List[int], vir: List[int], adj: Dict[int, Set[int]]
    ) -> Dict[int, List[Tuple[int, int]]]:
        bins: Dict[int, List[Tuple[int, int]]] = {}
        if self.M <= 1 or not occ or not vir:
            return bins
        # candidates sorted by increasing graph distance (fallback to absolute distance if disconnected)
        cand: List[Tuple[int, int, int]] = []  # (dist, p, q)
        for p in occ:
            for q in vir:
                d = self._shortest_path_length(adj, p, q)
                if d is None:
                    d = abs(q - p)
                if d <= 0:
                    d = 1
                cand.append((d, p, q))
        cand.sort(key=lambda x: x[0])
        deg = {i: 0 for i in range(self.M)}
        for d, p, q in cand:
            if deg[p] >= self.delta_pair or deg[q] >= self.delta_pair:
                continue
            d_bin = 1 << int(math.floor(math.log2(max(1, d))))
            bins.setdefault(d_bin, []).append((p, q))
            deg[p] += 1
            deg[q] += 1
        return bins

    def _build_circulant_dists(self) -> List[int]:
        dists: List[int] = []
        if self.M <= 1:
            return dists
        max_d = self.M // 2
        d = 1
        while d <= max_d:
            dists.append(d)
            d <<= 1
        return dists

    def _sorted_bins(self, bins: Dict[int, List[Tuple[int, int]]]) -> List[int]:
        return sorted(list(bins.keys()))

    # -------------------- gate application helpers --------------------
    def _apply_single_excitation(self, theta: float, r: int, p: int) -> None:
        if r == p:
            return
        wires = list(range(min(r, p), max(r, p) + 1))
        if r < p:
            qml.FermionicSingleExcitation(weight=theta, wires=wires)
        else:
            qml.FermionicSingleExcitation(weight=theta, wires=wires[::-1])

    def _apply_xy_pair(self, theta: float, p: int, q: int) -> None:
        if p == q:
            return
        wa = [self._alpha(p), self._alpha(q)]
        wb = [self._beta(p), self._beta(q)]
        qml.IsingXX(phi=theta, wires=wa)
        qml.IsingYY(phi=theta, wires=wa)
        qml.IsingXX(phi=theta, wires=wb)
        qml.IsingYY(phi=theta, wires=wb)

    def _apply_jastrow_pair(self, p: int, q: int, zeta: float, xi: float) -> None:
        # For each spin-spin pair, apply exp(-i kappa n_r n_s)
        # kappa = zeta + xi for parallel spins; zeta - xi for opposite spins
        combos = [
            (self._alpha(p), self._alpha(q), zeta + xi),
            (self._alpha(p), self._beta(q), zeta - xi),
            (self._beta(p), self._alpha(q), zeta - xi),
            (self._beta(p), self._beta(q), zeta + xi),
        ]
        for r, s, kappa in combos:
            if abs(kappa) < 1e-12:
                continue
            qml.RZ(phi=-0.5 * kappa, wires=r)
            qml.RZ(phi=-0.5 * kappa, wires=s)
            qml.IsingZZ(phi=0.5 * kappa, wires=[r, s])

    def _apply_pair_hopping(self, eta: float, p: int, q: int) -> None:
        # Double excitation corresponding to singlet pair transfer p <-> q
        wires1 = [self._alpha(p), self._beta(p)]
        wires2 = [self._alpha(q), self._beta(q)]
        qml.FermionicDoubleExcitation(weight=eta, wires1=wires1, wires2=wires2)

    # -------------------- HF state utilities --------------------
    def _hartree_fock_bitstring_jw(self) -> List[int]:
        bits = [0] * self.n_qubits
        for p in range(self.M):
            if p < self.n_alpha:
                bits[self._alpha(p)] = 1
            if p < self.n_beta:
                bits[self._beta(p)] = 1
        return bits

    def _jw_to_bk_bits(self, jw_bits: List[int]) -> List[int]:
        # Fenwick-tree style parity transform JW->BK
        n = len(jw_bits)
        bk = [0] * n
        for i in range(n):
            lsb = (i + 1) & (-(i + 1))
            start = i - lsb + 1
            parity = 0
            for j in range(start, i + 1):
                parity ^= jw_bits[j]
            bk[i] = parity
        return bk
