from typing import List, Tuple, Dict, Optional, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FLO2XYJPCirc(BaseVQEAnsatz):
    """FLO-2XY-JP-Circ ansatz.

    Order: U_circ * U_pair^bin * U_XY^(2) * U_J * U_XY^(1) * U_FLO on |HF>.

    Hyperparameters are automatically derived from the Hamiltonian size with
    sensible defaults; all arguments have defaults and can be overridden.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "jw",  # {"jw", "bk"}; default JW for robust excitation templates
        s_flo: Optional[int] = None,  # virtuals per occupied in FLO (defaults to min(3, ceil(log2 M)))
        delta_flo: int = 3,  # per-orbital degree cap for FLO selection
        delta_main: int = 3,  # per-orbital degree cap for XY layers
        delta_j: int = 3,  # per-orbital degree cap for Jastrow graph
        delta_pair: int = 1,  # per-orbital degree cap for pair-hopping graph
        tau_pair: float = 0.2,  # threshold (kept for API; heuristic selection uses distance)
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.mapping = mapping.lower().strip()
        if self.mapping not in ("jw", "bk"):
            self.mapping = "jw"

        # qubit and orbital counts
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # number of spatial orbitals

        # electrons (prefer active if available)
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        # restricted closed-shell assumption as default
        self.n_alpha: int = max(0, min(self.M, nelec // 2))
        self.n_beta: int = self.n_alpha

        # defaults driven by system size
        if s_flo is None:
            s_flo = min(3, max(1, math.ceil(math.log2(self.M)) if self.M > 1 else 1))
        self.s_flo = s_flo
        self.delta_flo = int(max(1, delta_flo))
        self.delta_main = int(max(1, delta_main))
        self.delta_j = int(max(1, delta_j))
        self.delta_pair = int(max(1, delta_pair))
        self.tau_pair = float(tau_pair)

        # index helpers for wires of spins
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # precompute selections
        occ = list(range(self.n_alpha))
        vir = list(range(self.n_alpha, self.M))

        self.flo_edges: List[Tuple[int, int]] = self._build_flo_edges(occ, vir)
        self.o_pairs: List[Tuple[int, int]] = self._build_xy_pairs()
        self.j_pairs: List[Tuple[int, int]] = self._build_jastrow_pairs()
        self.ph_bins: Dict[int, List[Tuple[int, int]]] = self._build_pair_hopping_bins(occ, vir)
        self.circ_dists: List[int] = self._build_circulant_dists()

        # parameter counts and offsets
        n_flo = len(self.flo_edges)
        n_xy1 = len(self.o_pairs)
        n_xy2 = len(self.o_pairs)
        n_j = 2 * len(self.j_pairs)  # zeta and xi per pair
        n_ph = len(self.ph_bins)  # one eta per active bin
        n_circ = len(self.circ_dists)  # one gamma per chord distance

        self._offset_flo = 0
        self._offset_xy1 = self._offset_flo + n_flo
        self._offset_j = self._offset_xy1 + n_xy1
        self._offset_xy2 = self._offset_j + n_j
        self._offset_ph = self._offset_xy2 + n_xy2
        self._offset_circ = self._offset_ph + n_ph

        self.n_params = self._offset_circ + n_circ

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FLO-2XY-JP-Circ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        # Prepare Hartree-Fock reference |HF>
        hf_bits_jw = self._hartree_fock_bitstring_jw()
        if self.mapping == "bk":
            hf_bits = self._jw_to_bk_bits(hf_bits_jw)
        else:
            hf_bits = hf_bits_jw
        qml.BasisState(state=qml.numpy.array(hf_bits, dtype=int), wires=list(range(self.n_qubits)))

        # parameter pointer
        ptr = 0

        # 1) U_FLO: front-loaded number-conserving single excitations occ -> vir (spin-resolved, α/β tied)
        for (i, a) in self.flo_edges:
            theta = params[ptr]
            ptr += 1
            # alpha excitation
            self._apply_single_excitation(theta=theta, r=self._alpha(i), p=self._alpha(a))
            # beta excitation
            self._apply_single_excitation(theta=theta, r=self._beta(i), p=self._beta(a))

        # 2) U_XY^(1): screened XY layer, α/β tied per pair
        for (p, q) in self.o_pairs:
            theta = params[ptr]
            ptr += 1
            self._apply_xy_pair(theta=theta, p=p, q=q)

        # 3) U_J: spin-resolved Jastrow per selected pair
        for (p, q) in self.j_pairs:
            zeta = params[ptr]
            xi = params[ptr + 1]
            ptr += 2
            self._apply_jastrow_pair(p=p, q=q, zeta=zeta, xi=xi)

        # 4) U_XY^(2): second XY layer
        for (p, q) in self.o_pairs:
            theta = params[ptr]
            ptr += 1
            self._apply_xy_pair(theta=theta, p=p, q=q)

        # 5) U_pair^bin: binned singlet pair-hopping (one eta per distance bin)
        for d in self._sorted_bins(self.ph_bins):
            eta = params[ptr]
            ptr += 1
            for (p, q) in self.ph_bins[d]:
                self._apply_pair_hopping(eta=eta, p=p, q=q)

        # 6) U_circ: circulant real-space XY delocalizer with distances = powers of two
        for d in self.circ_dists:
            gamma = params[ptr]
            ptr += 1
            used: set = set()
            for p in range(self.M):
                q = (p + d) % self.M
                if p == q:
                    continue
                key = tuple(sorted((p, q)))
                if key in used:
                    continue
                used.add(key)
                self._apply_xy_pair(theta=gamma, p=p, q=q)

    # -------------------- helper builders --------------------
    def _build_flo_edges(self, occ: List[int], vir: List[int]) -> List[Tuple[int, int]]:
        # Greedy by distance with degree caps on both sets; up to s_flo virtuals per occupied
        deg_occ = {i: 0 for i in occ}
        deg_vir = {a: 0 for a in vir}
        edges: List[Tuple[int, int]] = []
        for i in occ:
            # rank virtuals by spatial distance
            candidates = sorted(vir, key=lambda a: abs(a - i))
            cnt = 0
            for a in candidates:
                if cnt >= self.s_flo:
                    break
                if deg_occ[i] >= self.delta_flo or deg_vir[a] >= self.delta_flo:
                    continue
                edges.append((i, a))
                deg_occ[i] += 1
                deg_vir[a] += 1
                cnt += 1
        return edges

    def _build_xy_pairs(self) -> List[Tuple[int, int]]:
        # Degree-limited local graph: connect near neighbors up to span determined by size
        span = min(max(1, math.ceil(math.log2(self.M)) if self.M > 1 else 1), 3)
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
        # Similar to XY, but allow one extra span; degree-limited
        span = min( max(1, (math.ceil(math.log2(self.M)) + 1) if self.M > 1 else 1), 4)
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

    def _build_pair_hopping_bins(self, occ: List[int], vir: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        # Greedy selection with per-orbital degree cap; pairs sorted by increasing distance
        # Bin by largest power-of-two not exceeding their distance
        cand: List[Tuple[int, int, int]] = []  # (dist, p, q)
        for p in occ:
            for q in vir:
                d = abs(q - p)
                if d > 0:
                    cand.append((d, p, q))
        cand.sort(key=lambda t: t[0])
        deg = {p: 0 for p in range(self.M)}
        bins: Dict[int, List[Tuple[int, int]]] = {}
        for d, p, q in cand:
            if deg[p] >= self.delta_pair or deg[q] >= self.delta_pair:
                continue
            # distance bin = 2**floor(log2(d))
            d_bin = 1 << int(math.floor(math.log2(d)))
            bins.setdefault(d_bin, []).append((p, q))
            deg[p] += 1
            deg[q] += 1
        return bins

    def _build_circulant_dists(self) -> List[int]:
        # D = {1, 2, 4, ..., 2^k} up to <= floor(M/2)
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
        # Use FermionicSingleExcitation for JW mapping; for BK we still apply template on the wire chain
        # to keep number-conserving dynamics on the qubits sequence.
        if r == p:
            return
        wires = list(range(min(r, p), max(r, p) + 1))
        # Direction: template interprets first as occupied (r) and last as unoccupied (p)
        if r < p:
            qml.FermionicSingleExcitation(weight=theta, wires=wires)
        else:
            # swap roles to maintain ordering
            qml.FermionicSingleExcitation(weight=theta, wires=wires[::-1])

    def _apply_xy_pair(self, theta: float, p: int, q: int) -> None:
        if p == q:
            return
        # XY gate parameter: desired exp(-i theta/2 (XX+YY)) == qml.IsingXY with phi = -2*theta
        phi = -2.0 * theta
        qml.IsingXY(phi=phi, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingXY(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_jastrow_pair(self, p: int, q: int, zeta: float, xi: float) -> None:
        # Implement exp(-i [ zeta n_p n_q + xi (n_pα - n_pβ)(n_qα - n_qβ) ])
        # Decompose into four spin combinations with coefficients κ = c_ζ*zeta + c_ξ*xi
        combos = [
            (self._alpha(p), self._alpha(q), +1.0, +1.0),
            (self._alpha(p), self._beta(q), +1.0, -1.0),
            (self._beta(p), self._alpha(q), +1.0, -1.0),
            (self._beta(p), self._beta(q), +1.0, +1.0),
        ]
        for r, s, cz, cx in combos:
            kappa = cz * zeta + cx * xi
            if abs(kappa) < 1e-12:
                continue
            # For exp(-i kappa n_r n_s) = exp(i kappa/4 Z_r) exp(i kappa/4 Z_s) exp(-i kappa/4 Z_r Z_s) up to global phase
            # Single-qubit Z phases: exp(i a Z) = RZ(-2a)
            qml.RZ(phi=-0.5 * kappa, wires=r)
            qml.RZ(phi=-0.5 * kappa, wires=s)
            qml.IsingZZ(phi=0.5 * kappa, wires=[r, s])

    def _apply_pair_hopping(self, eta: float, p: int, q: int) -> None:
        # Singlet pair hopping from spatial p to q via double excitation
        wires1 = [self._alpha(p), self._beta(p)]
        wires2 = [self._alpha(q), self._beta(q)]
        qml.FermionicDoubleExcitation(weight=eta, wires1=wires1, wires2=wires2)

    # -------------------- HF state helpers --------------------
    def _hartree_fock_bitstring_jw(self) -> List[int]:
        bits = [0] * self.n_qubits
        for p in range(self.M):
            if p < self.n_alpha:
                bits[self._alpha(p)] = 1
            if p < self.n_beta:
                bits[self._beta(p)] = 1
        return bits

    def _jw_to_bk_bits(self, jw_bits: List[int]) -> List[int]:
        # Bravyi-Kitaev encoding via Fenwick tree parity map
        n = len(jw_bits)
        bk = [0] * n
        for i in range(n):
            lsb = (i + 1) & (-(i + 1))  # largest power of two dividing i+1
            start = i - lsb + 1
            parity = 0
            for j in range(start, i + 1):
                parity ^= jw_bits[j]
            bk[i] = parity
        return bk
