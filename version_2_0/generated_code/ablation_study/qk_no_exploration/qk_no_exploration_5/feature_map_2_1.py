import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional
import pennylane as qml


class AXIZZLERV3FeatureMap(BaseFeatureMap):
    """AXI‑ZZ‑LER‑v3: Depth‑Aware Logical‑Slot Map with Conditioned Scheduling & Deterministic Column Selection.

    Implements a device-agnostic (Mode A) and device-aware shallow (Mode B) quantum feature map.
    - Single-qubit encoding uses RX–RZ–RY(π/16)–RX with deterministic linear forms of the 80 features.
    - Odd logical layers: data-bearing IsingZZ entanglers over deterministic logical pairs with angles linear in x.
    - Even logical layers: CZ nearest-neighbor ring plus sparse leap CZ ring with distances cycled from {7, 11}.

    Args:
        n_qubits (int): number of qubits (any n>=1).
        mode (str, optional): "A" for device-agnostic logical map, "B" for device-aware shallow mode. Defaults to "B".
        n_layers (Optional[int], optional): total logical layers (including both odd/even). If None, set per mode:
            - Mode A: 8 (balanced depth/expressivity)
            - Mode B: 2 * ceil(80/(2*n_qubits)) (interleaved RZZ/CZ windows)
        embedding (str, optional): physical embedding rule for logical slots. "congruential" or "modulo". Defaults to "congruential".
        a (Optional[int], optional): multiplier for congruential tiling H_phys(s,n) = (a*s + b) mod n, must be coprime to n.
            If None, the smallest odd integer >1 that is coprime to n is chosen. Ignored if embedding="modulo". Defaults to None.
        b (int, optional): offset for congruential tiling. Defaults to 1.
        amp_x (float, optional): global scale for RX data angles (strength). Defaults to 0.9.
        amp_z (float, optional): global scale for RZ data angles (strength). Defaults to 1.1.
        k_max_singles (int, optional): max number of logical slots aggregated per single-qubit rotation per layer. Defaults to 2.
        seed (int, optional): deterministic seed controlling tie-breaks/ordering. Defaults to 1337.
    """

    # fixed constants (not exposed as __init__ args)
    _N_SLOTS: int = 80  # logical slots S = {1..80}
    _LP_COUNT: int = 40  # number of logical pairs (2 slots per pair)
    _LEAP_SET: Tuple[int, int] = (7, 11)  # leap CZ distances
    _TILT_RY: float = np.pi / 16.0  # fixed tilt

    # coefficient set C = {+1, -1, sqrt(2), phi}
    _CSET: Tuple[float, float, float, float] = (1.0, -1.0, np.sqrt(2.0), (1.0 + np.sqrt(5.0)) / 2.0)

    def __init__(
        self,
        n_qubits: int,
        mode: str = "B",
        n_layers: Optional[int] = None,
        embedding: str = "congruential",
        a: Optional[int] = None,
        b: int = 1,
        amp_x: float = 0.9,
        amp_z: float = 1.1,
        k_max_singles: int = 2,
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.mode: str = "A" if str(mode).upper() == "A" else "B"
        self.embedding: str = embedding if embedding in ("congruential", "modulo") else "congruential"
        self.b: int = int(b)
        self.amp_x: float = float(amp_x)
        self.amp_z: float = float(amp_z)
        self.k_max_singles: int = max(1, int(k_max_singles))
        self.seed: int = int(seed)

        # set congruential 'a' coprime to n if needed
        if self.embedding == "congruential":
            self.a: int = self._choose_coprime_a(self.n_qubits) if (a is None or math.gcd(int(a), self.n_qubits) != 1) else int(a)
        else:
            self.a = 1  # unused in modulo embedding

        # total logical layers
        if n_layers is None:
            if self.mode == "A":
                self.n_layers: int = 8  # balanced default
            else:
                windows = int(np.ceil(self._N_SLOTS / (2.0 * max(1, self.n_qubits))))
                self.n_layers = max(2, 2 * windows)  # interleave RZZ (odd) and CZ (even)
        else:
            self.n_layers = max(1, int(n_layers))

        # precompute logical pairs LP_k = (2k−1, 2k) with 1-based slot indices
        self.logical_pairs: List[Tuple[int, int]] = [(2 * k - 1, 2 * k) for k in range(1, self._LP_COUNT + 1)]

    # ------------------------- helpers -------------------------
    @staticmethod
    def _choose_coprime_a(n: int) -> int:
        if n <= 2:
            return 1
        # pick smallest odd a>1 coprime to n
        for cand in range(3, max(4, n + 3), 2):
            if math.gcd(cand, n) == 1:
                return cand
        return 1

    def _h_phys(self, s: int) -> int:
        """Physical embedding H_phys(s, n) -> wire index in [0, n-1]. Uses 1-based slot s."""
        n = self.n_qubits
        if n <= 0:
            return 0
        if self.embedding == "modulo":
            return (s - 1) % n
        # congruential
        return (self.a * s + self.b) % n

    def _select_coeff(self, idx: int) -> float:
        # deterministic selection from C using index
        return self._CSET[idx % len(self._CSET)]

    def _alpha_beta_for_pair(self, a_slot: int, b_slot: int, layer: int) -> Tuple[float, float]:
        # deterministic α, β per layer and slot indices
        alpha = self._select_coeff(a_slot + 2 * layer + self.seed)
        beta = self._select_coeff(b_slot + 3 * layer + self.seed)
        return (alpha, beta)

    def _slots_for_wire(self, q: int) -> List[int]:
        # list of 1-based slots mapped to wire q
        return [s for s in range(1, self._N_SLOTS + 1) if self._h_phys(s) == q]

    def _pick_subset(self, items: List[int], k: int, layer: int, q: int, offset: int) -> List[int]:
        if not items:
            return []
        m = len(items)
        base = (self.seed + 17 * layer + 31 * q + offset) % m
        step = (2 * q + 3)  # odd step
        # ensure step and m are coprime for better coverage
        while math.gcd(step, m) != 1:
            step += 2
        out = []
        cur = base
        for _ in range(min(k, m)):
            out.append(items[cur])
            cur = (cur + step) % m
        return out

    def _single_qubit_angles(self, x: np.ndarray, q: int, layer: int) -> Tuple[float, float, float]:
        # Build angles for RX, RZ, RX using deterministic subsets and coefficient patterns
        slots_q = self._slots_for_wire(q)
        # three different subsets per layer to avoid reusing identical linear forms
        subset_x1 = self._pick_subset(slots_q, self.k_max_singles, layer, q, offset=11)
        subset_z = self._pick_subset(slots_q, self.k_max_singles, layer, q, offset=23)
        subset_x2 = self._pick_subset(slots_q, self.k_max_singles, layer, q, offset=37)

        def lin_angle(subset: List[int], coeff_shift: int, amp: float) -> float:
            total = 0.0
            for s in subset:
                c = self._select_coeff(s + coeff_shift + self.seed)
                total += c * float(x[s - 1])
            return 2.0 * np.pi * amp * total

        phi_x1 = lin_angle(subset_x1, coeff_shift=layer + 1, amp=self.amp_x)
        phi_z = lin_angle(subset_z, coeff_shift=2 * layer + 5, amp=self.amp_z)
        phi_x2 = lin_angle(subset_x2, coeff_shift=3 * layer + 7, amp=self.amp_x)
        return phi_x1, phi_z, phi_x2

    @staticmethod
    def _make_micro_batches(edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        # Greedy edge-coloring via first-fit batching. Deterministic given edge order.
        batches: List[List[Tuple[int, int]]] = []
        occupied: List[set] = []  # nodes used per batch
        for (u, v) in edges:
            placed = False
            for bi, occ in enumerate(occupied):
                if (u not in occ) and (v not in occ):
                    batches[bi].append((u, v))
                    occ.add(u)
                    occ.add(v)
                    placed = True
                    break
            if not placed:
                batches.append([(u, v)])
                occupied.append({u, v})
        return batches

    # ------------------------- circuit -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the AXI‑ZZ‑LER‑v3 quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,). Values in [0,1].
        """
        # validate input
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._N_SLOTS:
            # if provided fewer features, tile; if more, truncate
            if x.size < self._N_SLOTS:
                reps = int(np.ceil(self._N_SLOTS / max(1, x.size)))
                x = np.tile(x, reps)[: self._N_SLOTS]
            else:
                x = x[: self._N_SLOTS]

        # determine total layers and windowing for Mode B
        if self.mode == "B":
            windows = int(np.ceil(self._N_SLOTS / (2.0 * max(1, self.n_qubits))))
        else:
            windows = 1

        # main layered structure
        for l in range(self.n_layers):
            # single-qubit non-commuting sandwich with fixed tilt
            for q in range(self.n_qubits):
                phi_x1, phi_z, phi_x2 = self._single_qubit_angles(x=x, q=q, layer=l)
                qml.RX(phi=phi_x1, wires=q)
                qml.RZ(phi=phi_z, wires=q)
                qml.RY(phi=self._TILT_RY, wires=q)
                qml.RX(phi=phi_x2, wires=q)

            # two-qubit layer: odd -> RZZ, even -> CZ + leap CZ
            if (l % 2) == 0:
                # RZZ logical layer
                if self.mode == "B":
                    w = min(l // 2, max(0, windows - 1))  # window index
                    k_start = w * self.n_qubits
                    k_end = min((w + 1) * self.n_qubits, self._LP_COUNT)
                    lp_iter = self.logical_pairs[k_start:k_end]
                else:
                    lp_iter = self.logical_pairs

                # build edges and angles
                rzz_edges: List[Tuple[int, int]] = []
                thetas: List[float] = []
                for (sa, sb) in lp_iter:
                    qa = self._h_phys(sa)
                    qb = self._h_phys(sb)
                    if qa == qb:
                        continue  # skip degenerate mapping
                    alpha, beta = self._alpha_beta_for_pair(sa, sb, layer=l)
                    theta = 2.0 * np.pi * (alpha * float(x[sa - 1]) + beta * float(x[sb - 1]))
                    rzz_edges.append((qa, qb))
                    thetas.append(theta)

                # micro-batch schedule
                if rzz_edges:
                    batches = self._make_micro_batches(rzz_edges)
                    # apply in micro-batches deterministically
                    # mapping from edge to theta by original order; build dict of lists to preserve multiples
                    edge_to_angles: dict = {}
                    for e, th in zip(rzz_edges, thetas):
                        edge_to_angles.setdefault(e, []).append(th)
                    # We consume angles in the same order as edges appear when batching
                    for batch in batches:
                        for (u, v) in batch:
                            angles_list = edge_to_angles.get((u, v), [])
                            if angles_list:
                                th = angles_list.pop(0)
                            else:
                                th = 0.0
                            qml.IsingZZ(phi=th, wires=[u, v])
            else:
                # CZ ring + sparse leap CZ ring
                n = self.n_qubits
                if n >= 2:
                    # nearest-neighbor ring edges
                    ring_edges = [(i, (i + 1) % n) for i in range(n)]
                    # leap edges (sparse)
                    leap_dist = self._LEAP_SET[((l // 2) % len(self._LEAP_SET))]
                    leap_edges_raw = [(i, (i + leap_dist) % n) for i in range(n)]
                    # deduplicate undirected edges for leap set
                    leap_edges_set = set()
                    for (u, v) in leap_edges_raw:
                        a, b = (u, v) if u < v else (v, u)
                        leap_edges_set.add((a, b))
                    leap_edges = list(leap_edges_set)
                    # combine and batch
                    all_edges = ring_edges + leap_edges
                    batches = self._make_micro_batches(all_edges)
                    for batch in batches:
                        for (u, v) in batch:
                            qml.CZ(wires=[u, v])
