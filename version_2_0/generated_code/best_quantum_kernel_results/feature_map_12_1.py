import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Set, Optional
import pennylane as qml


class InterleaveEC3FFTStrictLINV2FeatureMap(BaseFeatureMap):
    """InterLeave-EC3-FFT-StrictLIN v2 feature map.

    This map implements a constructive EC3 tri-colour matching schedule on a circulant graph
    per layer, with interleaved A/B passes, strict linear encodings, and compiler-aware structure.

    The circuit dynamically adapts to any number of qubits (n_qubits).

    Args:
        n_qubits (int): number of qubits.
        degree (int, optional): number of positive circulant steps (graph degree is 2*degree). Defaults to 2.
        ra_axis (str, optional): axis for single-qubit RA encoding ('X' or 'Y'). Defaults to 'X'.
        single_qubit_scale (float, optional): global scale for the RA angles. Defaults to 1.0.
        rz_scale (float, optional): global scale for the RZ angles. Defaults to 0.5.
        two_qubit_scale (float, optional): global scale for two-qubit IsingZZ angles. Defaults to 0.8.
        theta_target (float, optional): target aggregate angle used to set non-trainable kappa. Defaults to 0.6.
        kappa_min (float, optional): lower clipping for kappa. Defaults to 0.1.
        kappa_max (float, optional): upper clipping for kappa. Defaults to 1.5.
        steps (Optional[List[int]], optional): explicit positive steps; if None, chosen automatically. Defaults to None.
        r_max (Optional[int], optional): optional hard cap on number of matching rounds per layer. Defaults to None.
        e_max (Optional[int], optional): optional hard cap on total edges per layer (after schedule). Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        degree: int = 2,
        ra_axis: str = "X",
        single_qubit_scale: float = 1.0,
        rz_scale: float = 0.5,
        two_qubit_scale: float = 0.8,
        theta_target: float = 0.6,
        kappa_min: float = 0.1,
        kappa_max: float = 1.5,
        steps: Optional[List[int]] = None,
        r_max: Optional[int] = None,
        e_max: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.degree: int = max(1, int(degree))
        self.ra_axis: str = "X" if str(ra_axis).upper() not in ("X", "Y") else str(ra_axis).upper()
        self.single_qubit_scale: float = float(single_qubit_scale)
        self.rz_scale: float = float(rz_scale)
        self.two_qubit_scale: float = float(two_qubit_scale)
        self.theta_target: float = float(theta_target)
        self.kappa_min: float = float(kappa_min)
        self.kappa_max: float = float(kappa_max)
        self.r_max: Optional[int] = int(r_max) if r_max is not None else None
        self.e_max: Optional[int] = int(e_max) if e_max is not None else None

        # deterministic modular-affine coefficients (coprime to any F):
        # a_A = 1, a_B = -1 (i.e., F-1), b_A = b_B = 0
        self._aA: int = 1
        self._aB: int = -1  # will be reduced mod F at use-time
        self._bA: int = 0
        self._bB: int = 0

        # Non-trainable kappa constant using robust sigma estimate for [0,1] data:
        # sigma_hat ≈ 1.4826 * MAD, with MAD≈0.25 for Uniform[0,1] ⇒ sigma_hat≈0.37065
        sigma_hat = 1.4826 * 0.25
        kappa_const = self.theta_target / (2.0 * sigma_hat)
        self.kappa_const: float = float(np.clip(kappa_const, self.kappa_min, self.kappa_max))

        # Choose positive steps deterministically if not provided
        if steps is None:
            self.steps_pos: List[int] = self._default_steps(self.n_qubits, self.degree)
        else:
            # sanitize provided steps
            sset = []
            for s in steps:
                s_int = int(abs(s)) % self.n_qubits
                if s_int == 0:
                    continue
                if s_int not in sset:
                    sset.append(s_int)
            if len(sset) == 0:
                sset = self._default_steps(self.n_qubits, self.degree)
            self.steps_pos = sset[: self.degree]

        # Pre-build constructive EC3 matching schedule (independent of data)
        self.matchings, self.colours = self._build_ec3_schedule(
            Q=self.n_qubits,
            S_pos=self.steps_pos,
            r_max=self.r_max,
            e_max=self.e_max,
        )

    # ---------------------- internal utilities ----------------------
    def _default_steps(self, Q: int, degree: int) -> List[int]:
        # Prefer small odd steps that are coprime with Q: 1,3,5,7,11,...
        candidates = [1, 3, 5, 7, 11, 13, 17, 19]
        steps: List[int] = []
        for s in candidates:
            if s >= Q:
                continue
            if math.gcd(Q, s) == 1:
                steps.append(s)
            if len(steps) >= degree:
                break
        # if still short, fill with any positive steps <Q not multiples yielding trivial loops
        t = 1
        while len(steps) < degree and t < Q:
            if t not in steps and t % Q != 0:
                steps.append(t)
            t += 1
        return steps[:degree]

    def _decompose_circulant_to_matchings(self, Q: int, S_pos: List[int]) -> List[Set[Tuple[int, int]]]:
        # Produce per-step small matchings using cycle alternation (2-color for even cycles, 3-color for odd)
        raw_matchings: List[Set[Tuple[int, int]]] = []
        for s in S_pos:
            g = math.gcd(Q, s)
            L = Q // g
            for t in range(g):
                # build the cycle starting at vertex t
                cycle: List[int] = []
                v = t
                while True:
                    cycle.append(v)
                    v = (v + s) % Q
                    if v == t:
                        break
                # edges around the cycle
                edges = [(cycle[i], cycle[(i + 1) % L]) for i in range(L)]
                if L % 2 == 0:
                    m1: Set[Tuple[int, int]] = set()
                    m2: Set[Tuple[int, int]] = set()
                    for i in range(L):
                        u, w = edges[i]
                        e = (u, w) if u < w else (w, u)
                        if i % 2 == 0:
                            m1.add(e)
                        else:
                            m2.add(e)
                    if len(m1) > 0:
                        raw_matchings.append(m1)
                    if len(m2) > 0:
                        raw_matchings.append(m2)
                else:
                    m1: Set[Tuple[int, int]] = set()
                    m2: Set[Tuple[int, int]] = set()
                    m3: Set[Tuple[int, int]] = set()
                    for i in range(L):
                        u, w = edges[i]
                        e = (u, w) if u < w else (w, u)
                        r = i % 3
                        if r == 0:
                            m1.add(e)
                        elif r == 1:
                            m2.add(e)
                        else:
                            m3.add(e)
                    if len(m1) > 0:
                        raw_matchings.append(m1)
                    if len(m2) > 0:
                        raw_matchings.append(m2)
                    if len(m3) > 0:
                        raw_matchings.append(m3)
        # greedy merge matchings when vertex-disjoint
        merged: List[Set[Tuple[int, int]]] = []
        merged_vertices: List[Set[int]] = []
        for m in raw_matchings:
            placed = False
            m_verts = {v for e in m for v in e}
            for i, M in enumerate(merged):
                if merged_vertices[i].isdisjoint(m_verts):
                    # pack into existing matching
                    M.update(m)
                    merged_vertices[i].update(m_verts)
                    placed = True
                    break
            if not placed:
                merged.append(set(m))
                merged_vertices.append(set(m_verts))
        return merged

    def _trim_edges_by_budget(
        self,
        matchings: List[Set[Tuple[int, int]]],
        e_max: Optional[int],
        r_max: Optional[int],
    ) -> Tuple[List[Set[Tuple[int, int]]], List[int]]:
        # Flatten edges with deterministic order, then keep up to e_max edges
        if e_max is None and r_max is None:
            colours = [i % 3 for i in range(len(matchings))]
            return matchings, colours

        # First, optionally cap number of rounds
        m_list = matchings if r_max is None else matchings[: max(0, int(r_max))]

        if e_max is None:
            colours = [i % 3 for i in range(len(m_list))]
            return m_list, colours

        # Build ordered list of (match_idx, edge)
        ordered = []
        for mi, M in enumerate(m_list):
            for e in sorted(M):
                u, v = e
                # prefer longer cyclic distance first (deterministic priority)
                dist = min((v - u) % self.n_qubits, (u - v) % self.n_qubits)
                ordered.append((mi, e, dist))
        # sort by descending distance, then by mi, then lex edge
        ordered.sort(key=lambda t: (-t[2], t[0], t[1]))

        # Select first e_max edges respecting per-matching independence (already satisfied)
        keep_counts = [0] * len(m_list)
        kept_edges_per_m = [set() for _ in range(len(m_list))]
        kept_total = 0
        for mi, e, _ in ordered:
            if kept_total >= int(e_max):
                break
            kept_edges_per_m[mi].add(e)
            keep_counts[mi] += 1
            kept_total += 1

        # Remove empty matchings
        trimmed: List[Set[Tuple[int, int]]] = []
        for mi, edges in enumerate(kept_edges_per_m):
            if len(edges) > 0:
                trimmed.append(edges)
        colours = [i % 3 for i in range(len(trimmed))]
        return trimmed, colours

    def _build_ec3_schedule(
        self, Q: int, S_pos: List[int], r_max: Optional[int], e_max: Optional[int]
    ) -> Tuple[List[Set[Tuple[int, int]]], List[int]]:
        merged = self._decompose_circulant_to_matchings(Q=Q, S_pos=S_pos)
        # optional trimming for budgets
        matchings, colours = self._trim_edges_by_budget(merged, e_max=e_max, r_max=r_max)
        return matchings, colours

    def _apply_ra(self, angle: float, wire: int) -> None:
        if self.ra_axis == "X":
            qml.RX(phi=angle, wires=wire)
        else:
            qml.RY(phi=angle, wires=wire)

    def _window_indices(self, F: int, layer_idx: int) -> List[int]:
        # layer_idx is 1-based
        Q = self.n_qubits
        is_A = (layer_idx % 2 == 1)
        lp = (layer_idx + 1) // 2 if is_A else layer_idx // 2
        a = self._aA if is_A else self._aB
        b = self._bA if is_A else self._bB
        a_mod = a % F
        idxs: List[int] = []
        base_shift = (lp - 1) * Q
        for j in range(Q):
            base = base_shift + j
            f_idx = (a_mod * base + b) % F
            idxs.append(int(f_idx))
        return idxs

    # ---------------------- main circuit builder ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        The input x is a single sample of shape (F,), here F=80 after PCA, normalized in [0,1].
        The construction is independent of n_qubits and adapts dynamically.

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        Q = self.n_qubits
        F = int(x.shape[0])

        # number of interleaved passes covering features
        L_pass = (F + Q - 1) // Q  # ceil(F/Q)
        T = 2 * L_pass

        kappa = self.kappa_const

        for layer in range(1, T + 1):
            # Build affine window mapping for this layer
            f_idxs = self._window_indices(F=F, layer_idx=layer)

            # Strict linear single-qubit encodings E_l(x)
            for j in range(Q):
                val = float(x[f_idxs[j]])
                self._apply_ra(angle=self.single_qubit_scale * kappa * val, wire=j)
                qml.RZ(phi=self.rz_scale * kappa * val, wires=j)

            # Local basis "FFT-like" spreading via H^⊗Q
            for j in range(Q):
                qml.Hadamard(wires=j)

            # Apply EC3 tri-colour schedule: ZZ / ZX / XZ
            for mi, M in enumerate(self.matchings):
                colour = self.colours[mi]  # 0->ZZ, 1->ZX, 2->XZ
                for (u, v) in sorted(M):
                    fu = f_idxs[u]
                    fv = f_idxs[v]
                    xu = float(x[fu])
                    xv = float(x[fv])
                    if colour == 0:
                        # ZZ: +x_u + x_v
                        ang = self.two_qubit_scale * kappa * (xu + xv)
                        qml.IsingZZ(phi=ang, wires=[u, v])
                    elif colour == 1:
                        # ZX: +x_u - x_v (basis change on v)
                        ang = self.two_qubit_scale * kappa * (xu - xv)
                        qml.Hadamard(wires=v)
                        qml.IsingZZ(phi=ang, wires=[u, v])
                        qml.Hadamard(wires=v)
                    else:
                        # XZ: -x_u + x_v (basis change on u)
                        ang = self.two_qubit_scale * kappa * (-xu + xv)
                        qml.Hadamard(wires=u)
                        qml.IsingZZ(phi=ang, wires=[u, v])
                        qml.Hadamard(wires=u)
