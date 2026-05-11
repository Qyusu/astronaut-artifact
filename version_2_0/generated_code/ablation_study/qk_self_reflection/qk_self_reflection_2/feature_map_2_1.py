import numpy as np
import pennylane as qml
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PZZMTFeatureMap(BaseFeatureMap):
    """PZZ‑MT: Pairwise‑ZZ–Mixed, Multi‑Scale, Triple‑Axis Feature Map

    Deterministic, data-reuploading-free kernel feature map with:
      - Ancilla mixer: H^m · (single RZ) · (pairwise IsingZZ) · H^m
      - Double application of a controlled work-unitary C-U(x)
      - Per-work-qubit RX–RZ–RY triple with linear angles from sparse, ±1 projections
      - Three-round deterministic CZ entanglement with circulant expander

    All projections are linear functionals of x. The construction is deterministic
    and scales to any number of qubits.

    Args:
        n_qubits (int): total number of qubits (ancilla + work)
        layers (int, optional): number of work-unitary layers L. Defaults to 5.
        ancilla_qubits (Optional[int], optional): number of ancilla qubits m.
            If None, chosen to keep work qubits around >=8 when possible. Defaults to None.
        fanin_local (int, optional): local-window sparsity f_s. Defaults to 3.
        fanin_global (int, optional): global-stride sparsity f_l. Defaults to 10.
        fanin_w (int, optional): ancilla single-phase sparsity f_w. Defaults to 8.
        fanin_v (int, optional): ancilla pairwise-phase sparsity f_v. Defaults to 10.
        eta (float, optional): RX angle scale η. Defaults to np.pi/2.
        gamma (float, optional): RZ angle scale γ. Defaults to np.pi.
        kappa (float, optional): RY angle scale κ. Defaults to np.pi/np.sqrt(2).
        delta1 (float, optional): single-ancilla RZ scale δ1. Defaults to np.pi/3.
        delta2 (float, optional): pairwise-ancilla IsingZZ scale δ2. Defaults to np.pi/6.
        circulant_r (Optional[int], optional): expander shift r (co-prime w.r.t Q). If None,
            chosen deterministically from sqrt(Q). Defaults to None.

    Notes:
        - Input x is assumed to have shape (80,) and entries in [0,1]. If not, it is
          padded/truncated deterministically to 80 for projection dot products.
        - No trainable parameters; all gates depend linearly on x.
    """

    # Fixed design constants (do not expose as __init__ args)
    _N_FEATURES_DEFAULT: int = 80
    _HADAMARD_SIZE: int = 128  # smallest power-of-two >= 128
    _PALEY_P: int = 127  # prime for Legendre/Paley sequence
    _ALPHA: int = 7
    _BETa: int = 11  # intentionally mixed-case name to avoid clash with math beta
    _GAMMA_AXIS: Tuple[int, int, int] = (13, 29, 47)  # per-axis start offsets (X,Z,Y)
    _U1: int = 5  # permutation offset multiplier for head index
    _U2: int = 9  # permutation offset multiplier for layer index
    _EPS_IRR: float = 1e-6 * np.pi  # tiny irrational-like perturbation for RX scale

    def __init__(
        self,
        n_qubits: int,
        layers: int = 5,
        ancilla_qubits: Optional[int] = None,
        fanin_local: int = 3,
        fanin_global: int = 10,
        fanin_w: int = 8,
        fanin_v: int = 10,
        eta: float = np.pi / 2,
        gamma: float = np.pi,
        kappa: float = np.pi / np.sqrt(2.0),
        delta1: float = np.pi / 3.0,
        delta2: float = np.pi / 6.0,
        circulant_r: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.N: int = self._N_FEATURES_DEFAULT

        # choose ancilla qubits deterministically if not provided
        if ancilla_qubits is None:
            # aim to keep Q >= min(8, n_qubits-1) when possible
            q_target = min(max(8, n_qubits - 4), n_qubits - 1)
            m = max(1, n_qubits - q_target)
        else:
            m = max(1, int(ancilla_qubits))
        m = min(m, max(1, n_qubits - 1))  # at least 1 work qubit
        self.m: int = m
        self.Q: int = self.n_qubits - self.m  # work qubits

        # sparsity fan-ins
        self.f_s: int = max(1, int(fanin_local))
        self.f_l: int = max(1, int(fanin_global))
        self.f_w: int = max(1, int(fanin_w))
        self.f_v: int = max(1, int(fanin_v))

        # scales
        self.eta: float = float(eta) + self._EPS_IRR
        self.gamma: float = float(gamma)
        self.kappa: float = float(kappa)
        self.delta1: float = float(delta1)
        self.delta2: float = float(delta2)

        # expander shift r (co-prime with Q)
        self.circulant_r: Optional[int] = None
        if self.Q >= 3:
            if circulant_r is None:
                r0 = max(2, int(np.floor(np.sqrt(self.Q))))
                self.circulant_r = self._co_prime_shift(self.Q, r0)
            else:
                self.circulant_r = self._co_prime_shift(self.Q, int(circulant_r))

        # Precompute deterministic ±1 templates (Walsh and Paley) and sparse projections
        self._walsh: np.ndarray = self._build_hadamard(self._HADAMARD_SIZE)
        self._paley: np.ndarray = self._build_paley_sequence(self._PALEY_P)

        # Deterministic seed (offset) for support selection; may rotate to ensure coverage
        self._seed_offset: int = 0

        # Build projection banks: t (X), s (Z), u (Y) for shape (L, Q, N)
        # plus ancilla single rows w[a] and pairwise rows v[(a,b)]
        self._build_all_projections_with_coverage()

    # -------------------------- Public API --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PZZ‑MT quantum circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Partition wires: ancillas [0..m-1], work [m..n_qubits-1]
        anc_wires = list(range(self.m))
        work_wires = list(range(self.m, self.m + self.Q))

        # Prepare input vector to length N deterministically
        xN = self._prepare_x(x)

        # Precompute angles for work-unitary per layer and qubit
        # Shapes: (L, Q)
        angles_X = self.eta * self._proj_dot(self._t_rows, xN)
        angles_Z = self.gamma * self._proj_dot(self._s_rows, xN)
        angles_Y = self.kappa * self._proj_dot(self._u_rows, xN)

        # Precompute ancilla mixer phases
        phi_single = [self.delta1 * float(np.dot(w, xN)) for w in self._w_rows]
        chi_pair: Dict[Tuple[int, int], float] = {}
        for (a, b), v in self._v_rows.items():
            chi_pair[(a, b)] = self.delta2 * float(np.dot(v, xN))

        # Define the controlled work-unitary per head k
        def work_unitary_for_head(k: int) -> None:
            for l in range(self.layers):
                # single-qubit triple rotations on each work qubit
                for q in range(self.Q):
                    qwire = work_wires[q]
                    qml.RX(phi=float(angles_X[l, q]), wires=qwire)
                    qml.RZ(phi=float(angles_Z[l, q]), wires=qwire)
                    qml.RY(phi=float(angles_Y[l, q]), wires=qwire)

                # Three deterministic CZ rounds with interleaved permutations
                # Round 1: ring with rotation offset off1
                off1 = (k * self._U1 + l * self._U2) % max(1, self.Q)
                self._apply_cz_pairs(self._ring_pairs(self.Q, shift=1, offset=off1), work_wires)

                # Round 2: distance-2 ring with offset off2
                off2 = (k * self._U1 + l * self._U2 + 3) % max(1, self.Q)
                self._apply_cz_pairs(self._ring_pairs(self.Q, shift=2, offset=off2), work_wires)

                # Round 3: circulant expander with shifts S = {r, floor(Q/2)} (and their negatives)
                off3 = (k * self._U1 + l * self._U2 + 7) % max(1, self.Q)
                r = self.circulant_r if self.circulant_r is not None else 1
                shifts = []
                if self.Q >= 3:
                    shifts = [r]
                    half = self.Q // 2
                    if half not in (0, 1, r) and half < self.Q:
                        shifts.append(half)
                self._apply_cz_pairs(self._circulant_pairs(self.Q, shifts=shifts, offset=off3), work_wires)

        # Helper to apply controlled version for a specific head k
        def controlled_work_unitary(k: int) -> None:
            # control values from bits of k on ancilla wires (LSB-first)
            bits = [(k >> i) & 1 == 1 for i in range(self.m)]

            def apply_fun() -> None:
                work_unitary_for_head(k)

            qml.ctrl(apply_fun, control=anc_wires, control_values=bits)()

        # First C-U(x)
        for k in range(1 << self.m):
            controlled_work_unitary(k)

        # Ancilla mixer M(x)
        for a in range(self.m):
            qml.Hadamard(wires=anc_wires[a])
        for a in range(self.m):
            qml.RZ(phi=float(phi_single[a]), wires=anc_wires[a])
        for (a, b), theta in chi_pair.items():
            qml.IsingZZ(phi=float(theta), wires=[anc_wires[a], anc_wires[b]])
        for a in range(self.m):
            qml.Hadamard(wires=anc_wires[a])

        # Second C-U(x)
        for k in range(1 << self.m):
            controlled_work_unitary(k)

    # ----------------------- Projection construction -----------------------
    def _prepare_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).ravel()
        if x.size == self.N:
            return x
        if x.size > self.N:
            return x[: self.N]
        out = np.zeros(self.N, dtype=float)
        out[: x.size] = x
        return out

    def _proj_dot(self, rows: np.ndarray, xN: np.ndarray) -> np.ndarray:
        # rows shape: (L, Q, N); returns (L, Q)
        L, Q, N = rows.shape
        return rows.reshape(L * Q, N).dot(xN).reshape(L, Q)

    def _build_all_projections_with_coverage(self) -> None:
        # Attempt seeds until every feature index has nonzero coverage across all axes
        for seed in range(self.N):
            self._seed_offset = seed
            self._t_rows, self._s_rows, self._u_rows = self._build_triple_axis_rows()
            coverage = self._coverage_counts(self._t_rows, self._s_rows, self._u_rows)
            if np.all(coverage > 0):
                break
        # Ancilla single and pairwise rows
        self._w_rows = self._build_ancilla_single_rows()
        self._v_rows = self._build_ancilla_pair_rows(self._w_rows)

    def _build_triple_axis_rows(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        L, Q, N = self.layers, self.Q, self.N
        t_rows = np.zeros((L, Q, N), dtype=float)  # X
        s_rows = np.zeros((L, Q, N), dtype=float)  # Z
        u_rows = np.zeros((L, Q, N), dtype=float)  # Y

        # Disjointness per slot: construct X then Z then Y with adjusted starts
        for l in range(L):
            for q in range(Q):
                # X axis
                bank_x = 'local' if ((q + l + 0) % 2 == 0) else 'global'
                start_x = (self._ALPHA * q + self._BETa * l + self._GAMMA_AXIS[0] + self._seed_offset) % N
                row_idx_x = (l * Q + q)  # deterministic index
                t = self._select_sparse(self._template_row(row_idx_x, axis=0), start=start_x,
                                        f=(self.f_s if bank_x == 'local' else self.f_l), mode=bank_x)

                # Z axis (ensure minimal overlap with X)
                bank_z = 'local' if ((q + l + 1) % 2 == 0) else 'global'
                start_z = (self._ALPHA * q + self._BETa * l + self._GAMMA_AXIS[1] + self._seed_offset) % N
                row_idx_z = (l * Q + q + 97)  # offset to change template row
                s = self._select_sparse_disjoint(
                    base_row=self._template_row(row_idx_z, axis=1),
                    start=start_z,
                    f=(self.f_s if bank_z == 'local' else self.f_l),
                    mode=bank_z,
                    avoid_support=self._support_indices(t),
                )

                # Y axis (ensure minimal overlap with X and Z)
                bank_y = 'local' if ((q + l + 2) % 2 == 0) else 'global'
                start_y = (self._ALPHA * q + self._BETa * l + self._GAMMA_AXIS[2] + self._seed_offset) % N
                row_idx_y = (l * Q + q + 193)
                avoid = self._support_indices(t) | self._support_indices(s)
                u = self._select_sparse_disjoint(
                    base_row=self._template_row(row_idx_y, axis=2),
                    start=start_y,
                    f=(self.f_s if bank_y == 'local' else self.f_l),
                    mode=bank_y,
                    avoid_support=avoid,
                )

                t_rows[l, q, :] = t
                s_rows[l, q, :] = s
                u_rows[l, q, :] = u

        return t_rows, s_rows, u_rows

    def _coverage_counts(self, t_rows: np.ndarray, s_rows: np.ndarray, u_rows: np.ndarray) -> np.ndarray:
        N = self.N
        cov = np.zeros(N, dtype=int)
        for arr in (t_rows, s_rows, u_rows):
            supp = np.any(np.abs(arr) > 0, axis=(0, 1))
            cov += supp.astype(int)
        return cov

    def _build_ancilla_single_rows(self) -> List[np.ndarray]:
        rows = []
        for a in range(self.m):
            start = (17 * a + 31 * (a + 1) + self._seed_offset) % self.N
            row_idx = 257 + 11 * a  # distinct template row indices
            w = self._select_sparse(
                self._template_row(row_idx, axis=3), start=start, f=self.f_w, mode='global'
            )
            rows.append(w)
        return rows

    def _build_ancilla_pair_rows(self, w_rows: List[np.ndarray]) -> Dict[Tuple[int, int], np.ndarray]:
        pairs: Dict[Tuple[int, int], np.ndarray] = {}
        for a in range(self.m):
            for b in range(a + 1, self.m):
                wa = w_rows[a]
                wb = w_rows[b]
                supp_a = self._support_indices(wa)
                supp_b = self._support_indices(wb)
                inter = supp_a & supp_b
                symdiff = (supp_a | supp_b) - inter
                # Build candidate (index, sign)
                cand_idx: List[int] = []
                cand_sign: List[int] = []
                for i in sorted(symdiff):
                    cand_idx.append(i)
                    # inherit sign from the nonzero parent
                    sgn = 0
                    if abs(wa[i]) > 0:
                        sgn = int(np.sign(wa[i]))
                    elif abs(wb[i]) > 0:
                        sgn = int(np.sign(wb[i]))
                    cand_sign.append(1 if sgn >= 0 else -1)
                for i in sorted(inter):
                    prod = int(np.sign(wa[i])) * int(np.sign(wb[i]))
                    cand_idx.append(i)
                    cand_sign.append(1 if prod >= 0 else -1)
                # Deterministic subsample to fan-in f_v
                if len(cand_idx) == 0:
                    vec = np.zeros(self.N, dtype=float)
                else:
                    idx_sel = self._deterministic_subsample(cand_idx, target=self.f_v)
                    vec = np.zeros(self.N, dtype=float)
                    val = 1.0 / float(len(idx_sel))
                    for i in idx_sel:
                        j = cand_idx[i]
                        vec[j] = val * float(cand_sign[i])
                pairs[(a, b)] = vec
        return pairs

    # ----------------------- Deterministic templates -----------------------
    def _build_hadamard(self, n: int) -> np.ndarray:
        assert (n & (n - 1)) == 0 and n > 0, "Hadamard size must be power of two"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H  # values in {+1,-1}

    def _build_paley_sequence(self, p: int) -> np.ndarray:
        # Legendre symbol sequence length p
        # a[0] set to +1 to keep ±1 alphabet
        seq = np.ones(p, dtype=int)
        for i in range(1, p):
            # Legendre symbol (i|p) using Euler's criterion
            seq[i] = 1 if pow(i, (p - 1) // 2, p) == 1 else -1
        return seq

    def _template_row(self, idx: int, axis: int) -> np.ndarray:
        # Interleave Walsh rows and circularly shifted Paley sequence
        # to obtain a deterministic low-coherence family
        if idx % 2 == 0:
            w_idx = idx % self._walsh.shape[0]
            row = self._walsh[w_idx, : self.N]
        else:
            shift = idx % self._PALEY_P
            pal = np.roll(self._paley, shift)
            # tile/trim to length N deterministically
            reps = int(np.ceil(self.N / pal.size))
            tiled = np.tile(pal, reps)[: self.N]
            row = tiled
        # Ensure type float and values ±1
        return row.astype(float)

    # ----------------------- Sparse selection utilities -----------------------
    def _select_sparse(self, base_row: np.ndarray, start: int, f: int, mode: str) -> np.ndarray:
        N = self.N
        f = max(1, min(int(f), N))
        indices = self._pick_indices(N=N, start=start, f=f, mode=mode)
        vec = np.zeros(N, dtype=float)
        val = 1.0 / float(len(indices))
        for i in indices:
            sign = 1.0 if base_row[i % base_row.size] >= 0 else -1.0
            vec[i] = val * sign
        return vec

    def _select_sparse_disjoint(
        self,
        base_row: np.ndarray,
        start: int,
        f: int,
        mode: str,
        avoid_support: set,
    ) -> np.ndarray:
        N = self.N
        f = max(1, min(int(f), N))
        # try up to N rotations to reduce overlap
        for rot in range(N):
            indices = self._pick_indices(N=N, start=(start + rot) % N, f=f, mode=mode)
            if len(set(indices) & avoid_support) == 0:
                break
        vec = np.zeros(N, dtype=float)
        val = 1.0 / float(len(indices))
        for i in indices:
            sign = 1.0 if base_row[i % base_row.size] >= 0 else -1.0
            vec[i] = val * sign
        return vec

    def _pick_indices(self, N: int, start: int, f: int, mode: str) -> List[int]:
        if mode == 'local':
            return [int((start + j) % N) for j in range(f)]
        # global: equispaced with collision resolution
        step = max(1, N // f)
        idxs: List[int] = []
        cur = int(start % N)
        seen = set()
        while len(idxs) < f:
            if cur not in seen:
                idxs.append(cur)
                seen.add(cur)
            cur = (cur + step) % N
            if len(seen) < f and cur in seen:
                # adjust step deterministically
                step = (step + 1) % N or 1
        return idxs

    def _support_indices(self, vec: np.ndarray) -> set:
        return set(np.nonzero(np.abs(vec) > 0)[0].tolist())

    def _deterministic_subsample(self, items: List[int], target: int) -> List[int]:
        n = len(items)
        if n <= target:
            return list(range(n))
        step = max(1, n // target)
        sel = [(j * step) % n for j in range(target)]
        # Ensure uniqueness
        out: List[int] = []
        seen = set()
        for s in sel:
            if s not in seen:
                out.append(s)
                seen.add(s)
        # fill remaining if collisions
        i = 0
        while len(out) < target:
            if i not in seen:
                out.append(i)
                seen.add(i)
            i += 1
        return out

    # ----------------------- Entanglement utilities -----------------------
    def _ring_pairs(self, Q: int, shift: int, offset: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        pairs = []
        for i in range(Q):
            a = (i + offset) % Q
            b = (i + shift + offset) % Q
            if a != b:
                pairs.append((min(a, b), max(a, b)))
        # unique
        pairs = sorted(list(set(pairs)))
        return pairs

    def _circulant_pairs(self, Q: int, shifts: List[int], offset: int) -> List[Tuple[int, int]]:
        if Q < 2 or len(shifts) == 0:
            return []
        edges = set()
        for s in shifts:
            s = int(abs(s)) % Q
            if s in (0,):
                continue
            for i in range(Q):
                a = (i + offset) % Q
                b = (i + s + offset) % Q
                if a == b:
                    continue
                edge = (min(a, b), max(a, b))
                edges.add(edge)
                # also add negative shift implicitly by iterating all i
        return sorted(list(edges))

    def _apply_cz_pairs(self, pairs: List[Tuple[int, int]], work_wires: List[int]) -> None:
        for a, b in pairs:
            qa = work_wires[a]
            qb = work_wires[b]
            qml.CZ(wires=[qa, qb])

    def _co_prime_shift(self, Q: int, r0: int) -> int:
        if Q <= 2:
            return 1
        r = max(1, r0)
        for k in range(Q):
            cand = ((r + k) % Q) or 1
            if np.gcd(cand, Q) == 1 and cand not in (1, Q - 1):
                return cand
        return 1
