import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, pi
from typing import Dict, Tuple, List


class TDECRiKRMFeatureMap(BaseFeatureMap):
    """TDE-CRi-KRM: Triad Double-Echo with Sparse CR Interleave and Kerdock/RM masks.

    Deterministic, linear-in-x feature map implementing:
      - Gray/triad uploads (RX/RY/RZ)
      - Double-echo structure
      - Sparse CR interleave with long-range fraction
      - Deterministic mask composition using Kerdock-like quadratic forms, Reed–Muller linear forms, and cyclic shifts
      - Optional small twirling subgroup averaging on the row masks

    All angles are linear forms in x. The construction is independent of the number of qubits.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of TDE-CRi layers. Default 3.
        theta_cap_single (float, optional): single-qubit upload angle cap. Default 0.9.
        theta_cap_cr (float, optional): controlled-rotation angle cap. Default 0.35.
        f_cr_long (float, optional): fraction of CR edges made long-range. Default 0.35.
        g_twirled (int, optional): size of cyclic twirling subgroup for mask averaging. Default 5.
        resist_dequantization (bool, optional): set to True to use defaults that resist factorability. Default True.
    """

    # Fixed design constants (kept internal by design)
    N_FEAT: int = 80
    _WIDTHS: Tuple[int, ...] = (3, 5)
    _DILATIONS: Tuple[int, ...] = (1, 2, 4)
    _EPS: float = 1e-9
    _DCT_FRACTION: float = 0.15  # up to 15% high-frequency diversifiers
    _MU_ROW_FRAC: float = 0.22   # mu-capping surrogate (deterministic selection quota)

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        theta_cap_single: float = 0.9,
        theta_cap_cr: float = 0.35,
        f_cr_long: float = 0.35,
        g_twirled: int = 5,
        resist_dequantization: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.theta_cap_single: float = float(theta_cap_single)
        self.theta_cap_cr: float = float(theta_cap_cr)
        self.f_cr_long: float = float(np.clip(f_cr_long, 0.0, 1.0))
        self.g_twirled: int = max(1, int(g_twirled))
        self.resist_dequantization: bool = bool(resist_dequantization)

        # Precompute deterministic constants used for linear angle computation
        self._build_constants()

    # ---------------------------- deterministic helpers ---------------------------- #
    def _gray(self, i: int) -> int:
        return i ^ (i >> 1)

    def _co_prime_stride(self, n: int, base: int) -> int:
        # smallest stride s >= base with gcd(s, n) == 1
        s = max(1, base)
        while gcd(s, n) != 1:
            s += 1
        return s

    def _circular_dist(self, j: int, c: int, N: int) -> int:
        d = abs(j - c) % N
        return min(d, N - d)

    def _hann_window(self, N: int, center: int, width: int) -> np.ndarray:
        # Circular Hann-like window localized around center with full-width 'width'
        if width <= 1:
            w = np.zeros(N)
            w[center % N] = 1.0
            return w
        w = np.zeros(N, dtype=float)
        half = max(1, width // 2)
        for j in range(N):
            d = self._circular_dist(j, center, N)
            if d <= half:
                # Hann profile on support [-half, half]
                w[j] = 0.5 * (1 + np.cos(pi * d / (half + self._EPS)))
            else:
                w[j] = 0.0
        # normalize L1 to 1 to provide stable magnitude
        s = np.sum(np.abs(w)) + self._EPS
        return w / s

    def _dct_row(self, N: int, k: int) -> np.ndarray:
        # DCT-II row: cos(pi k (j + 0.5) / N)
        j = np.arange(N, dtype=float)
        return np.cos(pi * k * (j + 0.5) / float(N))

    def _boolean_quadratic(self, j: int, A: np.ndarray, lin: np.ndarray, c: int, n_bits: int) -> int:
        # Compute (-1)^{x^T A x + lin^T x + c} over GF(2), x are low n_bits of j
        x = np.array([(j >> b) & 1 for b in range(n_bits)], dtype=int)
        # symmetric quadratic form over GF(2)
        q = 0
        for r in range(n_bits):
            for s in range(r, n_bits):
                q ^= (A[r, s] & (x[r] & x[s]))
        l = 0
        for r in range(n_bits):
            l ^= (lin[r] & x[r])
        val = (q ^ l ^ (c & 1)) & 1
        return 1 if val == 0 else -1

    def _mask_kerdock_like(self, N: int, seed: int) -> np.ndarray:
        # Build Kerdock-like mask using a fixed quadratic Boolean form on 7 bits (covers up to 128)
        n_bits = 7
        rng = (seed * 1315423911) & 0xFFFFFFFF
        # Deterministic symmetric A and linear vector
        A = np.zeros((n_bits, n_bits), dtype=int)
        lin = np.zeros(n_bits, dtype=int)
        for r in range(n_bits):
            for s in range(r, n_bits):
                A[r, s] = ((rng >> ((r + 3 * s) % 29)) & 1)
        for r in range(n_bits):
            lin[r] = ((rng >> ((5 * r + 7) % 27)) & 1)
        c = (rng >> 13) & 1
        m = np.empty(N, dtype=float)
        for j in range(N):
            m[j] = float(self._boolean_quadratic(j, A, lin, c, n_bits))
        return m

    def _mask_reed_muller(self, N: int, seed: int) -> np.ndarray:
        # First-order RM mask: (-1)^{sum_{b in S} bit_b(j)} with deterministic subset S
        n_bits = 7
        subset = [(seed + 2 * b + 1) % n_bits for b in range(3)]  # 3-bit subset
        subset = sorted(set(subset))
        m = np.empty(N, dtype=float)
        for j in range(N):
            bitsum = 0
            for b in subset:
                bitsum ^= ((j >> b) & 1)
            m[j] = 1.0 if bitsum == 0 else -1.0
        return m

    def _mask_shift(self, N: int, shift: int, period: int) -> np.ndarray:
        # Cyclic sign blocks with period
        m = np.empty(N, dtype=float)
        for j in range(N):
            idx = (j + shift) // max(1, period)
            m[j] = 1.0 if (idx % 2) == 0 else -1.0
        return m

    def _compose_masks(self, N: int, seed: int) -> np.ndarray:
        # m = m_K ⊙ m_RM ⊙ m_shift
        mK = self._mask_kerdock_like(N=N, seed=seed)
        mR = self._mask_reed_muller(N=N, seed=seed * 31 + 7)
        # use co-prime period for shift
        period = self._co_prime_stride(n=N, base=13)
        mS = self._mask_shift(N=N, shift=(seed % N), period=period)
        return mK * mR * mS

    def _twirl_row(self, row: np.ndarray, g: int, step: int) -> np.ndarray:
        if g <= 1:
            return row
        acc = np.zeros_like(row, dtype=float)
        for t in range(g):
            acc += np.roll(row, shift=(t * step))
        return acc / float(g)

    def _normalize_row(self, row: np.ndarray) -> np.ndarray:
        # Zero-mean and L2 normalize for stability prior to L1-based cap scaling
        r = row - np.mean(row)
        nrm = np.linalg.norm(r) + self._EPS
        return r / nrm

    def _single_row(self, l: int, q: int, axis_id: int) -> np.ndarray:
        # Construct a deterministic windowed-DCT row with composed ±1 masks and optional twirling
        N = self.N_FEAT
        # centers via Gray mapping and co-prime stride
        stride_c = self._co_prime_stride(n=N, base=1 + 2 * l)
        center = (self._gray(q) * stride_c + 7 * (axis_id + l)) % N
        # widths/dilations
        width = self._WIDTHS[(q + axis_id) % len(self._WIDTHS)] * self._DILATIONS[l % len(self._DILATIONS)]
        # base DCT frequency (co-prime to N preferred)
        k0 = 3 + ((q * 5 + axis_id * 7 + l * 11) % (N - 3))
        if gcd(k0, N) != 1:
            k0 = self._co_prime_stride(n=N, base=k0)
        base = self._hann_window(N=N, center=center, width=width) * self._dct_row(N=N, k=k0)
        # high-frequency diversifier (≤ 15%)
        mix = 0.0
        denom = max(1, int(round(1.0 / self._DCT_FRACTION)))
        if ((l + q + axis_id) % denom) == 0:
            k1 = (k0 * 7 + 5) % N
            if k1 == 0:
                k1 = 1
            if gcd(k1, N) != 1:
                k1 = self._co_prime_stride(n=N, base=k1)
            hf = self._dct_row(N=N, k=k1)
            base = base + 0.5 * hf
            mix = 0.5
        # mask composition
        seed = (l + 1) * 1009 + (q + 1) * 917 + (axis_id + 1) * 613
        mask = self._compose_masks(N=N, seed=seed)
        row = mask * base
        # small twirling subgroup averaging
        step = self._co_prime_stride(n=N, base=13)
        row = self._twirl_row(row=row, g=self.g_twirled, step=step)
        # normalize
        row = self._normalize_row(row)
        return row

    def _cr_row(self, l: int, edge_id: int, long_support: bool) -> np.ndarray:
        # Build a CR row with broader support for long edges; composed masks and twirling
        N = self.N_FEAT
        # Two windows far apart for long support; single moderate window for short
        stride_c = self._co_prime_stride(n=N, base=5 + 3 * l)
        c0 = ((edge_id + 1) * stride_c) % N
        if long_support:
            c1 = (c0 + (N // 2)) % N
            width = max(6, 2 * self._DILATIONS[l % len(self._DILATIONS)] * self._WIDTHS[(edge_id + l) % len(self._WIDTHS)])
            w0 = self._hann_window(N=N, center=c0, width=width)
            w1 = self._hann_window(N=N, center=c1, width=width)
            w = 0.5 * (w0 + w1)
            k = self._co_prime_stride(n=N, base=17 + 3 * edge_id)
        else:
            width = max(4, self._DILATIONS[(edge_id + l) % len(self._DILATIONS)] * self._WIDTHS[(edge_id + l) % len(self._WIDTHS)])
            w = self._hann_window(N=N, center=c0, width=width)
            k = self._co_prime_stride(n=N, base=11 + 5 * edge_id)
        base = w * self._dct_row(N=N, k=k)
        seed = (l + 1) * 1439 + (edge_id + 1) * 2029 + (1 if long_support else 0) * 239
        mask = self._compose_masks(N=N, seed=seed)
        row = mask * base
        step = self._co_prime_stride(n=N, base=19)
        row = self._twirl_row(row=row, g=self.g_twirled, step=step)
        row = self._normalize_row(row)
        return row

    def _l1_cap_scale(self, row: np.ndarray, cap: float) -> float:
        # Scale so that for x in [0,1]^N, |row·x| <= sum(|row|) ≤ cap
        l1 = float(np.sum(np.abs(row))) + self._EPS
        return float(cap / l1)

    def _build_edges_for_layer(self, l: int) -> List[Tuple[int, int, int, bool]]:
        # returns list of (control, target, gate_type_id, long_support)
        # sparse ring + long-range augmentation
        n = self.n_qubits
        ring_nodes = [q for q in range(n) if ((q + l) % 2) == 0]
        ring_edges: List[Tuple[int, int]] = [(q, (q + 1) % n) for q in ring_nodes]
        total_edges = len(ring_edges)
        # number of long-range edges needed
        long_needed = int(np.ceil(self.f_cr_long * max(1, total_edges)))
        used = {tuple(sorted(e)) for e in ring_edges}
        s_long = self._co_prime_stride(n=n, base=max(2, n // 2 - 1))
        long_edges: List[Tuple[int, int]] = []
        for q in ring_nodes:
            e = (q, (q + s_long) % n)
            key = tuple(sorted(e))
            if key not in used:
                used.add(key)
                long_edges.append(e)
                if len(long_edges) >= long_needed:
                    break
        # gate type cycle: 0->CRX, 1->CRY, 2->CRZ
        edges_typed: List[Tuple[int, int, int, bool]] = []
        idx = 0
        for e in ring_edges:
            edges_typed.append((e[0], e[1], (l + idx) % 3, False))
            idx += 1
        for e in long_edges:
            edges_typed.append((e[0], e[1], (l + idx) % 3, True))
            idx += 1
        return edges_typed

    def _build_constants(self) -> None:
        # Precompute single-qubit rows and scales per (layer, axis, qubit)
        # axis_id: 0->X, 1->Y, 2->Z
        self._single_rows: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._single_scales: Dict[Tuple[int, int, int], float] = {}
        for l in range(self.n_layers):
            for a in range(3):
                for q in range(self.n_qubits):
                    r = self._single_row(l=l, q=q, axis_id=a)
                    s = self._l1_cap_scale(row=r, cap=self.theta_cap_single)
                    self._single_rows[(l, a, q)] = r
                    self._single_scales[(l, a, q)] = s
        # Precompute CR edges and their rows/scales
        self._cr_edges: Dict[int, List[Tuple[int, int, int, bool]]] = {}
        self._cr_rows: Dict[Tuple[int, int], np.ndarray] = {}  # (layer, edge_idx) -> row
        self._cr_scales: Dict[Tuple[int, int], float] = {}
        for l in range(self.n_layers):
            edges = self._build_edges_for_layer(l=l)
            self._cr_edges[l] = edges
            for e_idx, (c, t, gate_type, long_sup) in enumerate(edges):
                r = self._cr_row(l=l, edge_id=e_idx + 1, long_support=long_sup)
                s = self._l1_cap_scale(row=r, cap=self.theta_cap_cr)
                self._cr_rows[(l, e_idx)] = r
                self._cr_scales[(l, e_idx)] = s

    # ---------------------------- circuit construction ---------------------------- #
    def _single_angles(self, x: np.ndarray, l: int, q: int) -> Tuple[float, float, float]:
        # thetaX, thetaY, thetaZ for qubit q at layer l
        thetas = []
        for a in range(3):
            r = self._single_rows[(l, a, q)]
            s = self._single_scales[(l, a, q)]
            val = float(s * float(np.dot(r, x)))
            thetas.append(val)
        return thetas[0], thetas[1], thetas[2]

    def _apply_cr_gate(self, gate_type: int, phi: float, control: int, target: int) -> None:
        if gate_type == 0:
            qml.CRX(phi=phi, wires=[control, target])
        elif gate_type == 1:
            qml.CRY(phi=phi, wires=[control, target])
        else:
            qml.CRZ(phi=phi, wires=[control, target])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Input checks and safe casting
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.N_FEAT:
            # If shape mismatch, pad or truncate deterministically (keeps linearity)
            if x.shape[0] < self.N_FEAT:
                pad = np.zeros(self.N_FEAT - x.shape[0], dtype=float)
                x = np.concatenate([x, pad], axis=0)
            else:
                x = x[: self.N_FEAT]

        # Optional initial balancing layer (axis-agnostic superposition)
        for q in range(self.n_qubits):
            qml.H(wires=q)

        # Layers: triad double-echo + CR interleave
        for l in range(self.n_layers):
            # Pre-echo half rotations
            thetas_half: List[Tuple[float, float, float]] = []
            for q in range(self.n_qubits):
                thx, thy, thz = self._single_angles(x=x, l=l, q=q)
                thetas_half.append((0.5 * thx, 0.5 * thy, 0.5 * thz))
                qml.RX(phi=0.5 * thx, wires=q)
                qml.RY(phi=0.5 * thy, wires=q)
                qml.RZ(phi=0.5 * thz, wires=q)

            # Sparse CR interleave (center of echo)
            edges = self._cr_edges[l]
            for e_idx, (c, t, gate_type, long_sup) in enumerate(edges):
                r = self._cr_rows[(l, e_idx)]
                s = self._cr_scales[(l, e_idx)]
                phi = float(s * float(np.dot(r, x)))
                # Alternate orientation by index for asymmetry
                if (e_idx + l) % 2 == 0:
                    self._apply_cr_gate(gate_type=gate_type, phi=phi, control=c, target=t)
                else:
                    self._apply_cr_gate(gate_type=gate_type, phi=phi, control=t, target=c)

            # Post-echo half rotations (inverse order to complete echo)
            for q in range(self.n_qubits):
                thx, thy, thz = thetas_half[q]
                qml.RZ(phi=thz, wires=q)
                qml.RY(phi=thy, wires=q)
                qml.RX(phi=thx, wires=q)
