import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, Sequence, Tuple, Dict
import pennylane as qml


class OMFAEv12FeatureMap(BaseFeatureMap):
    """OMFAE v1.2: Orthogonal Multi-Frequency Angle Encoding with Dataset-Calibrated Scaling
    and Stratified Device-Independent Mapping.

    Deterministic, non-trainable linear encoding based on an orthonormal DCT-II basis.
    Angles are dataset-calibrated via per-index percentile statistics when provided.

    Args:
        n_qubits (int): number of qubits (works for any Q; evaluated at Q=10 in benchmarks).
        theta_target (float, optional): target half-angle used for per-frequency scaling. Defaults to 0.8.
        frequencies (Optional[Sequence[int]], optional): list of integer frequency multipliers. Defaults to (1, 2, 4).
        layers (Optional[int], optional): number of re-uploading macro-layers. If None, set to ceil(N/(2*Q*|F|)).
        entangler (str, optional): entangler choice in {"E0","E1","E2"}. Defaults to "E1".
        ring (bool, optional): if True and applicable, use periodic pairing in complementary entangler. Defaults to True.
        calibration_p99 (Optional[np.ndarray], optional): per-index 99th percentile |DCT coeff|, shape (N,).
            If None, a deterministic heuristic is used.

    Notes:
        - Input x is a 1D array. The feature map builds its internal tables lazily for the first
          encountered input dimension N and caches them for reuse.
        - No measurements are performed in this feature map.
    """

    # fixed, non-essential numeric constants
    _LAMBDA_MIN: float = 1e-3
    _LAMBDA_MAX_BASE: float = 3.0  # effective max is _LAMBDA_MAX_BASE / f
    _NUM_BANDS: int = 3

    def __init__(
        self,
        n_qubits: int,
        theta_target: float = 0.8,
        frequencies: Optional[Sequence[int]] = None,
        layers: Optional[int] = None,
        entangler: str = "E1",
        ring: bool = True,
        calibration_p99: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta_target: float = float(theta_target)
        self.user_layers: Optional[int] = int(layers) if layers is not None else None
        self.entangler: str = entangler.upper()
        if self.entangler not in ("E0", "E1", "E2"):
            self.entangler = "E1"
        self.ring: bool = bool(ring)

        # frequency set
        if frequencies is None:
            self._frequencies: Tuple[int, ...] = (1, 2, 4)
        else:
            self._frequencies = tuple(int(f) for f in frequencies if int(f) > 0)
            if len(self._frequencies) == 0:
                self._frequencies = (1, 2, 4)

        # optional dataset calibration (will be validated against input dimension lazily)
        self._user_p99: Optional[np.ndarray] = None if calibration_p99 is None else np.asarray(calibration_p99, dtype=float).ravel()

        # lazy caches dependent on input dimension N
        self._N: Optional[int] = None
        self._C: Optional[np.ndarray] = None  # DCT-II orthonormal matrix (N x N)
        self._p99: Optional[np.ndarray] = None  # shape (N,)
        self._bands: Optional[np.ndarray] = None  # band assignment per index (0..B-1), shape (N,)
        self._band_lists: Optional[Tuple[np.ndarray, ...]] = None  # indices per band (tuples of arrays)
        self._L: Optional[int] = None
        self._T: Optional[int] = None  # total sublayers = len(freqs) * L
        self._map_rx: Optional[np.ndarray] = None  # (T, Q) indices in 0..N-1
        self._map_rz: Optional[np.ndarray] = None  # (T, Q) indices in 0..N-1
        self._lambda_by_f: Optional[Dict[int, np.ndarray]] = None  # freq -> (N,)

    # ---------------------- helpers ----------------------
    @staticmethod
    def _dct_ortho_matrix(n: int) -> np.ndarray:
        """Return n x n orthonormal DCT-II matrix."""
        M = np.zeros((n, n), dtype=float)
        factor = math.pi / n
        c0 = math.sqrt(1.0 / n)
        ck = math.sqrt(2.0 / n)
        for k in range(n):
            c = c0 if k == 0 else ck
            for t in range(n):
                M[k, t] = c * math.cos(factor * (t + 0.5) * k)
        return M

    @staticmethod
    def _smallest_coprime_shift(n: int) -> int:
        """Smallest integer s>1 with gcd(s, n)=1."""
        for s in range(2, max(4, n + 1)):
            if math.gcd(s, n) == 1:
                return s
        return 3

    def _heuristic_p99(self, N: int) -> np.ndarray:
        """Deterministic heuristic for p99 when calibration stats are not provided.
        Produces larger values for low DCT indices and smaller for higher ones.
        """
        i = np.arange(N, dtype=float)
        # DC component larger, others decay smoothly; floor to avoid zeros
        p = 1.2 / (0.25 + 4.0 * (i / max(1.0, N - 1))) + 0.02
        p[0] = 4.0
        return p

    def _prepare_calibration(self, N: int) -> np.ndarray:
        """Validate or construct p99 of shape (N,)."""
        if self._user_p99 is None:
            return self._heuristic_p99(N)
        if self._user_p99.size == N:
            p = self._user_p99.copy()
        elif self._user_p99.size > N:
            p = self._user_p99[:N].copy()
        else:
            # pad by repeating the last value deterministically
            tail = np.full(N - self._user_p99.size, float(self._user_p99[-1]), dtype=float)
            p = np.concatenate([self._user_p99, tail], axis=0)
        # ensure strictly positive
        p = np.maximum(p, 1e-9)
        return p

    def _bands_from_energy(self, energy: np.ndarray, B: int) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """Compute band assignments (0..B-1) by sorting energy descending into B equal-size groups."""
        N = energy.size
        order = np.argsort(-energy)  # descending
        bands = np.empty(N, dtype=int)
        sizes = [N // B + (1 if r < (N % B) else 0) for r in range(B)]
        start = 0
        band_lists = []
        for b in range(B):
            end = start + sizes[b]
            idxs = order[start:end]
            bands[idxs] = b
            band_lists.append(idxs)
            start = end
        return bands, tuple(band_lists)

    def _build_lambda_tables(self, p99: np.ndarray) -> Dict[int, np.ndarray]:
        """Build per-frequency scaling arrays lambda_f(i) with clipping."""
        tables: Dict[int, np.ndarray] = {}
        for f in self._frequencies:
            lam = self.theta_target / (float(f) * p99)
            lam = np.clip(lam, self._LAMBDA_MIN, self._LAMBDA_MAX_BASE / float(f))
            tables[int(f)] = lam
        return tables

    def _build_mapping(self, N: int, Q: int, T: int, band_lists: Tuple[np.ndarray, ...]) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministic stratified round-robin mapping with coprime wrap shift.
        Returns (map_rx, map_rz) each of shape (T, Q) with indices in [0, N).
        """
        B = max(1, sum(1 for bl in band_lists if bl.size > 0))
        nonempty = [bl for bl in band_lists if bl.size > 0]
        band_sizes = [bl.size for bl in nonempty]
        # per-band pointers and wrap offsets
        pos = [0 for _ in range(B)]
        wrap = [0 for _ in range(B)]
        start_off = [0 for _ in range(B)]
        S_shift = self._smallest_coprime_shift(N)

        def pop_from_band(b: int) -> int:
            size = band_sizes[b]
            # rotate within this band's index list with wrap offset
            idx_list = nonempty[b]
            out = int(idx_list[(start_off[b] + pos[b]) % size])
            pos[b] += 1
            if pos[b] >= size:
                pos[b] = 0
                wrap[b] += 1
                # shift start offset by S_shift modulo band size
                start_off[b] = (start_off[b] + S_shift) % size
            return out

        map_rx = np.empty((T, Q), dtype=int)
        map_rz = np.empty((T, Q), dtype=int)
        turn = 0  # round-robin across bands
        for t in range(T):
            for q in range(Q):
                b = turn % B
                map_rx[t, q] = pop_from_band(b)
                turn += 1
            for q in range(Q):
                b = turn % B
                map_rz[t, q] = pop_from_band(b)
                turn += 1
        return map_rx, map_rz

    def _ensure_initialized(self, N: int) -> None:
        """Initialize all structures for input dimension N if not cached or if N changed."""
        if self._N == N and self._C is not None:
            return
        self._N = N
        self._C = self._dct_ortho_matrix(N)
        self._p99 = self._prepare_calibration(N)
        # energy proxy for banding: use p99 (monotone with typical energy)
        self._bands, self._band_lists = self._bands_from_energy(self._p99, self._NUM_BANDS)

        Q = self.n_qubits
        Fset_len = len(self._frequencies)
        if self.user_layers is None:
            self._L = max(1, math.ceil(N / (2 * Q * Fset_len)))
        else:
            self._L = max(1, int(self.user_layers))
        self._T = Fset_len * int(self._L)
        self._map_rx, self._map_rz = self._build_mapping(N, Q, self._T, self._band_lists)
        self._lambda_by_f = self._build_lambda_tables(self._p99)

    # ---------------------- main circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of OMFAE v1.2 feature map.

        Args:
            x (np.ndarray): input data shape is (N,).
        """
        x = np.asarray(x, dtype=float).ravel()
        N = x.size
        Q = self.n_qubits

        # lazy initialization for dimension-specific resources
        self._ensure_initialized(N)
        assert self._C is not None and self._lambda_by_f is not None
        assert self._map_rx is not None and self._map_rz is not None and self._T is not None

        # orthonormal DCT-II projection
        y = self._C @ x  # shape (N,)

        # iterate sublayers (multi-frequency re-uploading)
        Fset = self._frequencies
        T = int(self._T)
        for t in range(T):
            f = int(Fset[t % len(Fset)])
            lam = self._lambda_by_f[f]  # shape (N,)

            # single-qubit rotations: RZ(beta) then RX(alpha)
            for q in range(Q):
                i_rx = int(self._map_rx[t, q])
                i_rz = int(self._map_rz[t, q])
                alpha = float(lam[i_rx] * y[i_rx])
                beta = float(lam[i_rz] * y[i_rz])
                qml.RZ(phi=beta, wires=q)
                qml.RX(phi=alpha, wires=q)

            # entanglers
            if self.entangler == "E0" or Q < 2:
                continue

            if self.entangler in ("E1", "E2"):
                # brickwork CZ: alternate parity by sublayer index
                parity = t % 2
                start = 0 if parity == 0 else 1
                for i in range(start, Q - 1, 2):
                    qml.CZ(wires=[i, i + 1])

                if self.entangler == "E2" and Q >= 4:
                    # complementary long-range matching
                    half = Q // 2
                    if Q % 2 == 0:
                        for i in range(half):
                            a = i
                            b = (i + half) % Q
                            if self.ring or abs(a - b) > 1:
                                qml.CZ(wires=[a, b])
                    else:
                        # for odd Q, pair i with i+half+1 modulo Q for i in 0..half-1
                        for i in range(Q // 2):
                            a = i
                            b = (i + half + 1) % Q
                            if self.ring or abs(a - b) > 1:
                                qml.CZ(wires=[a, b])
