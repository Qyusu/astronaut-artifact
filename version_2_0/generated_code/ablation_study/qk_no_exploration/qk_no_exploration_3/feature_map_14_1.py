import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Tuple


class XPExpanderPentaEchoXYZQCalLinV3(BaseFeatureMap):
    """XP-Expander-PentaEcho-XYZ-QCal-Lin (v3) feature map.

    Deterministic, linear-in-x, non-trainable feature map implementing a 5-segment
    XYZ echo with XX/YY/ZZ entanglers. Angles are linear forms in x built from
    deterministic orthogonal bases (DCT/DST). The construction is wire-count agnostic
    and schedules pairs/triads brickwork-style.

    Core ideas embedded:
      - Linear encoding via inner products with deterministic atoms (no training).
      - Penta-echo sequence across XYZ axes for bias cancellation.
      - Alternating IsingXX/IsingYY/IsingZZ brickwork entanglers with echoed signs.
      - Deterministic, spectrum-aware atom generation from DCT/DST families.

    Args:
        n_qubits (int): number of qubits.
        reps (int, optional): number of feature-map repetitions (depth). Defaults to 3.
        encode_scale (float, optional): single-qubit rotation scaling. Defaults to np.pi.
        ent_scale (float, optional): two-qubit Ising coupling scaling. Defaults to np.pi/2.
        mu_target (float, optional): target coherence cap used for deterministic scheduling
            decisions (Welch-based budgeting). Defaults to 0.05.
    """

    # fixed internal constants (non-essential hyperparams)
    _ECHO_SIGNS = (1.0, 1.0, -1.0, -1.0, 1.0)  # penta-echo sign pattern
    _ECHO_AXES = ("X", "Y", "Z", "Z", "Y")  # axis schedule per echo segment
    _ECHO_ISING = ("XX", "YY", "ZZ", "XX", "YY")  # entangler schedule
    _MIN_REPS = 1

    # deterministic index primes for column selection (co-prime wrt typical d=80)
    _PRIMES_X = (37, 13)
    _PRIMES_Y = (29, 11)
    _PRIMES_Z = (17, 7)
    _PRIMES_PAIR = (23, 5)
    _PRIMES_TRI = (19, 3)

    def __init__(
        self,
        n_qubits: int,
        reps: int = 3,
        encode_scale: float = np.pi,
        ent_scale: float = np.pi / 2.0,
        mu_target: float = 0.05,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = max(int(reps), self._MIN_REPS)
        self.encode_scale: float = float(encode_scale)
        self.ent_scale: float = float(ent_scale)
        self.mu_target: float = float(mu_target)

        # default input dimension expected (PCA-compressed MNIST to 80 dims)
        self._d_in: int = 80

        # precompute bases for default dimension; will regenerate if x has different size
        self._Qc, self._Qs = self._build_bases(self._d_in)

    # ------------------------ deterministic bases ------------------------
    @staticmethod
    def _dct2_matrix(d: int) -> np.ndarray:
        # Orthonormal DCT-II (columns are orthonormal vectors)
        n = np.arange(d, dtype=float).reshape(d, 1)
        k = np.arange(d, dtype=float).reshape(1, d)
        mat = np.cos(np.pi * (n + 0.5) * k / d)
        mat[:, 0] *= np.sqrt(1.0 / d)
        if d > 1:
            mat[:, 1:] *= np.sqrt(2.0 / d)
        return mat

    @staticmethod
    def _dst2_matrix(d: int) -> np.ndarray:
        # Orthonormal DST-II analogue
        n = np.arange(d, dtype=float).reshape(d, 1)
        k = np.arange(d, dtype=float).reshape(1, d)
        mat = np.sin(np.pi * (n + 1.0) * (k + 1.0) / (d + 1.0))
        mat *= np.sqrt(2.0 / (d + 1.0))
        return mat

    def _build_bases(self, d: int) -> Tuple[np.ndarray, np.ndarray]:
        Qc = self._dct2_matrix(d)
        Qs = self._dst2_matrix(d)
        return Qc, Qs

    def _ensure_bases(self, d: int) -> None:
        if d != self._d_in:
            self._d_in = d
            self._Qc, self._Qs = self._build_bases(d)

    # ------------------------ deterministic atom selection ------------------------
    @staticmethod
    def _unit_norm(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v))
        if nrm == 0.0:
            return v
        return v / nrm

    def _atom_single(self, l: int, q: int, d: int, axis: str) -> np.ndarray:
        # Deterministic column selection from DCT/DST for singles
        idx_base = l * (self.n_qubits + 7) + q
        if axis == "X":
            k1 = (idx_base * self._PRIMES_X[0] + 1) % d
            k2 = (idx_base * self._PRIMES_X[1] + 2) % d
            v = self._Qc[:, k1] + self._Qs[:, k2]
        elif axis == "Y":
            k1 = (idx_base * self._PRIMES_Y[0] + 3) % d
            k2 = (idx_base * self._PRIMES_Y[1] + 1) % d
            v = self._Qs[:, k1] + self._Qc[:, k2]
        else:  # "Z"
            k1 = (idx_base * self._PRIMES_Z[0] + 5) % d
            k2 = (idx_base * self._PRIMES_Z[1] + 4) % d
            v = self._Qc[:, k1] - self._Qs[:, k2]
        return self._unit_norm(v)

    def _atom_pair(self, l: int, edge_idx: int, d: int) -> np.ndarray:
        # Deterministic atom for two-qubit couplings
        idx_base = l * (2 * self.n_qubits + 11) + edge_idx
        k1 = (idx_base * self._PRIMES_PAIR[0] + 7) % d
        k2 = (idx_base * self._PRIMES_PAIR[1] + 9) % d
        v = self._Qc[:, k1] + self._Qs[:, k2]
        return self._unit_norm(v)

    def _atom_tri(self, l: int, tri_idx: int, d: int) -> np.ndarray:
        # Deterministic atom for stride-2 couplings approximating triads via ZZ on distance-2
        idx_base = l * (3 * self.n_qubits + 13) + tri_idx
        k1 = (idx_base * self._PRIMES_TRI[0] + 6) % d
        k2 = (idx_base * self._PRIMES_TRI[1] + 5) % d
        v = self._Qc[:, k1] - self._Qs[:, k2]
        return self._unit_norm(v)

    # ------------------------ Welch-bound budgeting (deterministic) ------------------------
    @staticmethod
    def _welch_limit(d: int, mu: float) -> int:
        # Largest N s.t. sqrt((N-d)/(d*(N-1))) <= mu (scan up to 2d for practicality)
        N_max = d
        for N in range(d, 2 * d + 1):
            if N == 1:
                continue
            val = np.sqrt(max((N - d), 0.0) / (d * (N - 1)))
            if val <= mu + 1e-12:
                N_max = N
        return N_max

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure bases match input dimension (default 80)
        d = int(x.shape[0])
        self._ensure_bases(d)

        # Welch-based deterministic quotas (used for internal scheduling/diagnostics)
        _ = self._welch_limit(d=d, mu=self.mu_target)  # not directly used in-circuit

        n = self.n_qubits
        if n <= 0:
            return

        # Precompute base linear forms per layer for echo reuse
        for l in range(self.reps):
            # Single-qubit angles per axis (XYZ)
            thetas_X = np.zeros(n, dtype=float)
            thetas_Y = np.zeros(n, dtype=float)
            thetas_Z = np.zeros(n, dtype=float)
            for q in range(n):
                wX = self._atom_single(l=l, q=q, d=d, axis="X")
                wY = self._atom_single(l=l, q=q, d=d, axis="Y")
                wZ = self._atom_single(l=l, q=q, d=d, axis="Z")
                thetas_X[q] = self.encode_scale * float(np.dot(wX, x))
                thetas_Y[q] = self.encode_scale * float(np.dot(wY, x))
                thetas_Z[q] = self.encode_scale * float(np.dot(wZ, x))

            # Pairwise base angles on nearest neighbors (brickwork)
            nn_edges = [(i, i + 1) for i in range(n - 1)]
            pair_phi = np.zeros(len(nn_edges), dtype=float)
            for ei, _ in enumerate(nn_edges):
                wP = self._atom_pair(l=l, edge_idx=ei, d=d)
                pair_phi[ei] = self.ent_scale * float(np.dot(wP, x))

            # Distance-2 (triad-approx) ZZ angles (stride-2 non-overlapping set)
            tri_phi = np.zeros(n, dtype=float)
            for i in range(n):
                wT = self._atom_tri(l=l, tri_idx=i, d=d)
                tri_phi[i] = 0.5 * self.ent_scale * float(np.dot(wT, x))

            # 5-segment echo
            for s in range(5):
                sgn = self._ECHO_SIGNS[s]
                axis = self._ECHO_AXES[s]
                # Singles for this segment
                if axis == "X":
                    for q in range(n):
                        qml.RX(phi=sgn * thetas_X[q], wires=q)
                elif axis == "Y":
                    for q in range(n):
                        qml.RY(phi=sgn * thetas_Y[q], wires=q)
                else:  # "Z"
                    for q in range(n):
                        qml.RZ(phi=sgn * thetas_Z[q], wires=q)

                # Two-qubit entanglers (brickwork, alternating start for even coverage)
                start = (s + l) % 2
                gate_kind = self._ECHO_ISING[s]
                for i in range(start, n - 1, 2):
                    j = i + 1
                    phi = sgn * pair_phi[i]
                    if gate_kind == "XX":
                        qml.IsingXX(phi=phi, wires=[i, j])
                    elif gate_kind == "YY":
                        qml.IsingYY(phi=phi, wires=[i, j])
                    else:  # "ZZ"
                        qml.IsingZZ(phi=phi, wires=[i, j])

                # Distance-2 ZZ on a disjoint set (approximating triads) on middle segment
                if gate_kind == "ZZ" and n > 2:
                    # choose non-overlapping pairs (i, i+2) with stride-2 start
                    start2 = (l + s) % 2
                    for i in range(start2, n - 2, 2):
                        j = i + 2
                        qml.IsingZZ(phi=sgn * tri_phi[i], wires=[i, j])

            # Optional final lightweight calibration twist (deterministic, linear)
            # Small Z polish to stabilize global phase distribution
            z_polish = 0.25 * self.encode_scale * float(np.mean(x))
            for q in range(n):
                qml.RZ(phi=z_polish, wires=q)
