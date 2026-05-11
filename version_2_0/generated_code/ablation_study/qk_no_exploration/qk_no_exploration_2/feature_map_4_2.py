import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Sequence, Tuple
from math import gcd


class AxisDecoupEPEv5FeatureMap(BaseFeatureMap):
    """AxisDecoup‑EPE v5: Normalized‑Freq, Q‑Aware Axis‑Decoupled Echoed PAL Feature Map.

    Device-agnostic linear feature map with normalized-frequency scaling, axis-decoupled
    single-qubit encoders, and echoed-palindromic entanglers. Works for any number
    of qubits and serializes the 80-D input across blocks when n_qubits < 80.

    Args:
        n_qubits (int): number of qubits (wires)
        Q_max (int, optional): max number of active physical wires to use (cap). Default 16.
        F_Z (Optional[Sequence[int]], optional): frequency set for RZ branch. Default [1,3,5,7].
        F_X (Optional[Sequence[int]], optional): frequency set for RX branch. Default [2,11,13,17].
        alpha (float, optional): partial-echo factor for the left entangler set. Default 0.6.
        beta (float, optional): normalized frequency exponent for single-qubit angles. Default 0.5.
        mu (float, optional): normalized frequency exponent for entangler scale. Default 0.25.
        theta_Z (float, optional): nominal scale for Z-axis encoding. Default pi/4.
        theta_X (float, optional): nominal scale for X-axis encoding. Default pi/4.
        theta_zz (float, optional): nominal scale for ZZ entanglers. Default pi/6.
        p_stat (float, optional): representative per-feature statistic for calibration. Default 0.2.
        lambda_min (float, optional): min cap for single-qubit scale. Default 1e-3.
        lambda_max (float, optional): max cap for single-qubit scale. Default pi/3.
        gamma_min (float, optional): min cap for ZZ scale. Default 1e-3.
        gamma_max (float, optional): max cap for ZZ scale. Default pi/4.
    """

    def __init__(
        self,
        n_qubits: int,
        Q_max: int = 16,
        F_Z: Optional[Sequence[int]] = None,
        F_X: Optional[Sequence[int]] = None,
        alpha: float = 0.6,
        beta: float = 0.5,
        mu: float = 0.25,
        theta_Z: float = float(np.pi / 4.0),
        theta_X: float = float(np.pi / 4.0),
        theta_zz: float = float(np.pi / 6.0),
        p_stat: float = 0.2,
        lambda_min: float = 1e-3,
        lambda_max: float = float(np.pi / 3.0),
        gamma_min: float = 1e-3,
        gamma_max: float = float(np.pi / 4.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.Q_max: int = int(Q_max)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.mu: float = float(mu)
        self.theta_Z: float = float(theta_Z)
        self.theta_X: float = float(theta_X)
        self.theta_zz: float = float(theta_zz)
        self.p_stat: float = float(p_stat)
        self.lambda_min: float = float(lambda_min)
        self.lambda_max: float = float(lambda_max)
        self.gamma_min: float = float(gamma_min)
        self.gamma_max: float = float(gamma_max)

        # logical input register size
        self.Q0: int = 80

        # frequency sets and normalization
        if F_Z is None:
            self.F_Z: List[int] = [1, 3, 5, 7]
        else:
            self.F_Z = [int(v) for v in F_Z]
        if F_X is None:
            self.F_X: List[int] = [2, 11, 13, 17]
        else:
            self.F_X = [int(v) for v in F_X]
        self._f_max: float = float(max(max(self.F_Z), max(self.F_X))) if (self.F_Z and self.F_X) else 1.0

        # cycle length S = lcm(|F_Z|, |F_X|)
        self._S: int = self._lcm(len(self.F_Z), len(self.F_X)) if (len(self.F_Z) > 0 and len(self.F_X) > 0) else 1

        # fixed orthonormal transforms: C = I, U = permutation (3*k mod 80)
        self._U_index = (3 * np.arange(self.Q0, dtype=int)) % self.Q0

        # per-coordinate baseline scales (vectorized for indexing convenience)
        lam0_Z_scalar = np.clip(self.theta_Z / self.p_stat, self.lambda_min, self.lambda_max)
        lam0_X_scalar = np.clip(self.theta_X / self.p_stat, self.lambda_min, self.lambda_max)
        self._lam0_Z = np.full(self.Q0, float(lam0_Z_scalar), dtype=float)
        self._lam0_X = np.full(self.Q0, float(lam0_X_scalar), dtype=float)

    # ---------------------------- helpers ----------------------------
    @staticmethod
    def _lcm(a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return abs(a * b) // gcd(a, b)

    def _sanitize_input(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self.Q0:
            pad = np.zeros(self.Q0 - x.shape[0], dtype=float)
            x = np.concatenate([x, pad], axis=0)
        elif x.shape[0] > self.Q0:
            x = x[: self.Q0]
        return x

    def _make_pairs(self, wires: List[int], shift: int) -> List[Tuple[int, int]]:
        if not wires:
            return []
        m = len(wires)
        # rotate by shift
        rot = [(wires[(i + shift) % m]) for i in range(m)]
        pairs: List[Tuple[int, int]] = []
        for i in range(0, m - 1, 2):
            pairs.append((rot[i], rot[i + 1]))
        return pairs

    def _sign(self, t: int, q: int, r: int) -> int:
        # deterministic balanced sign
        return 1 if ((t + 7 * q + 13 * r) % 2) == 0 else -1

    # -------------------------- feature map --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x80 = self._sanitize_input(x)
        # branches: y = C x (identity), z = U x (permutation)
        y = x80
        z = x80[self._U_index]

        # determine active wire count Q
        Q = int(min(self.n_qubits, self.Q_max))
        if Q <= 0:
            return

        # block partitioning over the 80 logical indices
        N_blocks = int(np.ceil(self.Q0 / Q))
        index_pool = np.arange(self.Q0, dtype=int)

        # iterate blocks and frequency sub-cycles
        for b in range(N_blocks):
            start = b * Q
            stop = min((b + 1) * Q, self.Q0)
            block_indices = index_pool[start:stop].tolist()
            active_count = len(block_indices)

            # build per-qubit logical index maps for this block
            # pad inactive entries with -1
            iZ_map = np.full(Q, -1, dtype=int)
            iX_map = np.full(Q, -1, dtype=int)
            if active_count > 0:
                iZ_map[:active_count] = np.array(block_indices, dtype=int)
                iX_map[:active_count] = np.array(block_indices, dtype=int)

            for s in range(self._S):
                t = b * self._S + s
                fZ = float(self.F_Z[s % len(self.F_Z)]) if self.F_Z else 1.0
                fX = float(self.F_X[s % len(self.F_X)]) if self.F_X else 1.0
                hat_fZ = fZ / self._f_max if self._f_max > 0 else 1.0
                hat_fX = fX / self._f_max if self._f_max > 0 else 1.0

                # single-qubit angles
                theta_Z = np.zeros(Q, dtype=float)
                theta_X = np.zeros(Q, dtype=float)
                for q in range(active_count):
                    idxZ = iZ_map[q]
                    idxX = iX_map[q]
                    # axis-decoupled normalized frequency scaling
                    theta_Z[q] = (hat_fZ ** self.beta) * self._lam0_Z[idxZ] * y[idxZ]
                    theta_X[q] = (hat_fX ** self.beta) * self._lam0_X[idxX] * z[idxX]

                # base matching M_t on active wires; echoed matching M'_t is shifted by 1
                active_wires = list(range(active_count))
                M_t = self._make_pairs(active_wires, shift=0)
                M_prime = self._make_pairs(active_wires, shift=1)

                # helper: ZZ angle for an edge (q,r)
                def edge_theta_zz(q: int, r: int) -> float:
                    idxZ = iZ_map[q]
                    idxX = iX_map[r]
                    if idxZ < 0 or idxX < 0:
                        return 0.0
                    # entangler scale with normalized frequency product and local baseline scales
                    gamma_scale = self.theta_zz * ((abs(hat_fZ * hat_fX)) ** self.mu)
                    gamma_scale *= float(np.sqrt(self._lam0_Z[idxZ] * self._lam0_X[idxX]))
                    gamma_scale = float(np.clip(gamma_scale, self.gamma_min, self.gamma_max))
                    sgn = self._sign(t=t, q=q, r=r)
                    return float(sgn) * gamma_scale * (y[idxZ] + z[idxX])

                # left entanglers (+i alpha/2 ... -> IsingZZ with phi = -alpha * theta)
                for (q, r) in M_prime:
                    phi_left = -self.alpha * edge_theta_zz(q, r)
                    qml.IsingZZ(phi=float(phi_left), wires=[int(q), int(r)])

                # middle single-qubit layers
                for q in range(active_count):
                    qml.RZ(phi=float(theta_Z[q]), wires=int(q))
                    qml.RX(phi=float(theta_X[q]), wires=int(q))

                # right entanglers (-i 1/2 ... -> IsingZZ with phi = +theta)
                for (q, r) in M_t:
                    phi_right = edge_theta_zz(q, r)
                    qml.IsingZZ(phi=float(phi_right), wires=[int(q), int(r)])

                # closing single-qubit echo
                for q in range(active_count):
                    qml.RZ(phi=float(theta_Z[q]), wires=int(q))
                    qml.RX(phi=float(theta_X[q]), wires=int(q))
