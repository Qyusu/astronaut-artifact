import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Tuple


class Lift2ExpanderMUB6PentaEchoXYZQCalV3(BaseFeatureMap):
    """Lift2-Expander-MUB6-PentaEcho-XYZ-QCal-v3 feature map.

    Deterministic, linear-in-x (non-trainable) feature map with:
      - Lift-2 orthonormal isometric expansion to power-of-two dimension D'.
      - MUB6-inspired deterministic composites (rows from six orthonormal/orthogonal families).
      - 5-segment XYZ penta-echo and ZZ brickwork entanglers; distance-2 ZZ as triad proxy.
      - Pre/post mixers using local Cliffords and SISWAP for basis scrambling.

    Args:
        n_qubits (int): number of qubits.
        reps (int, optional): number of repeated feature-map layers. Defaults to 3.
        encode_scale (float, optional): scaling for single-qubit RX/RY/RZ. Defaults to np.pi.
        pair_scale (float, optional): scaling for ZZ pair couplings. Defaults to np.pi/2.
        triad_scale (float, optional): scaling for distance-2 ZZ (triad proxy). Defaults to np.pi/6.
    """

    # Echo configuration (fixed)
    _ECHO_SIGNS = (1.0, 1.0, -1.0, -1.0, 1.0)
    _ECHO_AXES = ("X", "Y", "Z", "Z", "Y")

    def __init__(
        self,
        n_qubits: int,
        reps: int = 3,
        encode_scale: float = np.pi,
        pair_scale: float = np.pi / 2.0,
        triad_scale: float = np.pi / 6.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = max(1, int(reps))
        self.encode_scale: float = float(encode_scale)
        self.pair_scale: float = float(pair_scale)
        self.triad_scale: float = float(triad_scale)

        # Internal defaults
        self._d_in_default: int = 80  # expected PCA dimension
        self._last_dprime: int = 0
        self._n_cache: int = 0
        self._hadamard_rows_cache: dict[int, np.ndarray] = {}

    # ------------------------ utilities: dimensions and isometry ------------------------
    @staticmethod
    def _next_pow2(m: int) -> int:
        return 1 if m <= 1 else 1 << (int(m - 1).bit_length())

    def _choose_dprime(self, d: int) -> int:
        # Adaptive D' per v3 guidance
        bank_count = 5  # singles X/Y/Z + pairs + triad-proxy
        m_l = self.n_qubits * bank_count
        target = max(d, int(np.ceil(m_l)))
        return self._next_pow2(target)

    def _hadamard_row(self, D: int, k: int) -> np.ndarray:
        # Deterministic Walsh-Hadamard row (normalized). D must be power-of-two.
        # row[n] = (-1)^{popcount(k & n)} / sqrt(D)
        if self._n_cache != D:
            self._hadamard_rows_cache.clear()
            self._n_cache = D
        if k in self._hadamard_rows_cache:
            return self._hadamard_rows_cache[k]
        row = np.empty(D, dtype=float)
        for n in range(D):
            v = (k & n)
            # popcount
            pc = 0
            while v:
                v &= v - 1
                pc += 1
            row[n] = 1.0 if (pc % 2 == 0) else -1.0
        row /= np.sqrt(D)
        self._hadamard_rows_cache[k] = row
        return row

    def _isometry_embed(self, x: np.ndarray, D: int) -> np.ndarray:
        # y = H_D[:, :d] @ x; columns are orthonormal -> isometry E^T E = I.
        d = x.shape[0]
        y = np.zeros(D, dtype=float)
        for j in range(d):
            if x[j] == 0.0:
                continue
            y += x[j] * self._hadamard_row(D=D, k=j)
        return y

    # ------------------------ deterministic row families in R^{D'} ------------------------
    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v))
        return v if nrm == 0.0 else v / nrm

    @staticmethod
    def _dct_row(D: int, k: int) -> np.ndarray:
        n = np.arange(D, dtype=float)
        v = np.cos(np.pi * (n + 0.5) * (k % D) / D)
        # Orthonormal-like scaling across rows (empirical)
        scale = np.sqrt(2.0 / D)
        if (k % D) == 0:
            scale = np.sqrt(1.0 / D)
        return v * scale

    @staticmethod
    def _dst_row(D: int, k: int) -> np.ndarray:
        n = np.arange(D, dtype=float)
        v = np.sin(np.pi * (n + 1.0) * ((k % D) + 1.0) / (D + 1.0))
        v *= np.sqrt(2.0 / (D + 1.0))
        return v

    @staticmethod
    def _chirp_cos_row(D: int, k: int) -> np.ndarray:
        n = np.arange(D, dtype=float)
        f = (k % D) + 1.0
        v = np.cos(2.0 * np.pi * f * (n ** 2) / max(D, 1))
        return Lift2ExpanderMUB6PentaEchoXYZQCalV3._unit(v)

    @staticmethod
    def _chirp_sin_row(D: int, k: int) -> np.ndarray:
        n = np.arange(D, dtype=float)
        f = (k % D) + 1.0
        v = np.sin(2.0 * np.pi * f * (n ** 2) / max(D, 1))
        return Lift2ExpanderMUB6PentaEchoXYZQCalV3._unit(v)

    @staticmethod
    def _std_row(D: int, k: int) -> np.ndarray:
        v = np.zeros(D, dtype=float)
        v[k % D] = 1.0
        return v

    def _compose_atom(self, D: int, key: int, fams: Tuple[int, int, int]) -> np.ndarray:
        # fams picks 3 families among {0:std,1:H,2:DCT,3:DST,4:chirp cos,5:chirp sin}
        idx1 = (37 * key + 1) % D
        idx2 = (13 * key + 3) % D
        idx3 = (53 * key + 5) % D
        pieces = []
        for fam, idx in zip(fams, (idx1, idx2, idx3)):
            if fam == 0:
                pieces.append(self._std_row(D, idx))
            elif fam == 1:
                pieces.append(self._hadamard_row(D, idx))
            elif fam == 2:
                pieces.append(self._dct_row(D, idx))
            elif fam == 3:
                pieces.append(self._dst_row(D, idx))
            elif fam == 4:
                pieces.append(self._chirp_cos_row(D, idx))
            else:
                pieces.append(self._chirp_sin_row(D, idx))
        v = pieces[0] + pieces[1] + pieces[2]
        return self._unit(v)

    # ------------------------ mixers ------------------------
    def _mixer_pre(self, l: int) -> None:
        # Local H then SISWAP on even/odd depending on layer parity
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)
        start = l % 2
        for i in range(start, self.n_qubits - 1, 2):
            qml.SISWAP(wires=[i, i + 1])

    def _mixer_post(self, l: int) -> None:
        # Local S then SISWAP on opposite parity
        for q in range(self.n_qubits):
            qml.S(wires=q)
        start = (l + 1) % 2
        for i in range(start, self.n_qubits - 1, 2):
            qml.SISWAP(wires=[i, i + 1])

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return

        d = int(x.shape[0])
        Dp = self._choose_dprime(d)
        self._last_dprime = Dp

        # Lift-2 isometric embedding to D' (power-of-two)
        y = self._isometry_embed(x=x, D=Dp)

        # Initial H^⊗n
        for q in range(n):
            qml.Hadamard(wires=q)

        # Precompute deterministic linear forms per layer
        for l in range(self.reps):
            # Singles banks per axis using MUB6-inspired families
            thetas_X = np.zeros(n, dtype=float)
            thetas_Y = np.zeros(n, dtype=float)
            thetas_Z = np.zeros(n, dtype=float)
            # Pair/triad banks
            u_pair = np.zeros(n, dtype=float)
            u_triad = np.zeros(n, dtype=float)

            for q in range(n):
                key = l * (n + 7) + q
                vX = self._compose_atom(D=Dp, key=key + 11, fams=(1, 2, 4))  # H+DCT+chirp cos
                vY = self._compose_atom(D=Dp, key=key + 17, fams=(1, 3, 5))  # H+DST+chirp sin
                vZ = self._compose_atom(D=Dp, key=key + 23, fams=(0, 1, 2))  # std+H+DCT
                thetas_X[q] = self.encode_scale * float(np.dot(vX, y))
                thetas_Y[q] = self.encode_scale * float(np.dot(vY, y))
                thetas_Z[q] = self.encode_scale * float(np.dot(vZ, y))

                vP = self._compose_atom(D=Dp, key=key + 31, fams=(1, 2, 1))  # pair bank
                vT = self._compose_atom(D=Dp, key=key + 37, fams=(1, 0, 3))  # triad proxy bank
                u_pair[q] = float(np.dot(vP, y))
                u_triad[q] = float(np.dot(vT, y))

            # Pre-mixer
            self._mixer_pre(l=l)

            # Penta-echo segments
            for s in range(5):
                sgn = self._ECHO_SIGNS[s]
                axis = self._ECHO_AXES[s]

                # Singles
                if axis == "X":
                    for q in range(n):
                        qml.RX(phi=sgn * thetas_X[q], wires=q)
                elif axis == "Y":
                    for q in range(n):
                        qml.RY(phi=sgn * thetas_Y[q], wires=q)
                else:
                    for q in range(n):
                        qml.RZ(phi=sgn * thetas_Z[q], wires=q)

                # Nearest-neighbor ZZ (brickwork with alternating start)
                start = (l + s) % 2
                for i in range(start, n - 1, 2):
                    j = i + 1
                    # gamma_ij ~ (u_i + (-1)^{parity} u_j)/sqrt(2)
                    parity = (i + j + s + l) & 1
                    gamma_ij = (u_pair[i] + ((-1.0) ** parity) * u_pair[j]) / np.sqrt(2.0)
                    qml.IsingZZ(phi=sgn * self.pair_scale * gamma_ij, wires=[i, j])

                # Distance-2 ZZ as triad proxy on middle segments
                if axis == "Z" and n > 2:
                    start2 = (l + s) % 2
                    for i in range(start2, n - 2, 3):  # stride-3 to reduce overlap
                        j = i + 2
                        eta = (u_triad[i] + u_triad[j]) / np.sqrt(2.0)
                        qml.IsingZZ(phi=sgn * self.triad_scale * eta, wires=[i, j])

            # Post-mixer
            self._mixer_post(l=l)

        # Small deterministic Z polish (global phase alignment)
        z_polish = 0.2 * self.encode_scale * float(np.mean(x))
        for q in range(n):
            qml.RZ(phi=z_polish, wires=q)
