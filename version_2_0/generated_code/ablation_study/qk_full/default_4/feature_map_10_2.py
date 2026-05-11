import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
import math


class SLDAXLatinDual80v2FeatureMap(BaseFeatureMap):
    """SL‑DAX‑LatinDual‑80 v2.0 feature map.

    Dual-axis (Z/Y) Latin scheduling with RS/TM masks, robust W (SVD-based) and V (DCT-II),
    ZZ ring entanglers, and alternating mixers. Independent of qubit count.

    Args:
        n_qubits (int): number of qubits
        depth_scale (int, optional): multiplies base depth L=ceil(80/Q). Defaults to 1.
        p_dist (float, optional): fraction of layers using distinct Y-slope to avoid Z/Y collisions.
            Deterministic pseudo-random gating per layer via golden-ratio criterion. Defaults to 0.35.
        alpha_z (float, optional): Z-axis encoding strength (default 2π). Defaults to 2*np.pi.
        alpha_y (float, optional): Y-axis encoding strength (default π). Defaults to np.pi.
        zeta (float, optional): ZZ entangler strength. Defaults to np.pi/4.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_scale: int = 1,
        p_dist: float = 0.35,
        alpha_z: float = 2 * np.pi,
        alpha_y: float = np.pi,
        zeta: float = np.pi / 4,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth_scale: int = max(1, int(depth_scale))
        self.p_dist: float = float(np.clip(p_dist, 0.0, 1.0))
        self.alpha_z: float = float(alpha_z)
        self.alpha_y: float = float(alpha_y)
        self.zeta: float = float(zeta)

        # constants
        self._dim: int = 80
        self._tau: float = (np.sqrt(5.0) - 1.0) / 2.0
        # mask shifts and offsets (fixed, deterministic)
        self._s_RS: int = 13
        self._s_TM: int = 29
        self._s_b: int = 7
        self._s_bt: int = 11
        self._o_bt: int = 3
        self._mixer_angle: float = np.pi / 2

        # precompute unit residues mod 80 and candidate r list
        self._units80: List[int] = self._build_units_mod_80()
        self._r_list: List[int] = [u for u in self._units80 if u != 1]

        # build masks and codebooks
        self._mask_RS: np.ndarray = self._build_rs_mask(self._dim)
        self._mask_TM: np.ndarray = self._build_tm_mask(self._dim)
        self._W: np.ndarray = self._build_W(self._dim)  # 80x80 orthonormal
        self._V: np.ndarray = self._build_V(self._dim)  # 80x80 orthonormal (DCT-II)

    # ----------------------------- utilities --------------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return float(x - math.floor(x))

    @staticmethod
    def _build_units_mod_80() -> List[int]:
        units = []
        for a in range(1, 80):
            if math.gcd(a, 80) == 1:
                units.append(a)
        return units  # canonical increasing order

    @staticmethod
    def _hadamard_sylvester(n: int) -> np.ndarray:
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H

    def _build_W(self, n: int) -> np.ndarray:
        # Robust, deterministic orthonormal W via SVD from a Walsh-seeded matrix
        H128 = self._hadamard_sylvester(128) / np.sqrt(128.0)
        seed = H128[:n, :n]
        U, _, _ = np.linalg.svd(seed, full_matrices=True)
        return U[:, :n]

    def _build_V(self, n: int) -> np.ndarray:
        # Orthonormal DCT-II (rows orthonormal)
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        V = np.cos(np.pi * (j + 0.5) * k / n)
        V[0, :] *= np.sqrt(1.0 / n)
        V[1:, :] *= np.sqrt(2.0 / n)
        return V

    @staticmethod
    def _popcount(x: int) -> int:
        return int(bin(x).count("1"))

    @staticmethod
    def _count_adjacent_11(x: int) -> int:
        b = bin(x)[2:]
        cnt = 0
        for i in range(len(b) - 1):
            if b[i] == '1' and b[i + 1] == '1':
                cnt += 1
        return cnt

    def _build_tm_mask(self, n: int) -> np.ndarray:
        return np.array([1 if (self._popcount(i) % 2 == 0) else -1 for i in range(n)], dtype=float)

    def _build_rs_mask(self, n: int) -> np.ndarray:
        return np.array([1 if (self._count_adjacent_11(i) % 2 == 0) else -1 for i in range(n)], dtype=float)

    # -------------------------- scheduling logic -----------------------------
    def _layer_params(self, ell: int, Q: int) -> Tuple[int, int, int, int, bool]:
        # base slopes from unit cycle modulo 80
        a = self._units80[ell % len(self._units80)]
        b = (ell * self._s_b) % self._dim
        bt = (ell * self._s_bt + self._o_bt) % self._dim
        # decide distinct Y slope via golden-ratio test
        distinct = (2.0 * self._frac((ell + 1) * self._tau) - 1.0) < (2.0 * self.p_dist - 1.0)
        at = a
        if distinct:
            cQ = (bt - b) % max(1, Q)
            for r in self._r_list:
                dQ = (a * (1 - r)) % max(1, Q)
                g = math.gcd(dQ, max(1, Q))
                if g == 0 or (cQ % g) != 0:
                    at = (a * r) % self._dim
                    break
        return int(a), int(at), int(b), int(bt), bool(distinct)

    def _masked_inputs(self, x_c: np.ndarray, ell: int) -> Tuple[np.ndarray, np.ndarray]:
        # RS for Z, TM for Y with cyclic shifts
        shift_RS = (ell * self._s_RS) % self._dim
        shift_TM = (ell * self._s_TM) % self._dim
        mask_RS = np.take(self._mask_RS, (np.arange(self._dim) + shift_RS) % self._dim)
        mask_TM = np.take(self._mask_TM, (np.arange(self._dim) + shift_TM) % self._dim)
        return x_c * mask_RS, x_c * mask_TM

    def _s_z(self, ell: int) -> float:
        return 1.0 + 0.30 * (2.0 * self._frac(ell * self._tau) - 1.0)

    def _s_y(self, ell: int) -> float:
        return 1.0 + 0.20 * (2.0 * self._frac((ell + 1) * self._tau) - 1.0)

    # ------------------------------ circuit ----------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess input (center to [-0.5,0.5]) and pad/trim to 80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < self._dim:
            tmp = np.zeros(self._dim, dtype=float)
            tmp[: x.size] = x
            x = tmp
        elif x.size > self._dim:
            x = x[: self._dim]
        x_c = x - 0.5

        Q = self.n_qubits
        L = int(np.ceil(self._dim / max(1, Q))) * self.depth_scale

        for ell in range(L):
            # per-layer H on all qubits
            for q in range(Q):
                qml.H(wires=q)

            # masked inputs and slopes/offsets
            x_z, x_y = self._masked_inputs(x_c=x_c, ell=ell)
            a, at, b, bt, _ = self._layer_params(ell=ell, Q=Q)
            sz = self._s_z(ell=ell)
            sy = self._s_y(ell=ell)

            # Z-axis encodings (RZ) using W
            for q in range(Q):
                idx_z = (a * q + b) % self._dim
                phi_z = self.alpha_z * sz * float(np.dot(self._W[idx_z, :], x_z))
                qml.RZ(phi=phi_z, wires=q)

            # Y-axis encodings (RY) using V
            for q in range(Q):
                idx_y = (at * q + bt) % self._dim
                phi_y = self.alpha_y * sy * float(np.dot(self._V[idx_y, :], x_y))
                qml.RY(phi=phi_y, wires=q)

            # ZZ ring entanglers
            if Q >= 2:
                for q in range(Q - 1):
                    qml.IsingZZ(phi=self.zeta, wires=[q, q + 1])
                qml.IsingZZ(phi=self.zeta, wires=[Q - 1, 0])

            # alternating mixers
            if ell % 2 == 0:
                for q in range(Q):
                    qml.RX(phi=self._mixer_angle, wires=q)
            else:
                for q in range(Q):
                    qml.RY(phi=self._mixer_angle, wires=q)
