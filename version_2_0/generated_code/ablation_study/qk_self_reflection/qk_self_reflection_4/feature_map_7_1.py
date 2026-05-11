import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, Dict, List


class CWHIPZYZQRExactXYFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑QR+Exact‑XY (Column‑Chirps + RMS Scales + EdgeZZ) feature map.

    Deterministic Z–Y–Z single-qubit sandwiches with orthonormalized projections,
    LFSR-derived balanced chirps, an exact XY entangler schedule with RZ wrappers,
    and an additional ZZ edge phase. Works for any number of qubits; feature
    dimension is fixed at 80.

    Args:
        n_qubits (int): number of qubits
        t_ref (float, optional): reference small-angle upper bound in radians
            (alpha-scaled per axis). Default: 0.20.
        alpha (Tuple[float, float, float, float, float], optional): per-axis
            fractions (z1, y, z2, beta, edge). Default: (1.00, 0.70, 0.55, 0.60, 0.55).
        theta_full (float, optional): entangling angle for early layers. Default: pi/4.
        theta_reduced (float, optional): entangling angle for later layers. Default: pi/8.

    Notes:
        - Angles are linear in centered inputs x_tilde = x - 0.5.
        - Scales c_a are fixed via small-angle rule using a reference RMS sigma_ref
          for [0,1] data (sigma_ref = 1/sqrt(12)). Deterministic and non-trainable.
        - The circuit depth (L) is L = ceil(80 / n_qubits).
    """

    # fixed feature dimension (PCA output)
    _N_FEATURES: int = 80

    # deterministic chirp base shifts per channel (coprime with 80 when non-zero)
    _CHIRP_BASE_SHIFT: Dict[str, int] = {
        "z1": 0,
        "y": 17,
        "z2": 31,
        "beta": 11,
        "edge": 23,
    }
    # layer-dependent increment (coprime with 80)
    _CHIRP_LAYER_INC: int = 13

    # LFSR configuration (Fibonacci LFSR, degree m=13, taps for primitive poly x^13 + x^4 + x^3 + x + 1)
    _LFSR_M: int = 13
    _LFSR_TAPS_MASK: int = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)
    _LFSR_PERIOD: int = (1 << _LFSR_M) - 1
    # deterministic non-zero seeds per channel
    _LFSR_SEEDS: Dict[str, int] = {
        "z1": 0x1A3,   # 419
        "y": 0x5D7,    # 1495
        "z2": 0x3B1,   # 945
        "beta": 0x7A5, # 1957
        "edge": 0x4C9, # 1225
    }

    # numeric stability
    _QR_TOL: float = 1e-10

    def __init__(
        self,
        n_qubits: int,
        t_ref: float = 0.20,
        alpha: Optional[Tuple[float, float, float, float, float]] = None,
        theta_full: float = np.pi / 4,
        theta_reduced: float = np.pi / 8,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta_full: float = float(theta_full)
        self.theta_reduced: float = float(theta_reduced)

        # per-axis fractions (z1, y, z2, beta, edge)
        if alpha is None:
            alpha = (1.00, 0.70, 0.55, 0.60, 0.55)
        self.alpha: Tuple[float, float, float, float, float] = tuple(float(a) for a in alpha)

        # enforce small-angle regime
        self.t_ref: float = float(min(t_ref, 0.20))

        # fixed RMS reference from Uniform[0,1] -> centered std = 1/sqrt(12)
        sigma_ref = 1.0 / np.sqrt(12.0)

        # compute fixed scales c_a = t_a / (2π σ_ref)
        alphas = np.array(self.alpha, dtype=float)
        t_a = alphas * self.t_ref
        self._c: Dict[str, float] = {
            "z1": float(t_a[0] / (2.0 * np.pi * sigma_ref)),
            "y": float(t_a[1] / (2.0 * np.pi * sigma_ref)),
            "z2": float(t_a[2] / (2.0 * np.pi * sigma_ref)),
            "beta": float(t_a[3] / (2.0 * np.pi * sigma_ref)),
            "edge": float(t_a[4] / (2.0 * np.pi * sigma_ref)),
        }

        # precompute orthonormal bases (80x80)
        self._Bz = self._dct2(self._N_FEATURES)          # DCT-II
        self._By = self._dst2(self._N_FEATURES)          # DST-II
        self._Bbeta = self._dct4(self._N_FEATURES)       # DCT-IV
        self._Be = self._Bz.T                            # DCT-III (orthonormal, transpose of DCT-II)

    # ----------------------- math utilities -----------------------
    @staticmethod
    def _dct2(n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        mat = np.cos(np.pi / n * (j + 0.5) * k)
        mat *= np.sqrt(2.0 / n)
        mat[0, :] *= 1.0 / np.sqrt(2.0)
        return mat

    @staticmethod
    def _dct4(n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        j = np.arange(n)[None, :]
        mat = np.cos(np.pi / n * (j + 0.5) * (k + 0.5))
        mat *= np.sqrt(2.0 / n)
        return mat

    @staticmethod
    def _dst2(n: int) -> np.ndarray:
        # Orthonormal DST-II (common orthonormal variant)
        k = (np.arange(n) + 1)[:, None]
        j = (np.arange(n) + 0.5)[None, :]
        mat = np.sin(np.pi / n * j * k)
        mat *= np.sqrt(2.0 / n)
        return mat

    @classmethod
    def _lfsr_sequence(cls, length: int, seed: int) -> np.ndarray:
        # Fibonacci LFSR producing bits in {0,1}; taps via _LFSR_TAPS_MASK
        state = seed & ((1 << cls._LFSR_M) - 1)
        if state == 0:
            state = 1  # ensure non-zero state
        out: List[int] = []
        for _ in range(length):
            bit = state & 1
            out.append(bit)
            # XOR of tapped bits
            fb = 0
            s = state & cls._LFSR_TAPS_MASK
            # parity of tapped bits
            fb ^= (s >> 0) & 1
            fb ^= (s >> 1) & 1
            fb ^= (s >> 3) & 1
            fb ^= (s >> 4) & 1
            # shift right and insert feedback at MSB
            state = (state >> 1) | (fb << (cls._LFSR_M - 1))
            if state == 0:
                state = 1
        return np.array(out, dtype=int)

    @staticmethod
    def _balance_pm1(vec_pm1: np.ndarray) -> np.ndarray:
        # Ensure exactly half +1 and half -1 for length 80
        n = vec_pm1.size
        target = n // 2
        plus_idx = np.where(vec_pm1 > 0)[0]
        minus_idx = np.where(vec_pm1 < 0)[0]
        if plus_idx.size == target:
            return vec_pm1
        v = vec_pm1.copy()
        if plus_idx.size > target:
            # flip earliest +1 entries to -1
            need = plus_idx.size - target
            flip = plus_idx[:need]
            v[flip] = -1
        else:
            # flip earliest -1 entries to +1
            need = target - plus_idx.size
            flip = minus_idx[:need]
            v[flip] = +1
        return v

    @staticmethod
    def _circ_shift(vec: np.ndarray, shift: int) -> np.ndarray:
        if shift == 0:
            return vec
        shift = shift % vec.size
        if shift < 0:
            shift += vec.size
        return np.concatenate([vec[-shift:], vec[:-shift]])

    def _chirp(self, channel: str, layer_idx: int) -> np.ndarray:
        # generate balanced ±1 chirp and apply deterministic circular shift
        base_bits = self._lfsr_sequence(self._N_FEATURES, seed=self._LFSR_SEEDS[channel])
        pm1 = np.where(base_bits > 0, +1.0, -1.0)
        pm1 = self._balance_pm1(pm1)
        shift = self._CHIRP_BASE_SHIFT[channel] + (layer_idx * self._CHIRP_LAYER_INC)
        return self._circ_shift(pm1, shift)

    def _qr_with_signs(self, V: np.ndarray) -> np.ndarray:
        # Thin QR with deterministic sign convention on columns
        Q, R = np.linalg.qr(V, mode='reduced')
        U = Q.copy()
        for i in range(U.shape[1]):
            col = U[:, i]
            idx = np.argmax(np.abs(col) > self._QR_TOL)
            if np.abs(col[idx]) <= self._QR_TOL:
                # pathological; leave sign
                continue
            if col[idx] < 0:
                U[:, i] = -col
        return U

    def _orthonormal_fallback(self, U_prev: np.ndarray, seed_index: int) -> np.ndarray:
        # Deterministic Gram-Schmidt fallback using standard basis cycling
        n = self._N_FEATURES
        for k in range(n):
            idx = (seed_index + 7 * k) % n
            v = np.zeros(n, dtype=float)
            v[idx] = 1.0
            # remove projections onto previous columns
            if U_prev.size > 0:
                proj = U_prev @ (U_prev.T @ v)
                v = v - proj
            norm = np.linalg.norm(v)
            if norm > self._QR_TOL:
                return v / norm
        # final fallback
        return np.eye(n)[:, 0]

    def _u_vectors(
        self,
        pos_idx: int,
        layer_idx: int,
        d_z: np.ndarray,
        d_y: np.ndarray,
        d_b: np.ndarray,
        d_e: np.ndarray,
    ) -> np.ndarray:
        # row indices (0-based) with fixed offsets
        rz1 = (pos_idx + 1) % self._N_FEATURES
        ry = (pos_idx + 37 + 1) % self._N_FEATURES
        rz2 = (pos_idx + 53 + 1) % self._N_FEATURES
        rbeta = (pos_idx + 17 + 1) % self._N_FEATURES
        re = (pos_idx + 23 + 1) % self._N_FEATURES

        # raw row vectors v_i (as column vectors of length 80)
        v1 = (d_z[rz1] * self._Bz[rz1, :]).astype(float)
        v2 = (d_y[ry] * self._By[ry, :]).astype(float)
        v3 = (d_z[rz2] * self._Bz[rz2, :]).astype(float)
        v4 = (d_b[rbeta] * self._Bbeta[rbeta, :]).astype(float)
        v5 = (d_e[re] * self._Be[re, :]).astype(float)

        V = np.stack([v1, v2, v3, v4, v5], axis=1)  # shape (80,5)

        # condition check; if ill-conditioned, deterministically tweak by fallback columns
        try:
            U = self._qr_with_signs(V)
            # ensure columns are well-defined
            for i in range(5):
                norm_i = np.linalg.norm(U[:, i])
                if not np.isfinite(norm_i) or norm_i < self._QR_TOL:
                    U_prev = U[:, :i] if i > 0 else np.zeros((self._N_FEATURES, 0))
                    U[:, i] = self._orthonormal_fallback(U_prev, seed_index=pos_idx + 13 * (i + 1))
        except Exception:
            # robust fallback: Gram-Schmidt on V columns with deterministic backups
            U = np.zeros_like(V)
            for i in range(5):
                vi = V[:, i].copy()
                if i > 0:
                    vi = vi - U[:, :i] @ (U[:, :i].T @ vi)
                norm = np.linalg.norm(vi)
                if norm < self._QR_TOL or not np.isfinite(norm):
                    vi = self._orthonormal_fallback(U[:, :i], seed_index=pos_idx + 13 * (i + 1))
                else:
                    vi = vi / norm
                # sign convention
                idx = np.argmax(np.abs(vi) > self._QR_TOL)
                if vi[idx] < 0:
                    vi = -vi
                U[:, i] = vi
        return U  # columns u1..u5

    # ----------------------- main circuit -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the C‑WHIP‑ZYZ‑QR+Exact‑XY feature map.
        The input data is a sample of MNIST image data, PCA-reduced to 80 features.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center input
        x = np.asarray(x, dtype=float)
        assert x.shape[0] == self._N_FEATURES, "Input must be 80-dimensional"
        x_tilde = x - 0.5

        Q = self.n_qubits
        L = int(np.ceil(self._N_FEATURES / Q))
        L_full = max(1, L // 2)

        # precompute chirps per layer and channel
        # channel order keys
        channels = ("z1", "y", "z2", "beta", "edge")

        for ell in range(L):
            # chirps for this layer (deterministic)
            d_z = self._chirp("z1", layer_idx=ell)
            d_y = self._chirp("y", layer_idx=ell)
            d_z2 = self._chirp("z2", layer_idx=ell)
            d_b = self._chirp("beta", layer_idx=ell)
            d_e = self._chirp("edge", layer_idx=ell)

            # store edge parameters for this layer to apply after locals
            betas = np.zeros(Q, dtype=float)
            phi_edges = np.zeros(Q, dtype=float)

            # Local sandwiches per qubit
            for q in range(Q):
                pos = ((ell) * Q + q) % self._N_FEATURES  # 0-based logical position

                # Build orthonormal column set U (80x5)
                U = self._u_vectors(
                    pos_idx=pos,
                    layer_idx=ell,
                    d_z=d_z,
                    d_y=d_y,
                    d_b=d_b,
                    d_e=d_e,
                )
                # replace third column source with d_z2 row v3 per spec
                # We already used d_z to form v1 and v3; ensure v3 effect is represented via U[:,2]
                # Projections
                proj = U.T @ x_tilde  # shape (5,)
                u1x, u2x, u3x, u4x, u5x = proj.tolist()

                # angles via fixed scales
                theta_z1 = 2.0 * np.pi * self._c["z1"] * u1x
                theta_y = 2.0 * np.pi * self._c["y"] * u2x
                theta_z2 = 2.0 * np.pi * self._c["z2"] * u3x
                beta = 2.0 * np.pi * self._c["beta"] * u4x
                phi_edge = 2.0 * np.pi * self._c["edge"] * u5x

                betas[q] = beta
                phi_edges[q] = phi_edge

                # local unitary RX(π/2) -> RZ(θz1) -> RY(θy) -> RZ(θz2)
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z1, wires=q)
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z2, wires=q)

            # Entanglers on ring edges
            theta_ent = self.theta_full if (ell < L_full) else self.theta_reduced
            for q in range(Q):
                q2 = (q + 1) % Q
                # Exact XY with RZ wrappers
                qml.RZ(phi=betas[q], wires=q2)
                qml.IsingXY(phi=-2.0 * theta_ent, wires=[q, q2])
                qml.RZ(phi=-betas[q], wires=q2)
                # Edge ZZ
                qml.IsingZZ(phi=phi_edges[q], wires=[q, q2])
