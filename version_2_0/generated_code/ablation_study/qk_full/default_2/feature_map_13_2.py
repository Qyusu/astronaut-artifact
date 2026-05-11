import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class NCMHLCALTMBPB3FeatureMap(BaseFeatureMap):
    """NCM‑HLC‑ALTMB‑PB3 (ZXZ/XZX) feature map.

    - Orthonormal banks via DCT + deterministic row-signed permutation (seeded).
    - Alternate ZXZ and XZX micro-blocks per layer with pair-balanced CZ entanglers.
    - Spectral calibration via small, centered phase injection with scale sigma.

    Defaults chosen for strong accuracy on 10-qubit noiseless simulators while remaining qubit-agnostic.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 6,
        mix_support: int = 4,
        eta: float = np.pi / 8,
        zeta: float = np.pi / 8,
        eta2: float = np.pi / 8,
        sigma: float = 0.05,
        bank_seed: int = 42,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(depth)
        self.mix_support: int = int(max(1, mix_support))
        self.eta: float = float(eta)
        self.zeta: float = float(zeta)
        self.eta2: float = float(eta2)
        self.sigma: float = float(max(0.0, sigma))
        self.bank_seed: int = int(bank_seed)

        # data dimension
        self.n_features: int = 80

        # numerics
        self._eps: float = 1e-9

        # build orthonormal banks (80 x Q) for X and Z angles
        self._Ux, self._Uz, self._Ud = self._build_banks(self.n_features, self.n_qubits, self.bank_seed)

    # ---------------- helpers ----------------
    def _tilde(self, x: np.ndarray) -> np.ndarray:
        return x.astype(float) - 0.5

    def _qr_orth(self, M: np.ndarray) -> np.ndarray:
        # economy QR for orthonormal columns
        Q, _ = np.linalg.qr(M)
        return Q[:, : M.shape[1]]

    def _dct_matrix(self, n: int) -> np.ndarray:
        # DCT-II like cosine matrix (columns indexed by k)
        j = np.arange(n, dtype=float)
        k = np.arange(n, dtype=float)
        C = np.cos(np.pi * (j[:, None] + 0.5) * (k[None, :]) / float(n))
        # orthonormalize columns (ensures exact orthonormality)
        return self._qr_orth(C)

    def _row_signed_perm(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        signs = rng.choice([-1.0, 1.0], size=n)
        P = np.zeros((n, n))
        P[np.arange(n), perm] = 1.0
        D = np.diag(signs)
        return D @ P

    def _build_banks(self, n: int, Q: int, seed: int):
        Q_eff = max(1, min(Q, n))
        C = self._dct_matrix(n)  # 80x80 orthonormal
        # choose distinct column sets for X and Z banks (wrap if needed)
        idx_x = np.arange(Q_eff) % n
        idx_z = (np.arange(Q_eff) + (n // 2)) % n
        Ux = C[:, idx_x]
        Uz = C[:, idx_z]
        # deterministic row-signed permutation (orthogonal)
        PD = self._row_signed_perm(n, seed)
        Ux = PD @ Ux
        Uz = PD @ Uz
        # an extra vector for spectral calibration (distinct column block)
        idx_d = (np.arange(Q_eff) + (n // 3)) % n
        Ud = (PD @ C[:, idx_d])
        return Ux, Uz, Ud

    def _rademacher(self, key: int) -> int:
        # deterministic sign from integer key
        return 1 if ((key * 1103515245 + 12345) & 0x40000000) == 0 else -1

    def _support_mixed(self, base: int, f: int) -> List[int]:
        primes = [13, 17, 19, 23, 29, 31, 37, 41]
        f = max(1, min(f, len(primes)))
        idxs = []
        run = base % self.n_features
        for t in range(f):
            run = (run + primes[t]) % self.n_features
            idxs.append(run)
        return idxs

    def _angle_single(self, vcol: np.ndarray, x_t: np.ndarray, j: int, scale: float, ctx: int) -> float:
        s = self._rademacher(j + 31 * ctx)
        return scale * float(vcol[j] * s * x_t[j])

    def _angle_mixed(self, vcol: np.ndarray, x_t: np.ndarray, support: List[int], scale: float, ctx: int) -> float:
        if len(support) == 0:
            return 0.0
        acc = 0.0
        for idx, j in enumerate(support):
            s = self._rademacher(j + 17 * (ctx + idx))
            acc += vcol[j] * s * x_t[j]
        return scale * float(acc) / np.sqrt(float(len(support)))

    def _entangler_matching(self, wires: List[int], offset: int) -> None:
        n = len(wires)
        if n < 2:
            return
        # perfect matching with offset parity
        for k in range(n // 2):
            a = wires[(2 * k + offset) % n]
            b = wires[(2 * k + offset + 1) % n]
            qml.CZ(wires=(a, b))

    # --------------- main circuit ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x_t = self._tilde(x)
        wires = list(range(self.n_qubits))
        Q = len(wires)
        if Q == 0:
            return

        # optional initial layer to diversify phases slightly
        if self.sigma > 0.0:
            # layer-0 spectral phase (alternating sign to avoid global phase)
            proj0 = float(np.dot(self._Ud[:, 0], x_t))
            denom0 = float(np.sum(np.abs(self._Ud[:, 0])) + self._eps)
            phi0 = self.sigma * proj0 / denom0
            for q in range(Q):
                sign = 1.0 if ((q & 1) == 0) else -1.0
                qml.RZ(phi=sign * phi0, wires=wires[q])

        for l in range(self.depth):
            # spectral calibration per layer (small centered phase)
            if self.sigma > 0.0:
                v = self._Ud[:, l % min(self.n_qubits, self._Ud.shape[1])]
                proj = float(np.dot(v, x_t))
                denom = float(np.sum(np.abs(v)) + self._eps)
                phi = self.sigma * proj / denom
                for q in range(Q):
                    sgn = 1.0 if (((q + l) & 1) == 0) else -1.0
                    qml.RZ(phi=sgn * phi, wires=wires[q])

            # Head A: ZXZ on each qubit
            for q in range(Q):
                vx = self._Ux[:, q % self._Ux.shape[1]]
                vz = self._Uz[:, q % self._Uz.shape[1]]
                j1 = (l + 3 * q) % self.n_features
                j2 = (j1 + 40) % self.n_features
                s_mix = self._support_mixed((19 * l + 11 * q) % self.n_features, self.mix_support)
                theta_z1 = self._angle_single(vz, x_t, j1, self.zeta, 101)
                theta_xm = self._angle_mixed(vx, x_t, s_mix, self.eta, 102)
                theta_z2 = self._angle_single(vz, x_t, j2, self.zeta, 103)
                qml.RZ(phi=theta_z1, wires=wires[q])
                qml.RX(phi=theta_xm, wires=wires[q])
                qml.RZ(phi=theta_z2, wires=wires[q])

            # Pair-balanced entangler (parity 0)
            self._entangler_matching(wires, offset=0)

            # Head B: XZX on each qubit
            for q in range(Q):
                vx = self._Ux[:, (q + 1) % self._Ux.shape[1]]  # slight column shift vs head A
                vz = self._Uz[:, (q + 1) % self._Uz.shape[1]]
                j1 = (l + 5 * q + 13) % self.n_features
                j2 = (j1 + 40) % self.n_features
                s_mix = self._support_mixed((23 * l + 7 * q + 3) % self.n_features, self.mix_support)
                theta_x1 = self._angle_single(vx, x_t, j1, self.eta, 201)
                theta_zm = self._angle_mixed(vz, x_t, s_mix, self.zeta, 202)
                theta_x2 = self._angle_single(vx, x_t, j2, self.eta2, 203)
                qml.RX(phi=theta_x1, wires=wires[q])
                qml.RZ(phi=theta_zm, wires=wires[q])
                qml.RX(phi=theta_x2, wires=wires[q])

            # Pair-balanced entangler (parity 1)
            self._entangler_matching(wires, offset=1)
