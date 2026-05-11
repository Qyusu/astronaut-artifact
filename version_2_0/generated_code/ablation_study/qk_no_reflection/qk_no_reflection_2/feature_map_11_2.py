import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Tuple, List
import pennylane as qml


class GivensO3EchoKCoverS1FeatureMap(BaseFeatureMap):
    """Givens‑O3 EchoKCover‑S1 QFM: Per‑Wire Givens Sector Sweep + Echoed K‑Cover Parity + s=1 Restore

    Notes:
        - Dynamic in number of qubits; tuned for n_qubits=10 noiseless simulator.
        - Input x must be shape (80,), values in [0,1].
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        lambda_A: float = 0.6,
        gamma_par_z: float = 0.8,
        gamma_par_x: float = 0.8,
        gamma_par_y: float = 0.75,
        theta1_a: int = 2,
        theta1_b: int = 1,
        theta1_c: int = 0,
        theta2_a: int = 1,
        theta2_b: int = 2,
        theta2_c: int = 1,
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.lambda_A: float = float(lambda_A)
        self.gamma_par = {
            'Z': float(gamma_par_z),
            'X': float(gamma_par_x),
            'Y': float(gamma_par_y),
        }
        # Givens schedule coefficients
        self.theta1_a: int = int(theta1_a)
        self.theta1_b: int = int(theta1_b)
        self.theta1_c: int = int(theta1_c)
        self.theta2_a: int = int(theta2_a)
        self.theta2_b: int = int(theta2_b)
        self.theta2_c: int = int(theta2_c)
        self.seed: int = int(seed)

        # scales and coefficients
        self.scales_stack: Tuple[int, ...] = (1, 2, 4, 8)
        self.scales_echo: Tuple[int, ...] = (1, 2, 4)
        self.beta = {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}
        self.rho = {8: 0.3, 16: 0.25}

        # dimension details
        self.x_dim: int = 80
        self._M_srht: int = 1 << (self.x_dim - 1).bit_length()  # 128

        # deterministic PRNG for fixed transforms
        rng = np.random.default_rng(self.seed)

        # SRHT params (A and B variants)
        self._srht_D_A = rng.choice([-1.0, 1.0], size=self._M_srht)
        self._srht_P_A = rng.permutation(self._M_srht)
        self._srht_D_B = rng.choice([-1.0, 1.0], size=self._M_srht)
        self._srht_P_B = rng.permutation(self._M_srht)

        # DCT-II and DCT-IV orthonormal matrices for 80-dim
        self._DCT_II = self._build_dct_ii(self.x_dim)
        self._DCT_IV = self._build_dct_iv(self.x_dim)

        # micro-fusion O_scale for each sector (3x3 orthonormal)
        self._O_scale_Z = self._O3x3(theta12=0.7, theta23=-0.55)
        self._O_scale_X = self._O3x3(theta12=-0.5, theta23=0.8)
        self._O_scale_Y = self._O3x3(theta12=0.6, theta23=0.4)

        # 2x2 orthonormal mixers per scale family R_+, R_-, and SWAP
        t = 0.45  # fixed angle for R_+/-
        self._R_plus = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        self._R_minus = np.array([[np.cos(-t), np.sin(-t)], [-np.sin(-t), np.cos(-t)]])
        self._R_swap = np.array([[0.0, 1.0], [1.0, 0.0]])

        # Givens angle set {±π/4, ±arctan(1/sqrt(2))}
        self._givens_angles = (
            np.pi / 4,
            -np.pi / 4,
            math.atan(1.0 / math.sqrt(2.0)),
            -math.atan(1.0 / math.sqrt(2.0)),
        )

        # coprime chord bases per sector
        self._sigma_base = {'Z': 3, 'X': 5, 'Y': 7}

        # index strides per family (coprime to 80 for uniform reuse)
        self._step_D = 17
        self._step_L = 29
        self._step_G = 11

    # ----------------- Classical helpers -----------------
    @staticmethod
    def _O3x3(theta12: float, theta23: float) -> np.ndarray:
        c1, s1 = np.cos(theta12), np.sin(theta12)
        c2, s2 = np.cos(theta23), np.sin(theta23)
        R12 = np.array([[1.0, 0.0, 0.0], [0.0, c1, -s1], [0.0, s1, c1]])
        R23 = np.array([[c2, -s2, 0.0], [s2, c2, 0.0], [0.0, 0.0, 1.0]])
        return R23 @ R12

    @staticmethod
    def _build_dct_ii(N: int) -> np.ndarray:
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        M = np.cos(np.pi * (n + 0.5) * k / N)
        M *= np.sqrt(2.0 / N)
        M[0, :] *= 1 / np.sqrt(2.0)
        return M

    @staticmethod
    def _build_dct_iv(N: int) -> np.ndarray:
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        M = np.cos(np.pi * (n + 0.5) * (k + 0.5) / N)
        M *= np.sqrt(2.0 / N)
        return M

    @staticmethod
    def _fwht_inplace(a: np.ndarray) -> None:
        h = 1
        n = a.shape[0]
        while h < n:
            for i in range(0, n, h * 2):
                for j in range(i, i + h):
                    x = a[j]
                    y = a[j + h]
                    a[j] = x + y
                    a[j + h] = x - y
            h *= 2

    def _srht(self, x: np.ndarray, variant: str) -> np.ndarray:
        assert variant in ('A', 'B')
        D = self._srht_D_A if variant == 'A' else self._srht_D_B
        P = self._srht_P_A if variant == 'A' else self._srht_P_B
        M = self._M_srht
        xp = np.zeros(M, dtype=float)
        xp[: self.x_dim] = x
        xp *= D
        self._fwht_inplace(xp)
        xp *= 1.0 / np.sqrt(M)
        y = xp[P][: self.x_dim]
        return y

    def _dct(self, x: np.ndarray, kind: str) -> np.ndarray:
        if kind == 'II':
            return self._DCT_II @ x
        return self._DCT_IV @ x

    @staticmethod
    def _hann(N: int) -> np.ndarray:
        if N == 1:
            return np.array([1.0])
        n = np.arange(N)
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (N - 1)))

    @staticmethod
    def _stdnorm(v: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, float]:
        s = float(np.std(v))
        if s < eps:
            s = 1.0
        return v / s, s

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    def _sigma(self, sector: str, l: int) -> int:
        base = self._sigma_base[sector]
        n = self.n_qubits
        s = (base + l) % n or 1
        if s == 1:
            s = base
        while self._gcd(s, n) != 1:
            s = (s + 2) % n or 1
            if s == 1:
                s += 2
        if s % n == 0:
            s = 1
        return s % n

    def _mixer2x2(self, s: int, l: int) -> np.ndarray:
        a_s, b_s, c_s = 1, 2, 1
        k = (a_s * s + b_s * l + c_s) % 3
        if k == 0:
            return self._R_plus
        if k == 1:
            return self._R_minus
        return self._R_swap

    def _gather_scale(self, vec: np.ndarray, n: int, step: int, offset: int, l: int, s: int) -> np.ndarray:
        idx = (offset + np.arange(n) * step + 3 * l + s) % vec.shape[0]
        return vec[idx]

    def _anti_alias(self, v: np.ndarray, v_half: np.ndarray, s: int) -> np.ndarray:
        if s in self.rho:
            return v + self.rho[s] * v_half
        return v

    def _apply_H_odd(self) -> None:
        for q in range(self.n_qubits):
            if q % 2 == 1:
                qml.Hadamard(wires=q)

    def _apply_SH_odd(self) -> None:
        for q in range(self.n_qubits):
            if q % 2 == 1:
                qml.S(wires=q)
                qml.Hadamard(wires=q)

    def _apply_Hdag_Sdag_odd(self) -> None:
        for q in range(self.n_qubits):
            if q % 2 == 1:
                qml.adjoint(qml.Hadamard)(wires=q)
                qml.adjoint(qml.S)(wires=q)

    def _E_Z(self, l: int) -> None:
        n = self.n_qubits
        pairs = set()
        sig = self._sigma('Z', l)
        for q in range(n):
            for d in (1, 2, sig):
                a, b = q, (q + d) % n
                key = tuple(sorted((a, b)))
                if a != b and key not in pairs:
                    pairs.add(key)
                    qml.CZ(wires=[a, b])

    def _E_X(self, l: int) -> None:
        self._apply_H_odd()
        self._E_Z(l)
        self._apply_H_odd()

    def _E_Y(self, l: int) -> None:
        self._apply_SH_odd()
        self._E_Z(l)
        self._apply_Hdag_Sdag_odd()

    @staticmethod
    def _axis_gate(axis: str):
        if axis == 'X':
            return qml.RX
        if axis == 'Y':
            return qml.RY
        return qml.RZ

    def _basis_twirled_RZ(self, phi: float, wire: int, kind: str) -> None:
        if kind == 'H':
            qml.Hadamard(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.Hadamard(wires=wire)
        else:
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)

    def _parity_mask(self, l: int, sector: str) -> List[int]:
        base = [q for q in range(self.n_qubits) if (q % 3) != (l % 3)]
        sig = self._sigma(sector, l)
        mask = []
        blocked = set()
        for q in base:
            if q in blocked:
                continue
            mask.append(q)
            blocked.add((q + sig) % self.n_qubits)
        return mask

    def _givens_angles_for(self, q: int, l: int) -> Tuple[float, float]:
        idx1 = (self.theta1_a * q + self.theta1_b * l + self.theta1_c) % 4
        idx2 = (self.theta2_a * q + self.theta2_b * l + self.theta2_c) % 4
        return self._givens_angles[idx1], self._givens_angles[idx2]

    @staticmethod
    def _apply_givens(vec: np.ndarray, plane: str, theta: float) -> np.ndarray:
        # vec order: [Z, X, Y]
        c, s = math.cos(theta), math.sin(theta)
        z, x, y = vec[0], vec[1], vec[2]
        if plane == 'YZ':
            # rotate in (Y,Z): [z', y'] = [c*z - s*y, s*z + c*y]
            z_p = c * z - s * y
            y_p = s * z + c * y
            return np.array([z_p, x, y_p])
        else:  # 'XZ'
            # rotate in (X,Z): [z', x'] = [c*z - s*x, s*z + c*x]
            z_p = c * z - s * x
            x_p = s * z + c * x
            return np.array([z_p, x_p, y])

    # ----------------- Quantum feature map -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.x_dim, "Input must have shape (80,)"

        n = self.n_qubits
        N = self.x_dim
        hann = self._hann(N)

        for l in range(self.depth):
            alpha_l = 0.9 ** l

            # pre-transforms
            variant = 'A' if (l % 2 == 0) else 'B'
            x_D = self._srht(x, variant=variant)
            x_G = self._srht(x, variant=('B' if variant == 'A' else 'A')) * hann
            x_amp = self._srht(x, variant=variant)
            x_L = self._dct(x, kind=('II' if (l % 2 == 0) else 'IV'))

            # deterministic offsets
            offset_D = (7 * l) % N
            offset_L = (13 * l + 5) % N
            offset_G = (11 * l + 3) % N

            fam_vals_D = {}
            fam_vals_L = {}
            fam_vals_G = {}

            for s in (1, 2, 4, 8):
                vD = self._gather_scale(x_D, n, self._step_D, offset_D, l, s)
                vL = self._gather_scale(x_L, n, self._step_L, offset_L, l, s)
                vG = self._gather_scale(x_G, n, self._step_G, offset_G, l, s)
                if s in self.rho:
                    vD_half = self._gather_scale(x_D, n, self._step_D, offset_D, l, s // 2)
                    vL_half = self._gather_scale(x_L, n, self._step_L, offset_L, l, s // 2)
                    vG_half = self._gather_scale(x_G, n, self._step_G, offset_G, l, s // 2)
                    vD = self._anti_alias(vD, vD_half, s)
                    vL = self._anti_alias(vL, vL_half, s)
                    vG = self._anti_alias(vG, vG_half, s)
                fam_vals_D[s], _ = self._stdnorm(vD)
                fam_vals_L[s], _ = self._stdnorm(vL)
                fam_vals_G[s], _ = self._stdnorm(vG)

            # s=16 stacks only (even layers)
            s16_contrib_Z = np.zeros(n)
            s16_contrib_X = np.zeros(n)
            if (l % 2) == 0:
                s = 16
                vD16 = self._gather_scale(x_D, n, self._step_D, offset_D, l, s)
                vL16 = self._gather_scale(x_L, n, self._step_L, offset_L, l, s)
                vD16_half = self._gather_scale(x_D, n, self._step_D, offset_D, l, s // 2)
                vL16_half = self._gather_scale(x_L, n, self._step_L, offset_L, l, s // 2)
                vD16 = self._anti_alias(vD16, vD16_half, s)
                vL16 = self._anti_alias(vL16, vL16_half, s)
                vD16, _ = self._stdnorm(vD16)
                vL16, _ = self._stdnorm(vL16)
                s16_contrib_Z = alpha_l * self.beta[16] * vD16
                s16_contrib_X = alpha_l * self.beta[16] * vL16

            # cross-family fusion per scale
            PhiZ = {s: np.zeros(n) for s in (1, 2, 4, 8)}
            PhiX = {s: np.zeros(n) for s in (1, 2, 4, 8)}
            PhiY = {s: np.zeros(n) for s in (1, 2, 4, 8)}
            for s in (1, 2, 4, 8):
                R = self._mixer2x2(s, l)
                U = np.stack([fam_vals_D[s], fam_vals_L[s]], axis=0)
                ZX = (R @ U).T
                PhiZ[s] = alpha_l * self.beta[s] * ZX[:, 0]
                PhiX[s] = alpha_l * self.beta[s] * ZX[:, 1]
                PhiY[s] = alpha_l * self.beta[s] * fam_vals_G[s]

            # s=8 fused channels for parity blocks
            R8 = self._mixer2x2(8, l)
            ZX8 = (R8 @ np.stack([fam_vals_D[8], fam_vals_L[8]], axis=0)).T
            nuZ = ZX8[:, 0]
            nuX = ZX8[:, 1]
            nuY = fam_vals_G[8]

            # cross-scale micro-fusion (2,4,8) + s=1 bypass
            vZ = np.stack([PhiZ[2], PhiZ[4], PhiZ[8]], axis=1)
            vX = np.stack([PhiX[2], PhiX[4], PhiX[8]], axis=1)
            vY = np.stack([PhiY[2], PhiY[4], PhiY[8]], axis=1)
            tilZ = (vZ @ self._O_scale_Z.T)[:, 0]
            tilX = (vX @ self._O_scale_X.T)[:, 0]
            tilY = (vY @ self._O_scale_Y.T)[:, 0]
            barZ = tilZ + PhiZ[1] + s16_contrib_Z
            barX = tilX + PhiX[1] + s16_contrib_X
            barY = tilY + PhiY[1]

            # Per-wire Givens sector sweep: Ψ = G_YZ(theta1) G_XZ(theta2) [Z,X,Y]
            Psi = np.zeros((n, 3), dtype=float)
            for q in range(n):
                vec = np.array([barZ[q], barX[q], barY[q]])
                th1, th2 = self._givens_angles_for(q, l)
                v1 = self._apply_givens(vec, plane='XZ', theta=th2)
                v2 = self._apply_givens(v1, plane='YZ', theta=th1)
                Psi[q, :] = v2

            # Axis-twirled stack S_l
            for q in range(n):
                kinds = (
                    'H',
                    'HS' if ((q + l) % 2 == 0) else 'H',
                    'H' if ((q + 2 * l) % 3 != 0) else 'HS',
                )
                for i in range(3):
                    self._basis_twirled_RZ(phi=float(Psi[q, i]), wire=q, kind=kinds[i])

            # Echoed per-sector blocks for s in {1,2,4}
            phiZ_echo = np.zeros(n)
            phiX_echo = np.zeros(n)
            phiY_echo = np.zeros(n)
            for s in self.scales_echo:
                phiZ_echo += alpha_l * self.beta[s] * fam_vals_D[s]
                phiX_echo += alpha_l * self.beta[s] * fam_vals_L[s]
                phiY_echo += alpha_l * self.beta[s] * fam_vals_G[s]

            # M_Z
            self._E_Z(l)
            for q in range(n):
                qml.RZ(phi=float(phiZ_echo[q]), wires=q)
            self._E_Z(l)
            # M_X
            self._E_X(l)
            for q in range(n):
                qml.RX(phi=float(phiX_echo[q]), wires=q)
            self._E_X(l)
            # M_Y
            self._E_Y(l)
            for q in range(n):
                qml.RY(phi=float(phiY_echo[q]), wires=q)
            self._E_Y(l)

            # Echoed s=8 parity microblocks with exact K=2 cover masks
            # Z sector parity
            maskZ = self._parity_mask(l, 'Z')
            self._E_Z(l)
            for q in maskZ:
                axis = 'X' if (q % 2 == 0) else 'Y'
                Gate = self._axis_gate(axis)
                Gate(phi=float(self.gamma_par['Z'] * nuZ[q]), wires=q)
            self._E_Z(l)
            # X sector parity
            maskX = self._parity_mask(l, 'X')
            self._E_X(l)
            for q in maskX:
                axis = 'Z' if (q % 2 == 0) else 'Y'
                Gate = self._axis_gate(axis)
                Gate(phi=float(self.gamma_par['X'] * nuX[q]), wires=q)
            self._E_X(l)
            # Y sector parity
            maskY = self._parity_mask(l, 'Y')
            self._E_Y(l)
            for q in maskY:
                axis = 'X' if (q % 2 == 0) else 'Z'
                Gate = self._axis_gate(axis)
                Gate(phi=float(self.gamma_par['Y'] * nuY[q]), wires=q)
            self._E_Y(l)

            # Amplitude upload A_l (L1-balanced RY)
            weights = np.array([1.0, -1.0, 1.0, -1.0])
            weights = weights / np.sum(np.abs(weights))
            stride = 13
            for q in range(n):
                base = (11 * q + 7 * l) % N
                idxs = (base + np.arange(4) * stride) % N
                amp_val = float(np.dot(weights, x_amp[idxs]))
                qml.RY(phi=self.lambda_A * amp_val, wires=q)
