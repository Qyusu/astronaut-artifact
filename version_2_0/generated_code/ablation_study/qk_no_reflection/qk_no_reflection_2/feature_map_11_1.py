import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Tuple, List
import pennylane as qml


class LATO3EchoKCoverS1FeatureMap(BaseFeatureMap):
    """LAT‑O3 EchoKCover‑S1 QFM: Latin Per‑Wire Sector Fusion + Echoed K‑Cover Parity + s=1 Restore

    Args:
        BaseFeatureMap: base feature map class

    Notes:
        - Works for any qubit count dynamically; tuned for n_qubits=10 by default.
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
        latin_a: int = 2,
        latin_b: int = 1,
        latin_c: int = 1,
        seed: int = 23,
    ) -> None:
        """Initialize the LAT‑O3 EchoKCover‑S1 feature map class.

        Args:
            n_qubits (int): number of qubits
            depth (int): number of feature-map layers (circuit depth)
            lambda_A (float): amplitude upload scale for RY stack
            gamma_par_z (float): echoed parity rotation scale (Z sector)
            gamma_par_x (float): echoed parity rotation scale (X sector)
            gamma_par_y (float): echoed parity rotation scale (Y sector)
            latin_a (int): Latin O3 schedule coefficient a (coprime-ish small)
            latin_b (int): Latin O3 schedule coefficient b
            latin_c (int): Latin O3 schedule coefficient c
            seed (int): PRNG seed for fixed transforms
        """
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
        self.latin_a: int = int(latin_a)
        self.latin_b: int = int(latin_b)
        self.latin_c: int = int(latin_c)
        self.seed: int = int(seed)

        # scales and coefficients
        self.scales_stack: Tuple[int, ...] = (1, 2, 4, 8)
        self.scales_echo: Tuple[int, ...] = (1, 2, 4)
        self.beta = {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}
        self.rho = {8: 0.3, 16: 0.25}

        # dimension details
        self.x_dim: int = 80
        self._M_srht: int = 1 << (self.x_dim - 1).bit_length()  # next power of two (>=80) => 128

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

        # micro-fusion O_scale for each sector (3x3 orthonormal via two plane rotations)
        self._O_scale_Z = self._O3x3(theta12=0.7, theta23=-0.55)
        self._O_scale_X = self._O3x3(theta12=-0.5, theta23=0.8)
        self._O_scale_Y = self._O3x3(theta12=0.6, theta23=0.4)

        # 2x2 orthonormal mixers per scale family R_+, R_-, and SWAP
        t = 0.45  # fixed angle for R_+/-
        self._R_plus = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        self._R_minus = np.array([[np.cos(-t), np.sin(-t)], [-np.sin(-t), np.cos(-t)]])
        self._R_swap = np.array([[0.0, 1.0], [1.0, 0.0]])

        # Latin O3 options (3x3), mix sector pairs: Z<->X, Z<->Y, X<->Y
        self._O_A = self._O_lat_mix(0, 1, angle=np.pi / 4)  # Z/X mix
        self._O_B = self._O_lat_mix(0, 2, angle=np.pi / 4)  # Z/Y mix
        self._O_C = self._O_lat_mix(1, 2, angle=np.pi / 4)  # X/Y mix

        # coprime chord bases per sector (will be adapted to n_qubits per layer)
        self._sigma_base = {'Z': 3, 'X': 5, 'Y': 7}

        # index strides per family (coprime to 80 for uniform reuse)
        self._step_D = 17
        self._step_L = 29
        self._step_G = 11

    # ----------------- Classical helpers -----------------
    @staticmethod
    def _O3x3(theta12: float, theta23: float) -> np.ndarray:
        # Compose rotations in 3D: first in plane (1,2), then in plane (2,3)
        c1, s1 = np.cos(theta12), np.sin(theta12)
        c2, s2 = np.cos(theta23), np.sin(theta23)
        R12 = np.array([[1.0, 0.0, 0.0], [0.0, c1, -s1], [0.0, s1, c1]])
        R23 = np.array([[c2, -s2, 0.0], [s2, c2, 0.0], [0.0, 0.0, 1.0]])
        return R23 @ R12

    @staticmethod
    def _O_lat_mix(i: int, j: int, angle: float) -> np.ndarray:
        # 3x3 identity with a 2D rotation in the (i,j) plane
        O = np.eye(3)
        c, s = np.cos(angle), np.sin(angle)
        O[i, i], O[j, j] = c, c
        O[i, j], O[j, i] = -s, s
        return O

    @staticmethod
    def _build_dct_ii(N: int) -> np.ndarray:
        # Orthonormal DCT-II matrix
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        M = np.cos(np.pi * (n + 0.5) * k / N)
        M *= np.sqrt(2.0 / N)
        M[0, :] *= 1 / np.sqrt(2.0)
        return M

    @staticmethod
    def _build_dct_iv(N: int) -> np.ndarray:
        # Orthonormal DCT-IV matrix
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        M = np.cos(np.pi * (n + 0.5) * (k + 0.5) / N)
        M *= np.sqrt(2.0 / N)
        return M

    @staticmethod
    def _fwht_inplace(a: np.ndarray) -> None:
        # Inplace Fast Walsh-Hadamard Transform, length power of two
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
        # SRHT: y = P H D x_pad, then take first 80 entries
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
        # coprime chord hop adapted per layer
        base = self._sigma_base[sector]
        n = self.n_qubits
        s = (base + l) % n or 1
        # ensure coprime with n and not trivial 1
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
        # κ_s(l) = (a_s*s + b_s*l + c_s) mod 3 with fixed a_s=1, b_s=2, c_s=1
        a_s, b_s, c_s = 1, 2, 1
        k = (a_s * s + b_s * l + c_s) % 3
        if k == 0:
            return self._R_plus
        if k == 1:
            return self._R_minus
        return self._R_swap

    def _latin_O3(self, q: int, l: int) -> np.ndarray:
        k = (self.latin_a * q + self.latin_b * l + self.latin_c) % 3
        if k == 0:
            return self._O_A
        if k == 1:
            return self._O_B
        return self._O_C

    def _gather_scale(self, vec: np.ndarray, n: int, step: int, offset: int, l: int, s: int) -> np.ndarray:
        # deterministic per-wire index mapping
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
        # CZ on ring: NN, NNN, and chord σ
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
        else:  # 'HS'
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)

    def _parity_mask(self, l: int, sector: str) -> List[int]:
        # exact K=2 cover over 3-layer cycle: exclude q with q%3==l%3
        base = [q for q in range(self.n_qubits) if (q % 3) != (l % 3)]
        # chord-aware: avoid selecting both q and q+σ in same layer mask
        sig = self._sigma(sector, l)
        chosen = set()
        mask = []
        blocked = set()
        for q in base:
            if q in blocked:
                continue
            mask.append(q)
            chosen.add(q)
            blocked.add((q + sig) % self.n_qubits)
        return mask

    # ----------------- Quantum feature map -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # validate
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.x_dim, "Input must have shape (80,)"

        n = self.n_qubits
        N = self.x_dim

        # reusable Hann window for G sector
        hann = self._hann(N)

        for l in range(self.depth):
            alpha_l = 0.9 ** l

            # family pre-transforms (orthonormal)
            # D/G/amp alternate SRHT^A / SRHT^B; L alternates DCT-II / DCT-IV
            variant = 'A' if (l % 2 == 0) else 'B'
            x_D = self._srht(x, variant=variant)
            x_G = self._srht(x, variant=('B' if variant == 'A' else 'A')) * hann
            x_amp = self._srht(x, variant=variant)
            x_L = self._dct(x, kind=('II' if (l % 2 == 0) else 'IV'))

            # per-scale per-family wire values
            # gather using deterministic coprime steps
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

            # optional s=16 into stacks (even layers only)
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
                # cross-family mixer not applied for s=16 (stacks-only); map to Z and X
                s16_contrib_Z = alpha_l * self.beta[16] * vD16
                s16_contrib_X = alpha_l * self.beta[16] * vL16

            # cross-family fusion per scale (D/L -> Z/X via 2x2 mixer; G -> Y)
            PhiZ = {s: np.zeros(n) for s in (1, 2, 4, 8)}
            PhiX = {s: np.zeros(n) for s in (1, 2, 4, 8)}
            PhiY = {s: np.zeros(n) for s in (1, 2, 4, 8)}
            for s in (1, 2, 4, 8):
                R = self._mixer2x2(s, l)
                U = np.stack([fam_vals_D[s], fam_vals_L[s]], axis=0)  # shape (2, n)
                ZX = (R @ U).T  # shape (n, 2)
                PhiZ[s] = alpha_l * self.beta[s] * ZX[:, 0]
                PhiX[s] = alpha_l * self.beta[s] * ZX[:, 1]
                PhiY[s] = alpha_l * self.beta[s] * fam_vals_G[s]

            # s=8 arrays for parity microblocks (normalized already)
            nuZ = fam_vals_D[8]  # from D8/L8 fused? use D8 channel pre-mix and L8 in mixer below; parity uses linear D8/L8 fused -> take R on (D8,L8)
            nuX = fam_vals_L[8]
            # refined: R on (D8,L8)
            R8 = self._mixer2x2(8, l)
            ZX8 = (R8 @ np.stack([fam_vals_D[8], fam_vals_L[8]], axis=0)).T
            nuZ = ZX8[:, 0]
            nuX = ZX8[:, 1]
            nuY = fam_vals_G[8]

            # cross-scale micro-fusion (2,4,8) + s=1 bypass
            vZ = np.stack([PhiZ[2], PhiZ[4], PhiZ[8]], axis=1)  # (n,3)
            vX = np.stack([PhiX[2], PhiX[4], PhiX[8]], axis=1)
            vY = np.stack([PhiY[2], PhiY[4], PhiY[8]], axis=1)
            tilZ = (vZ @ self._O_scale_Z.T)[:, 0]
            tilX = (vX @ self._O_scale_X.T)[:, 0]
            tilY = (vY @ self._O_scale_Y.T)[:, 0]
            barZ = tilZ + PhiZ[1] + s16_contrib_Z
            barX = tilX + PhiX[1] + s16_contrib_X
            barY = tilY + PhiY[1]

            # Latin per-wire sector fusion into 3 phases Ψ_i
            Psi = np.zeros((n, 3), dtype=float)
            for q in range(n):
                O3 = self._latin_O3(q, l)
                vec = np.array([barZ[q], barX[q], barY[q]])
                Psi[q, :] = O3 @ vec

            # Axis-twirled stack S_l
            for q in range(n):
                # use two kinds B in {H, HS}
                kinds = (
                    'H',
                    'HS' if ((q + l) % 2 == 0) else 'H',
                    'H' if ((q + l) % 3 != 0) else 'HS',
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
            # sector Z: axes alternate X/Y; X: Z/Y; Y: X/Z
            # masks are chord-aware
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

            # Amplitude upload A_l with L1-balanced weights
            # per wire choose 4 indices T_{l,q} and weights summing to L1=1
            weights = np.array([1.0, -1.0, 1.0, -1.0])
            weights = weights / np.sum(np.abs(weights))
            stride = 13
            for q in range(n):
                base = (11 * q + 7 * l) % N
                idxs = (base + np.arange(4) * stride) % N
                amp_val = float(np.dot(weights, x_amp[idxs]))
                qml.RY(phi=self.lambda_A * amp_val, wires=q)
