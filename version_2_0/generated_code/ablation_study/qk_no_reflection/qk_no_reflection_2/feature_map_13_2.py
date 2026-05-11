import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional
import pennylane as qml


class LATO3TwirlTrimKCoverQFM(BaseFeatureMap):
    """LAT‑O3 TwirlTrim KCover QFM: Basis‑Twirled Latin Sector Fusion + Trimmed Mid‑Harmonics + Split‑Axis Exact‑Cover Parity

    Number-of-qubits agnostic feature map implementing the described design.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers. Defaults to 3.
        alpha_base (float, optional): global layer amplitude for sector stacks. Defaults to 1.0.
        amp_scale (float, optional): RY amplitude-upload scale. Defaults to 1.30.
        gamma_par (float, optional): split-axis parity rotation scale. Defaults to 0.80.

    Notes:
        - Input x has length 80 with values in [0, 1].
        - No measurements are applied.
        - Defaults tuned for a 10-qubit noiseless simulator.
    """

    # Fixed schedules/constants (not exposed)
    _beta_vals: Dict[str, Dict[int, float]] = {
        'Z': {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15},
        'X': {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15},
        'Y': {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15},
    }
    _rho8: float = 0.3
    _rho16: float = 0.25
    _echo_beta3: float = 0.05  # tiny echoed s=3 weight

    # coprime hops with 80 and typical N
    _hop_D: int = 13
    _hop_L: int = 17
    _hop_G: int = 19
    _hop_A: int = 23

    # echo chords (wrapped mod n_qubits)
    _sigma_Z: int = 3
    _sigma_X: int = 4
    _sigma_Y: int = 5

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        alpha_base: float = 1.0,
        amp_scale: float = 1.30,
        gamma_par: float = 0.80,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.alpha_base: float = float(alpha_base)
        self.amp_scale: float = float(amp_scale)
        self.gamma_par: float = float(gamma_par)

        # caches set on first call
        self._N: Optional[int] = None
        self._M_SRHT_A: Optional[np.ndarray] = None
        self._M_SRHT_B: Optional[np.ndarray] = None
        self._M_DCT_II: Optional[np.ndarray] = None
        self._M_DCT_IV: Optional[np.ndarray] = None
        self._chirp_cos: Optional[np.ndarray] = None
        self._chirp_sin: Optional[np.ndarray] = None
        self._perm_stride: Optional[int] = None

    # ------------------- classical transforms -------------------
    def _make_orthogonal_from_seed(self, N: int, seed: int) -> np.ndarray:
        i = np.arange(N, dtype=float)[:, None]
        j = np.arange(N, dtype=float)[None, :]
        G = np.sin((i + 1) * (j + 1) * 0.017 + 0.13 * seed) + np.cos((i + seed) * (j + 3) * 0.019)
        Q, _ = np.linalg.qr(G)
        if np.linalg.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        return Q

    def _make_dct_ii(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        mat = np.cos(np.pi / N * (n + 0.5) * k)
        mat[0, :] = mat[0, :] / np.sqrt(2)
        mat *= np.sqrt(2 / N)
        return mat

    def _make_dct_iv(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        mat = np.cos(np.pi / N * (n + 0.5) * (k + 0.5))
        mat *= np.sqrt(2 / N)
        return mat

    def _make_chirps(self, N: int, tile: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        chirp_cos = np.zeros((N,))
        chirp_sin = np.zeros((N,))
        for t in range(0, N, tile):
            n = np.arange(tile)
            w = 0.5 * (1 - np.cos(2 * np.pi * (n + 1) / (tile + 1)))
            phi = 2 * np.pi * ((n + 0.5) ** 2) / (2 * tile)
            chirp_cos[t : t + tile] = w * np.cos(phi)
            chirp_sin[t : t + tile] = w * np.sin(phi)
        return chirp_cos, chirp_sin

    def _setup_dimension(self, N: int) -> None:
        if self._N == N:
            return
        self._N = N
        self._M_SRHT_A = self._make_orthogonal_from_seed(N=N, seed=1)
        self._M_SRHT_B = self._make_orthogonal_from_seed(N=N, seed=3)
        self._M_DCT_II = self._make_dct_ii(N=N)
        self._M_DCT_IV = self._make_dct_iv(N=N)
        self._chirp_cos, self._chirp_sin = self._make_chirps(N=N, tile=8)
        # pick coprime stride for Π_l
        for s in [3, 5, 7, 9, 11, 13, 17, 19]:
            if np.gcd(s, self.n_qubits) == 1:
                self._perm_stride = s
                break
        if self._perm_stride is None:
            self._perm_stride = 1  # fallback safe

    # ------------------- utilities -------------------
    @staticmethod
    def _wrap_index(i: int, N: int) -> int:
        return int(i % N)

    def _pool_scale(self, vec: np.ndarray, center: int, s: int, rho: float = 0.0) -> float:
        N = vec.shape[0]
        if s <= 1:
            return float(vec[self._wrap_index(center, N)])
        idxs = [(center + k) % N for k in range(s)]
        base = float(np.mean(vec[idxs]))
        if s >= 8 and rho != 0.0:
            half = s // 2
            idxs_h = [((center + half) + k) % N for k in range(s)]
            neigh = float(np.mean(vec[idxs_h]))
            return base + rho * neigh
        return base

    def _mix2(self, a: float, b: float, kappa: int) -> Tuple[float, float]:
        if kappa == 0:
            c = np.cos(np.pi / 4)
            s = np.sin(np.pi / 4)
            return (c * a + s * b, -s * a + c * b)
        elif kappa == 1:
            c = np.cos(-np.pi / 4)
            s = np.sin(-np.pi / 4)
            return (c * a + s * b, -s * a + c * b)
        else:
            return (b, a)

    def _o3_matrix(self, q: int, l: int) -> np.ndarray:
        k = (2 * q + 1 * l + 1) % 3
        if k == 0:
            return np.eye(3)
        elif k == 1:
            th = np.pi / 3
            c, s = np.cos(th), np.sin(th)
            return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        else:
            th = np.pi / 3
            c, s = np.cos(th), np.sin(th)
            return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])

    def _apply_B(self, wire: int, kind: str) -> None:
        if kind == 'H':
            qml.Hadamard(wires=wire)
        else:
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)

    def _apply_B_dagger(self, wire: int, kind: str) -> None:
        if kind == 'H':
            qml.Hadamard(wires=wire)
        else:
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)

    def _echo_entangler(self, alpha: str, layer: int) -> None:
        # Basis pre-rotation for X/Y sectors on odd wires
        if alpha == 'X':
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
        elif alpha == 'Y':
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.S(wires=q)
                    qml.Hadamard(wires=q)
        # CZ graph with chord
        sig = {'Z': self._sigma_Z, 'X': self._sigma_X, 'Y': self._sigma_Y}[alpha]
        offsets = [1, 2, sig]
        for off in offsets:
            for q in range(self.n_qubits):
                t = (q + off) % self.n_qubits
                if q < t:
                    qml.CZ(wires=[q, t])
        # Undo basis
        if alpha == 'X':
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
        elif alpha == 'Y':
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
                    qml.adjoint(qml.S)(wires=q)

    def _echo_sandwich(self, alpha: str, layer: int, angles: List[float], axis: str) -> None:
        self._echo_entangler(alpha=alpha, layer=layer)
        for q, phi in enumerate(angles):
            if axis == 'Z':
                qml.RZ(phi=phi, wires=q)
            elif axis == 'X':
                qml.RX(phi=phi, wires=q)
            else:
                qml.RY(phi=phi, wires=q)
        self._echo_entangler(alpha=alpha, layer=layer)

    def _permute_stride(self, layer: int) -> None:
        # Disjoint transpositions with stride s, alternating sign each layer
        s = int(self._perm_stride if self._perm_stride is not None else 1)
        sign = 1 if (layer % 2 == 0) else -1
        used = set()
        for q in range(self.n_qubits):
            if q in used:
                continue
            t = (q + sign * s) % self.n_qubits
            if q == t or t in used:
                continue
            # ensure unique pair
            used.add(q)
            used.add(t)
            qml.SWAP(wires=[q, t])

    # ------------------- main circuit -------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        N = int(x.shape[0])
        self._setup_dimension(N=N)

        x_center = x - float(np.mean(x))

        for l in range(self.depth):
            # Pre-transforms
            x_D = (self._M_SRHT_A if (l % 2 == 0) else self._M_SRHT_B) @ x_center
            x_G = (self._M_SRHT_B if (l % 2 == 0) else self._M_SRHT_A) @ x_center
            x_L = (self._M_DCT_II if (l % 2 == 0) else self._M_DCT_IV) @ x
            x_amp = (self._M_SRHT_A if (l % 2 == 0) else self._M_SRHT_B) @ x

            alpha_l = self.alpha_base * (1.0 - 0.08 * l)

            # Amplitude upload A_l via RY
            for q in range(self.n_qubits):
                idxs = [
                    (q * self._hop_A + 11 * l + 7 * t) % N for t in range(4)
                ]
                vals = x_amp[idxs]
                w = np.ones_like(vals) / float(len(vals))
                angle = self.amp_scale * float(np.dot(w, vals))
                qml.RY(phi=angle, wires=q)

            # Sector stacks S_l with Latin O3 and basis twirls
            nuZ_8: List[float] = [0.0] * self.n_qubits
            nuX_8: List[float] = [0.0] * self.n_qubits
            nuY_8: List[float] = [0.0] * self.n_qubits

            for q in range(self.n_qubits):
                z_acc = 0.0
                x_acc = 0.0
                y_acc = 0.0
                for s in [1, 2, 4, 8]:
                    rD = (self._hop_D * q + 9 * l + 3 * s) % N
                    rL = (self._hop_L * q + 7 * l + 5 * s) % N
                    rG = (self._hop_G * q + 5 * l + 11 * s) % N

                    rho = self._rho8 if s == 8 else 0.0
                    yD = self._pool_scale(x_D, rD, s=s, rho=rho)
                    yL = self._pool_scale(x_L, rL, s=s, rho=rho)

                    kappa = (1 * s + 2 * l) % 3
                    zeta1, zeta2 = self._mix2(yD, yL, kappa=kappa)

                    betaZ = self._beta_vals['Z'][s]
                    betaX = self._beta_vals['X'][s]
                    z_acc += alpha_l * betaZ * zeta1
                    x_acc += alpha_l * betaX * zeta2

                    if s == 8:
                        tile_start = (rG // 8) * 8
                        seg = x_G[tile_start : tile_start + 8]
                        cos_seg = self._chirp_cos[tile_start : tile_start + 8]
                        sin_seg = self._chirp_sin[tile_start : tile_start + 8]
                        c = float(np.dot(seg, cos_seg))
                        s_val = float(np.dot(seg, sin_seg))
                        fused = (c - s_val) / np.sqrt(8.0)
                        betaY = self._beta_vals['Y'][8]
                        y_acc += alpha_l * betaY * fused
                        # record s=8 fused signals for parity ν^α
                        nuZ_8[q] = float(zeta1)
                        nuX_8[q] = float(zeta2)
                        nuY_8[q] = float(fused)
                    else:
                        betaY = self._beta_vals['Y'][s]
                        yG = self._pool_scale(x_G, rG, s=s, rho=0.0)
                        y_acc += alpha_l * betaY * yG

                # s=16 stacks only on even layers
                if (l % 2) == 0:
                    rD16 = (self._hop_D * q + 9 * l + 48) % N
                    rL16 = (self._hop_L * q + 7 * l + 32) % N
                    yD16 = self._pool_scale(x_D, rD16, s=16, rho=self._rho16)
                    yL16 = self._pool_scale(x_L, rL16, s=16, rho=self._rho16)
                    k16 = (16 + 2 * l) % 3
                    z1_16, z2_16 = self._mix2(yD16, yL16, kappa=k16)
                    z_acc += alpha_l * self._beta_vals['Z'][16] * z1_16
                    x_acc += alpha_l * self._beta_vals['X'][16] * z2_16

                # Latin O3 sector fusion and basis twirl mapping
                vec = np.array([z_acc, x_acc, y_acc])
                O = self._o3_matrix(q=q, l=l)
                psi = O @ vec
                for i in range(3):
                    kind = 'H' if ((q + l + i) % 2 == 0) else 'HS'
                    self._apply_B(wire=q, kind=kind)
                    qml.RZ(phi=float(psi[i]), wires=q)
                    self._apply_B_dagger(wire=q, kind=kind)

            # Split-axis exact-cover parity at s=8 using ν^α
            clsA = (l % 3)
            clsB = ((l + 1) % 3)
            for alpha, nu, axes in [
                ('Z', nuZ_8, ('X', 'Y')),
                ('X', nuX_8, ('Z', 'Y')),
                ('Y', nuY_8, ('X', 'Z')),
            ]:
                angA = [0.0] * self.n_qubits
                angB = [0.0] * self.n_qubits
                sig = {'Z': self._sigma_Z, 'X': self._sigma_X, 'Y': self._sigma_Y}[alpha]
                for q in range(self.n_qubits):
                    cls = (q + sig * l) % 3
                    if cls == clsA:
                        angA[q] = self.gamma_par * float(nu[q])
                    elif cls == clsB:
                        angB[q] = self.gamma_par * float(nu[q])
                # E_alpha [R_axisA on A; R_axisB on B] E_alpha
                self._echo_entangler(alpha=alpha, layer=l)
                for q in range(self.n_qubits):
                    if angA[q] != 0.0:
                        if axes[0] == 'Z':
                            qml.RZ(phi=angA[q], wires=q)
                        elif axes[0] == 'X':
                            qml.RX(phi=angA[q], wires=q)
                        else:
                            qml.RY(phi=angA[q], wires=q)
                for q in range(self.n_qubits):
                    if angB[q] != 0.0:
                        if axes[1] == 'Z':
                            qml.RZ(phi=angB[q], wires=q)
                        elif axes[1] == 'X':
                            qml.RX(phi=angB[q], wires=q)
                        else:
                            qml.RY(phi=angB[q], wires=q)
                self._echo_entangler(alpha=alpha, layer=l)

            # Echoed small-scale sets M_alpha for s in {1,2,3,4}, with tiny s=3
            angles_Z: List[float] = []
            angles_X: List[float] = []
            angles_Y: List[float] = []
            for q in range(self.n_qubits):
                accZ = 0.0
                accX = 0.0
                accY = 0.0
                for s in [1, 2, 4]:
                    rD = (self._hop_D * q + 13 * l + 2 * s) % N
                    rL = (self._hop_L * q + 11 * l + 4 * s) % N
                    rG = (self._hop_G * q + 7 * l + 6 * s) % N
                    accZ += alpha_l * self._beta_vals['Z'][s] * self._pool_scale(x_D, rD, s=s, rho=0.0)
                    accX += alpha_l * self._beta_vals['X'][s] * self._pool_scale(x_L, rL, s=s, rho=0.0)
                    accY += alpha_l * self._beta_vals['Y'][s] * self._pool_scale(x_G, rG, s=s, rho=0.0)
                # tiny s=3 echo
                rD3 = (self._hop_D * q + 3 * l + 3) % N
                rL3 = (self._hop_L * q + 5 * l + 9) % N
                rG3 = (self._hop_G * q + 7 * l + 15) % N
                accZ += alpha_l * self._echo_beta3 * self._pool_scale(x_D, rD3, s=3, rho=0.0)
                accX += alpha_l * self._echo_beta3 * self._pool_scale(x_L, rL3, s=3, rho=0.0)
                accY += alpha_l * self._echo_beta3 * self._pool_scale(x_G, rG3, s=3, rho=0.0)
                angles_Z.append(float(accZ))
                angles_X.append(float(accX))
                angles_Y.append(float(accY))

            self._echo_sandwich(alpha='Z', layer=l, angles=angles_Z, axis='Z')
            self._echo_sandwich(alpha='X', layer=l, angles=angles_X, axis='X')
            self._echo_sandwich(alpha='Y', layer=l, angles=angles_Y, axis='Y')

            # Π_l permutation by disjoint stride swaps
            self._permute_stride(layer=l)
