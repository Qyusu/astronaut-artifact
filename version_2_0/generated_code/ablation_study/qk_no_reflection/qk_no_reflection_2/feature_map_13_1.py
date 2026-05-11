import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional
import pennylane as qml


class LATO3TwirlPruneKCoverQFM(BaseFeatureMap):
    """LAT-O3 TwirlPrune KCover QFM: Basis‑Twirled Latin Sector Fusion + Pruned Mid‑Harmonics + Split‑Axis Exact‑Cover Parity

    Dynamic, number-of-qubits agnostic feature map implementing the described idea.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers L. Defaults to 3.
        alpha_base (float, optional): global layer amplitude for sector stacks (Φ). Defaults to 1.0.
        amp_scale (float, optional): RY amplitude upload scaling λ_A. Defaults to 1.35.
        gamma_par (float, optional): split-axis parity rotation scale γ_par. Defaults to 0.75.

    Notes:
        - Input x is length 80 in [0,1].
        - No measurements are performed.
        - Works for any n_qubits; defaults tuned for n_qubits=10 noiseless simulator.
    """

    # fixed constants and schedules (not exposed as __init__ args per guideline)
    _beta_vals: Dict[str, Dict[int, float]] = {
        # sector decays per scale s
        'Z': {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15},
        'X': {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15},
        'Y': {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15},
    }
    _rho8: float = 0.3
    _rho16: float = 0.25
    _echo_beta3: float = 0.06  # tiny echoed s=3 contribution

    # coprime hops for index selection (w.r.t. 80 and typical N)
    _hop_D: int = 13
    _hop_L: int = 17
    _hop_G: int = 19
    _hop_A: int = 23  # amplitude channel hop

    # echo chords (coprime to typical n_qubits=10); wrapped modulo n_qubits
    _sigma_Z: int = 3
    _sigma_X: int = 4
    _sigma_Y: int = 5

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        alpha_base: float = 1.0,
        amp_scale: float = 1.35,
        gamma_par: float = 0.75,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.alpha_base: float = float(alpha_base)
        self.amp_scale: float = float(amp_scale)
        self.gamma_par: float = float(gamma_par)

        # dimension-dependent caches (initialized on first call)
        self._N: Optional[int] = None
        self._M_SRHT_A: Optional[np.ndarray] = None
        self._M_SRHT_B: Optional[np.ndarray] = None
        self._M_DCT_II: Optional[np.ndarray] = None
        self._M_DCT_IV: Optional[np.ndarray] = None
        self._chirp_cos: Optional[np.ndarray] = None
        self._chirp_sin: Optional[np.ndarray] = None

    # ===================== helpers: classical transforms =====================
    def _make_orthogonal_from_seed(self, N: int, seed: int) -> np.ndarray:
        # Deterministic orthogonal matrix via QR of a structured matrix
        i = np.arange(N, dtype=float)[:, None]
        j = np.arange(N, dtype=float)[None, :]
        G = np.sin((i + 1) * (j + 1) * 0.017 + 0.13 * seed) + np.cos((i + seed) * (j + 3) * 0.019)
        Q, R = np.linalg.qr(G)
        # enforce right-handed (det>0)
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
        # per-tile quadratic phase chirps for s=8 cas-chirplet
        chirp_cos = np.zeros((N,))
        chirp_sin = np.zeros((N,))
        for t in range(0, N, tile):
            n = np.arange(tile)
            # window (Hann) and chirp phase
            w = 0.5 * (1 - np.cos(2 * np.pi * (n + 1) / (tile + 1)))
            phi = 2 * np.pi * ((n + 0.5) ** 2) / (2 * tile)
            chirp_cos[t : t + tile] = w * np.cos(phi)
            chirp_sin[t : t + tile] = w * np.sin(phi)
        # L2 normalize per tile implicitly by window, keep as-is
        return chirp_cos, chirp_sin

    def _setup_dimension(self, N: int) -> None:
        if self._N == N:
            return
        self._N = N
        # Orthonormal pre-transforms (SRHT surrogates)
        self._M_SRHT_A = self._make_orthogonal_from_seed(N=N, seed=1)
        self._M_SRHT_B = self._make_orthogonal_from_seed(N=N, seed=3)
        # DCT variants for L channel
        self._M_DCT_II = self._make_dct_ii(N=N)
        self._M_DCT_IV = self._make_dct_iv(N=N)
        # Chirplet (s=8 cas-chirplet fusion)
        self._chirp_cos, self._chirp_sin = self._make_chirps(N=N, tile=8)

    # ===================== helpers: indices and pooling =====================
    @staticmethod
    def _wrap_index(i: int, N: int) -> int:
        return int(i % N)

    def _pool_scale(self, vec: np.ndarray, center: int, s: int, rho: float = 0.0) -> float:
        # mean over window of length s centered at center (start at center)
        N = vec.shape[0]
        if s <= 1:
            base = vec[self._wrap_index(center, N)]
            return float(base)
        # primary window
        idxs = [(center + k) % N for k in range(s)]
        base = float(np.mean(vec[idxs]))
        if s >= 8 and rho != 0.0:
            # half-stride neighbor
            half = s // 2
            idxs_h = [((center + half) + k) % N for k in range(s)]
            neigh = float(np.mean(vec[idxs_h]))
            return base + rho * neigh
        return base

    # 2x2 mixer R_s(l) in {R+, R-, swap}
    def _mix2(self, a: float, b: float, kappa: int) -> Tuple[float, float]:
        if kappa == 0:
            # R+ : +pi/4
            c = np.cos(np.pi / 4)
            s = np.sin(np.pi / 4)
            return (c * a + s * b, -s * a + c * b)
        elif kappa == 1:
            # R- : -pi/4
            c = np.cos(-np.pi / 4)
            s = np.sin(-np.pi / 4)
            return (c * a + s * b, -s * a + c * b)
        else:
            # swap
            return (b, a)

    # Latin O3(q,l) matrices
    def _o3_matrix(self, q: int, l: int) -> np.ndarray:
        # κ(q,l) = (a q + b l + c) mod 3 with fixed a=2,b=1,c=1
        k = (2 * q + 1 * l + 1) % 3
        if k == 0:
            # O_A = I
            return np.eye(3)
        elif k == 1:
            # O_B: rotate Z<->X plane by 60 deg
            th = np.pi / 3
            c, s = np.cos(th), np.sin(th)
            M = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
            return M
        else:
            # O_C: rotate X<->Y plane by 60 deg
            th = np.pi / 3
            c, s = np.cos(th), np.sin(th)
            M = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
            return M

    # basis wrappers B in {H, HS}
    def _apply_B(self, wire: int, kind: str) -> None:
        if kind == 'H':
            qml.Hadamard(wires=wire)
        else:  # 'HS'
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)

    def _apply_B_dagger(self, wire: int, kind: str) -> None:
        if kind == 'H':
            qml.Hadamard(wires=wire)
        else:  # 'HS'
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)

    # Echo entangler E_alpha
    def _echo_entangler(self, alpha: str, layer: int) -> None:
        # Build E_Z then basis-conjugate for X and Y on odd wires
        # Pre-basis for X/Y
        if alpha == 'X':
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
        elif alpha == 'Y':
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.S(wires=q)
                    qml.Hadamard(wires=q)
        # E_Z structure
        sig = { 'Z': self._sigma_Z, 'X': self._sigma_X, 'Y': self._sigma_Y }[alpha]
        offsets = [1, 2, sig]
        for off in offsets:
            for q in range(self.n_qubits):
                t = (q + off) % self.n_qubits
                if q < t:
                    qml.CZ(wires=[q, t])
        # Post-basis for X/Y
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
        # E_alpha [ prod_q R_axis(angles[q]) ] E_alpha
        self._echo_entangler(alpha=alpha, layer=layer)
        for q, phi in enumerate(angles):
            if axis == 'Z':
                qml.RZ(phi=phi, wires=q)
            elif axis == 'X':
                qml.RX(phi=phi, wires=q)
            else:
                qml.RY(phi=phi, wires=q)
        self._echo_entangler(alpha=alpha, layer=layer)

    def _permute_brickwork(self, layer: int) -> None:
        # simple stride-2 brickwork SWAP pattern as Π_l
        start = 0 if (layer % 2 == 0) else 1
        for q in range(start, self.n_qubits - 1, 2):
            qml.SWAP(wires=[q, q + 1])

    # ===================== main feature map =====================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        N = int(x.shape[0])
        self._setup_dimension(N=N)

        # center for some channels to increase isotropy
        x_center = x - float(np.mean(x))

        for l in range(self.depth):
            # Pre-transforms per family
            x_D = (self._M_SRHT_A if (l % 2 == 0) else self._M_SRHT_B) @ x_center
            x_G = (self._M_SRHT_B if (l % 2 == 0) else self._M_SRHT_A) @ x_center
            x_L = (self._M_DCT_II if (l % 2 == 0) else self._M_DCT_IV) @ x
            x_amp = (self._M_SRHT_A if (l % 2 == 0) else self._M_SRHT_B) @ x

            alpha_l = self.alpha_base * (1.0 - 0.08 * l)

            # A_l: amplitude re-upload via RY
            for q in range(self.n_qubits):
                # coprime-hop based subset T_{l,q}
                idxs = [
                    (q * self._hop_A + 11 * l + 7 * t) % N for t in range(4)
                ]
                vals = x_amp[idxs]
                w = np.ones_like(vals) / float(len(vals))
                angle = self.amp_scale * float(np.dot(w, vals))
                qml.RY(phi=angle, wires=q)

            # Sector stacks S_l with basis twirl B in {H, HS}
            # Precompute per-wire sector aggregates Φ^{(α)}
            phi_Z_acc: List[float] = []
            phi_X_acc: List[float] = []
            phi_Y_acc: List[float] = []

            for q in range(self.n_qubits):
                # per-scale contributions
                z_contrib = 0.0
                x_contrib = 0.0
                y_contrib = 0.0
                for s in [1, 2, 4, 8]:
                    # index schedules with coprime hops and layer-dependent bias
                    rD = (self._hop_D * q + 9 * l + 3 * s) % N
                    rL = (self._hop_L * q + 7 * l + 5 * s) % N
                    rG = (self._hop_G * q + 5 * l + 11 * s) % N

                    # pooling per scale, with anti-alias for s>=8
                    rho = self._rho8 if s == 8 else 0.0
                    yD = self._pool_scale(x_D, rD, s=s, rho=rho)
                    yL = self._pool_scale(x_L, rL, s=s, rho=rho)

                    # 2x2 DL mixer select
                    kappa = (1 * s + 2 * l + 0) % 3
                    zeta1, zeta2 = self._mix2(yD, yL, kappa=kappa)

                    betaZ = self._beta_vals['Z'][s]
                    betaX = self._beta_vals['X'][s]
                    z_contrib += alpha_l * betaZ * zeta1
                    x_contrib += alpha_l * betaX * zeta2

                    # G channel for Y sector
                    if s == 8:
                        # cas-chirplet fusion within tile of size 8
                        tile_start = (rG // 8) * 8
                        seg = x_G[tile_start : tile_start + 8]
                        cos_seg = self._chirp_cos[tile_start : tile_start + 8]
                        sin_seg = self._chirp_sin[tile_start : tile_start + 8]
                        c = float(np.dot(seg, cos_seg))
                        s_val = float(np.dot(seg, sin_seg))
                        fused = (c - s_val) / np.sqrt(8.0)
                        betaY = self._beta_vals['Y'][8]
                        y_contrib += alpha_l * betaY * fused
                    else:
                        betaY = self._beta_vals['Y'][s]
                        yG = self._pool_scale(x_G, rG, s=s, rho=0.0)
                        y_contrib += alpha_l * betaY * yG

                # small s=16 gated to stacks on even layers
                if (l % 2) == 0:
                    rD16 = (self._hop_D * q + 9 * l + 48) % N
                    rL16 = (self._hop_L * q + 7 * l + 32) % N
                    yD16 = self._pool_scale(x_D, rD16, s=16, rho=self._rho16)
                    yL16 = self._pool_scale(x_L, rL16, s=16, rho=self._rho16)
                    k16 = (1 * 16 + 2 * l) % 3
                    z1_16, z2_16 = self._mix2(yD16, yL16, kappa=k16)
                    z_contrib += alpha_l * self._beta_vals['Z'][16] * z1_16
                    x_contrib += alpha_l * self._beta_vals['X'][16] * z2_16
                    # keep Y unchanged for s=16

                # Latin O3 sector fusion
                vec = np.array([z_contrib, x_contrib, y_contrib])
                O = self._o3_matrix(q=q, l=l)
                psi = O @ vec  # Ψ = O_3 Φ_vec

                # basis-twirled per-sector RZ around Ψ_i mapped via B in {H, HS}
                # deterministic parity schedule by (q+l+i) parity
                for i in range(3):
                    kind = 'H' if ((q + l + i) % 2 == 0) else 'HS'
                    self._apply_B(wire=q, kind=kind)
                    qml.RZ(phi=float(psi[i]), wires=q)
                    self._apply_B_dagger(wire=q, kind=kind)

                phi_Z_acc.append(z_contrib)
                phi_X_acc.append(x_contrib)
                phi_Y_acc.append(y_contrib)

            # Split-axis exact-cover parity for s=8 using ν^α from s=8 fused terms
            # Build ν per sector from previously computed contributions (reuse z/x/y_contrib proxies)
            # Exact K=2 cover across 3-layer cycle: class index c = (q + sigma*layer) % 3; use A if c== (layer%3), B if c== (layer+1)%3
            clsA = (l % 3)
            clsB = ((l + 1) % 3)
            nuZ = phi_Z_acc  # use per-wire ν from sector aggregate (dominated by s=8 already)
            nuX = phi_X_acc
            nuY = phi_Y_acc

            # build and apply parity split for each sector with echo sandwich
            for alpha, nu, axes in [
                ('Z', nuZ, ('X', 'Y')),
                ('X', nuX, ('Z', 'Y')),
                ('Y', nuY, ('X', 'Z')),
            ]:
                # angles for all qubits initialized to 0, then fill by mask A or B
                angA = [0.0] * self.n_qubits
                angB = [0.0] * self.n_qubits
                sig = { 'Z': self._sigma_Z, 'X': self._sigma_X, 'Y': self._sigma_Y }[alpha]
                for q in range(self.n_qubits):
                    cls = (q + sig * l) % 3
                    if cls == clsA:
                        angA[q] = self.gamma_par * float(nu[q])
                    elif cls == clsB:
                        angB[q] = self.gamma_par * float(nu[q])
                # E_alpha [ R_axisA on A, R_axisB on B ] E_alpha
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

            # Echoed small-scale M_alpha for s in {1,2,3,4}
            # Build per-axis angles using D->Z, L->X, G->Y from pooled signals
            angles_Z: List[float] = []
            angles_X: List[float] = []
            angles_Y: List[float] = []
            for q in range(self.n_qubits):
                # build from fresh pooled values to decorrelate from stacks a bit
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
                # tiny s=3 echo trickle
                rD3 = (self._hop_D * q + 3 * l + 3) % N
                rL3 = (self._hop_L * q + 5 * l + 9) % N
                rG3 = (self._hop_G * q + 7 * l + 15) % N
                accZ += alpha_l * self._echo_beta3 * self._pool_scale(x_D, rD3, s=3, rho=0.0)
                accX += alpha_l * self._echo_beta3 * self._pool_scale(x_L, rL3, s=3, rho=0.0)
                accY += alpha_l * self._echo_beta3 * self._pool_scale(x_G, rG3, s=3, rho=0.0)
                angles_Z.append(float(accZ))
                angles_X.append(float(accX))
                angles_Y.append(float(accY))

            # Apply echoed sandwiches for each sector/axis
            self._echo_sandwich(alpha='Z', layer=l, angles=angles_Z, axis='Z')
            self._echo_sandwich(alpha='X', layer=l, angles=angles_X, axis='X')
            self._echo_sandwich(alpha='Y', layer=l, angles=angles_Y, axis='Y')

            # wire permutation Π_l (brickwork)
            self._permute_brickwork(layer=l)
