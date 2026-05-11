import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple, Dict
from math import gcd, pi


class XFMRotatePARSEAAQFM(BaseFeatureMap):
    """XFM‑Rotate PARSE‑AA‑QFM: Cross‑Family Scale Fusion + Rotating Dual Parity with CZ‑Uniform Echoes.

    - Family-split orthogonalization with SRHT (D,G) and DCT-II (L)
    - Cross-family fusion at matched strides (D vs L) routed to Z and X sectors
    - Y sector from localized (chirplet-like) SRHT channels
    - Axis-twirled stacks, CZ-uniform echoes with coprime long-range chord
    - Rotating dual-parity microblocks with blue-noise masks

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of macro-layers. Defaults to 3.
        enc_scale (float, optional): base encoding strength. Defaults to 1.1.
        layer_decay (float, optional): per-layer decay. Defaults to 0.88.
        lambda_amp (float, optional): amplitude upload strength. Defaults to 0.9.
        gamma_par (float, optional): parity microblock strength. Defaults to 0.55.
        use_long_chord (bool, optional): include long-range chord in echoes. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        enc_scale: float = 1.1,
        layer_decay: float = 0.88,
        lambda_amp: float = 0.9,
        gamma_par: float = 0.55,
        use_long_chord: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.enc_scale: float = float(enc_scale)
        self.layer_decay: float = float(layer_decay)
        self.lambda_amp: float = float(lambda_amp)
        self.gamma_par: float = float(gamma_par)
        self.use_long_chord: bool = bool(use_long_chord)

        # fixed constants
        self._rho_8: float = 0.3
        self._rho_16: float = 0.25
        self._parity_density: float = 0.5  # fraction of wires used per active sector
        self._triad_weights: np.ndarray = np.array([0.5, 0.3, 0.2], dtype=float)  # L1-balanced

        # cross-family fusion matrix (2x2 orthogonal)
        self._R2: np.ndarray = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [-1.0, 1.0]], dtype=float)

        # scale sets
        self._scales_stacks: Tuple[int, ...] = (1, 2, 4, 8, 16)  # 16 gated only in stacks
        self._scales_echoes: Tuple[int, ...] = (1, 2, 4, 8)

        # sector scale coefficients beta_{sector,s}
        self._betaZ: Dict[int, float] = {1: 1.0, 2: 0.9, 4: 0.7, 8: 0.55, 16: 0.4}
        self._betaX: Dict[int, float] = {1: 0.85, 2: 0.80, 4: 0.65, 8: 0.55, 16: 0.35}
        self._betaY: Dict[int, float] = {1: 0.60, 2: 0.70, 4: 0.80, 8: 0.90, 16: 0.50}

        # index schedulers (coprime hops vs d=80) for D, L, G families
        self._r_offsets: Dict[str, int] = {"D": 7, "L": 13, "G": 19}
        self._r_hop_l: Dict[str, int] = {"D": 49, "L": 37, "G": 43}  # per layer
        self._r_hop_q: Dict[str, int] = {"D": 31, "L": 29, "G": 27}  # per wire

        # rotating dual-parity pair order
        self._dual_pairs: Tuple[Tuple[str, str], ...] = (("Z", "X"), ("X", "Y"), ("Y", "Z"))

        # lazy buffers
        self._init_done: bool = False
        self._d: Optional[int] = None
        self._srht_m: Optional[int] = None
        self._srht_sign: Optional[np.ndarray] = None
        self._srht_perm: Optional[np.ndarray] = None
        self._dct_mat: Optional[np.ndarray] = None

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        d = int(x.shape[0])
        if d <= 0:
            raise ValueError("Input feature vector must have positive length.")
        self._ensure_precomputed(d)

        # family-split orthogonalization
        x_D = self._srht(x)
        x_L = self._dct2(x)
        x_G = self._srht(x)
        x_amp = self._srht(x)
        x_amp_c = x_amp - 0.5  # center for amplitude stability

        for l in range(self.depth):
            # amplitude upload A_l: RY triads per wire
            for q in range(self.n_qubits):
                phi_a = self._amplitude_angle_for_wire(x_amp_c=x_amp_c, layer=l, wire=q)
                qml.RY(phi=phi_a, wires=q)

            # axis-twirled stacks S_l: phases from cross-family fusion (Z,X) and localized G (Y)
            for q in range(self.n_qubits):
                phiZ, phiX, phiY = self._stack_phases(layer=l, wire=q, x_D=x_D, x_L=x_L, x_G=x_G)
                # map to axes via basis toggles around RZ
                self._axis_encode(phi=phiZ, wire=q, axis="Z", twirl=((q + l) % 2 == 1))
                self._axis_encode(phi=phiX, wire=q, axis="X", twirl=((q + l) % 2 == 0))
                self._axis_encode(phi=phiY, wire=q, axis="Y", twirl=((q + l + 1) % 2 == 0))

            # main echo blocks M_Z, M_X, M_Y
            theta_Z = [self._echo_angle(alpha="Z", layer=l, wire=q, x_D=x_D, x_L=x_L, x_G=x_G) for q in range(self.n_qubits)]
            theta_X = [self._echo_angle(alpha="X", layer=l, wire=q, x_D=x_D, x_L=x_L, x_G=x_G) for q in range(self.n_qubits)]
            theta_Y = [self._echo_angle(alpha="Y", layer=l, wire=q, x_D=x_D, x_L=x_L, x_G=x_G) for q in range(self.n_qubits)]

            sig_Z = self._choose_sigma(n=self.n_qubits, layer=l, alpha_idx=0)
            sig_X = self._choose_sigma(n=self.n_qubits, layer=l, alpha_idx=1)
            sig_Y = self._choose_sigma(n=self.n_qubits, layer=l, alpha_idx=2)

            self._echo_block(alpha="Z", thetas=theta_Z, sigma=sig_Z)
            self._echo_block(alpha="X", thetas=theta_X, sigma=sig_X)
            self._echo_block(alpha="Y", thetas=theta_Y, sigma=sig_Y)

            # rotating dual-parity microblocks with blue-noise masks
            pair = self._dual_pairs[l % 3]
            mask1 = self._blue_noise_mask(n=self.n_qubits, density=self._parity_density, layer=l, seed=17)
            mask2_all = self._blue_noise_mask(n=self.n_qubits, density=self._parity_density, layer=l, seed=29)
            mask2 = [w for w in mask2_all if w not in set(mask1)]

            self._parity_microblock(alpha=pair[0], wires_sel=mask1, layer=l, x_D=x_D, x_L=x_L, x_G=x_G)
            self._parity_microblock(alpha=pair[1], wires_sel=mask2, layer=l, x_D=x_D, x_L=x_L, x_G=x_G)

    # -------------------- classical preprocessing --------------------
    def _ensure_precomputed(self, d: int) -> None:
        if self._init_done and self._d == d:
            return
        self._d = d
        # SRHT prep
        m = 1
        while m < d:
            m <<= 1
        self._srht_m = m
        rng = np.random.RandomState(12345)
        self._srht_sign = rng.choice([-1.0, 1.0], size=m).astype(float)
        self._srht_perm = rng.permutation(m)
        # DCT-II matrix (orthonormal)
        self._dct_mat = self._make_dct2_matrix(d)
        self._init_done = True

    def _make_dct2_matrix(self, N: int) -> np.ndarray:
        if N <= 0:
            raise ValueError("DCT-II requires N > 0")
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        M = np.cos(pi / N * (n + 0.5) * k)
        M[0, :] *= 1.0 / np.sqrt(2.0)
        M *= np.sqrt(2.0 / N)
        return M.astype(float, copy=False)

    def _fwht_inplace(self, y: np.ndarray) -> None:
        h = 1
        N = y.shape[0]
        while h < N:
            for i in range(0, N, h * 2):
                a = y[i : i + h]
                b = y[i + h : i + 2 * h]
                tmp = a.copy()
                y[i : i + h] = tmp + b
                y[i + h : i + 2 * h] = tmp - b
            h <<= 1
        y /= np.sqrt(N)

    def _srht(self, x: np.ndarray) -> np.ndarray:
        m = self._srht_m
        y = np.zeros(m, dtype=float)
        y[: x.shape[0]] = x
        y *= self._srht_sign
        self._fwht_inplace(y)
        y = y[self._srht_perm]
        return y[: self._d]

    def _dct2(self, x: np.ndarray) -> np.ndarray:
        # Orthonormal DCT-II via precomputed matrix
        if self._d is None or self._dct_mat is None:
            raise RuntimeError("Precompute buffers first via _ensure_precomputed.")
        d = self._d
        xv = np.asarray(x, dtype=float)
        if xv.shape[0] != d:
            xv = xv[:d]
        # Ensure finite inputs to avoid downstream warnings
        if not np.all(np.isfinite(xv)):
            xv = np.nan_to_num(xv, copy=False)
        return self._dct_mat.dot(xv)

    # -------------------- index and channels --------------------
    def _r_index(self, fam: str, layer: int, wire: int) -> int:
        d = self._d
        r = (
            self._r_offsets[fam]
            + self._r_hop_l[fam] * layer
            + self._r_hop_q[fam] * wire
        ) % d
        return int(r)

    def _channel_value(self, x: np.ndarray, s: int, r: int, half: bool) -> float:
        # Localized stride-average channel with optional half-shift
        d = x.shape[0]
        if s <= 1:
            return float(x[r % d])
        J = d // s
        j = (r // s) % max(1, J)
        start = (j * s + (s // 2 if half else 0)) % d
        acc = 0.0
        for k in range(s):
            acc += x[(start + k) % d]
        return acc / float(s)

    def _rho_for_s(self, s: int) -> float:
        if s == 8:
            return self._rho_8
        if s == 16:
            return self._rho_16
        return 0.0

    # -------------------- phase builders --------------------
    def _stack_phases(
        self,
        layer: int,
        wire: int,
        x_D: np.ndarray,
        x_L: np.ndarray,
        x_G: np.ndarray,
    ) -> Tuple[float, float, float]:
        # scales for stacks include 16 (gated)
        scales = list(self._scales_stacks)
        if (layer % 2) == 1:
            # gate out s=16 on odd layers
            scales = [s for s in scales if s != 16]

        alpha_l = (self.enc_scale * (self.layer_decay ** layer)) * pi

        # cross-family fusion for Z and X
        phiZ = 0.0
        phiX = 0.0
        rD = self._r_index(fam="D", layer=layer, wire=wire)
        rL = self._r_index(fam="L", layer=layer, wire=wire)
        for s in scales:
            c = np.sqrt(float(s))
            # D channel value (anti-aliased)
            d_main = self._channel_value(x=x_D, s=s, r=rD, half=False) / c
            # L channel value (anti-aliased)
            l_main = self._channel_value(x=x_L, s=s, r=rL, half=False) / c
            if s in (8, 16):
                rho = self._rho_for_s(s)
                d_main += rho * (self._channel_value(x=x_D, s=s, r=rD, half=True) / c)
                l_main += rho * (self._channel_value(x=x_L, s=s, r=rL, half=True) / c)
            # Manual 2x2 multiply to avoid matmul warnings
            zeta0 = self._R2[0, 0] * d_main + self._R2[0, 1] * l_main  # sum
            zeta1 = self._R2[1, 0] * d_main + self._R2[1, 1] * l_main  # diff
            phiZ += alpha_l * self._betaZ[s] * float(zeta0)
            phiX += alpha_l * self._betaX[s] * float(zeta1)

        # Y from localized SRHT channels of G
        phiY = 0.0
        rG = self._r_index(fam="G", layer=layer, wire=wire)
        for s in scales:
            c = np.sqrt(float(s))
            g_val = self._channel_value(x=x_G, s=s, r=rG, half=False) / c
            if s in (8, 16):
                g_val += self._rho_for_s(s) * (self._channel_value(x=x_G, s=s, r=rG, half=True) / c)
            phiY += alpha_l * self._betaY[s] * g_val

        return float(phiZ), float(phiX), float(phiY)

    def _echo_angle(
        self,
        alpha: str,
        layer: int,
        wire: int,
        x_D: np.ndarray,
        x_L: np.ndarray,
        x_G: np.ndarray,
    ) -> float:
        # echoes use scales {1,2,4,8}
        alpha_l = (self.enc_scale * (self.layer_decay ** layer)) * pi
        if alpha == "Z":
            rD = self._r_index(fam="D", layer=layer, wire=wire)
            ang = 0.0
            for s in self._scales_echoes:
                c = np.sqrt(float(s))
                v = self._channel_value(x=x_D, s=s, r=rD, half=False) / c
                if s == 8:
                    v += self._rho_8 * (self._channel_value(x=x_D, s=s, r=rD, half=True) / c)
                ang += self._betaZ[s] * v
            return alpha_l * ang
        if alpha == "X":
            rL = self._r_index(fam="L", layer=layer, wire=wire)
            ang = 0.0
            for s in self._scales_echoes:
                c = np.sqrt(float(s))
                v = self._channel_value(x=x_L, s=s, r=rL, half=False) / c
                if s == 8:
                    v += self._rho_8 * (self._channel_value(x=x_L, s=s, r=rL, half=True) / c)
                ang += self._betaX[s] * v
            return alpha_l * ang
        # Y
        rG = self._r_index(fam="G", layer=layer, wire=wire)
        ang = 0.0
        for s in self._scales_echoes:
            c = np.sqrt(float(s))
            v = self._channel_value(x=x_G, s=s, r=rG, half=False) / c
            if s == 8:
                v += self._rho_8 * (self._channel_value(x=x_G, s=s, r=rG, half=True) / c)
            ang += self._betaY[s] * v
        return alpha_l * ang

    def _amplitude_angle_for_wire(self, x_amp_c: np.ndarray, layer: int, wire: int) -> float:
        d = self._d
        g = 47  # coprime with 80
        base = (11 * (layer + 1) + 5 * (wire + 1)) % d
        idxs = [int((base + j * g) % d) for j in range(3)]
        v = float(np.sum(self._triad_weights * x_amp_c[idxs]))
        return (self.lambda_amp * pi) * v

    # -------------------- quantum subroutines --------------------
    def _axis_encode(self, phi: float, wire: int, axis: str, twirl: bool) -> None:
        # Implement B RZ(phi) B^† with B in {I, H, SH} to realize Z/X/Y encodings with mild twirling
        if axis == "Z":
            if twirl:
                # light twirl with HSH to avoid bias
                qml.S(wires=wire)
                qml.Hadamard(wires=wire)
                qml.RZ(phi=phi, wires=wire)
                qml.Hadamard(wires=wire)
                qml.adjoint(qml.S)(wires=wire)
            else:
                qml.RZ(phi=phi, wires=wire)
        elif axis == "X":
            qml.Hadamard(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.Hadamard(wires=wire)
        else:  # "Y"
            qml.S(wires=wire)
            qml.Hadamard(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.Hadamard(wires=wire)
            qml.adjoint(qml.S)(wires=wire)

    def _choose_sigma(self, n: int, layer: int, alpha_idx: int) -> int:
        base_list = [max(1, n // 3), max(1, (2 * n) // 5), max(1, (3 * n) // 8)]
        s = base_list[(layer + alpha_idx) % len(base_list)] % n
        if s == 0:
            s = 1
        while gcd(s, n) != 1:
            s = (s + 1) % n
            if s == 0:
                s = 1
        return int(s)

    def _apply_EZ(self, sigma: int) -> None:
        if self.n_qubits < 2:
            return
        n = self.n_qubits
        for q in range(n):
            qml.CZ(wires=(q, (q + 1) % n))
            if n > 2:
                qml.CZ(wires=(q, (q + 2) % n))
            if self.use_long_chord and n > 3:
                qml.CZ(wires=(q, (q + sigma) % n))

    def _apply_EX(self, sigma: int) -> None:
        odds = [q for q in range(self.n_qubits) if (q % 2) == 1]
        for q in odds:
            qml.Hadamard(wires=q)
        self._apply_EZ(sigma=sigma)
        for q in odds:
            qml.Hadamard(wires=q)

    def _apply_EY(self, sigma: int) -> None:
        odds = [q for q in range(self.n_qubits) if (q % 2) == 1]
        for q in odds:
            qml.S(wires=q)
            qml.Hadamard(wires=q)
        self._apply_EZ(sigma=sigma)
        for q in odds:
            qml.Hadamard(wires=q)
            qml.adjoint(qml.S)(wires=q)

    def _echo_block(self, alpha: str, thetas: List[float], sigma: int) -> None:
        if alpha == "Z":
            self._apply_EZ(sigma=sigma)
            for q, th in enumerate(thetas):
                qml.RZ(phi=th, wires=q)
            self._apply_EZ(sigma=sigma)
        elif alpha == "X":
            self._apply_EX(sigma=sigma)
            for q, th in enumerate(thetas):
                qml.RX(phi=th, wires=q)
            self._apply_EX(sigma=sigma)
        else:
            self._apply_EY(sigma=sigma)
            for q, th in enumerate(thetas):
                qml.RY(phi=th, wires=q)
            self._apply_EY(sigma=sigma)

    def _blue_noise_mask(self, n: int, density: float, layer: int, seed: int) -> List[int]:
        k = max(1, int(round(n * max(0.0, min(1.0, density)))))
        g = 2 * (seed % 7) + 3  # odd generator
        while gcd(g, n) != 1:
            g += 2
        start = (layer * (seed % n)) % n
        mask: List[int] = []
        seen = set()
        j = 0
        while len(mask) < k and j < 6 * n:
            w = (start + j * g) % n
            if w not in seen:
                mask.append(w)
                seen.add(w)
            j += 1
        return mask

    def _parity_microblock(
        self,
        alpha: str,
        wires_sel: List[int],
        layer: int,
        x_D: np.ndarray,
        x_L: np.ndarray,
        x_G: np.ndarray,
    ) -> None:
        # Build orthogonally fused parity angles at s=8 for Z and X; G8 for Y
        nus: Dict[int, float] = {}
        if alpha in ("Z", "X"):
            s = 8
            c = np.sqrt(float(s))
            for q in wires_sel:
                rD = self._r_index(fam="D", layer=layer, wire=q)
                rL = self._r_index(fam="L", layer=layer, wire=q)
                d_main = self._channel_value(x=x_D, s=s, r=rD, half=False) / c
                l_main = self._channel_value(x=x_L, s=s, r=rL, half=False) / c
                d_main += self._rho_8 * (self._channel_value(x=x_D, s=s, r=rD, half=True) / c)
                l_main += self._rho_8 * (self._channel_value(x=x_L, s=s, r=rL, half=True) / c)
                # Manual 2x2 multiply to avoid matmul warnings
                z0 = self._R2[0, 0] * d_main + self._R2[0, 1] * l_main
                z1 = self._R2[1, 0] * d_main + self._R2[1, 1] * l_main
                if alpha == "Z":
                    val = float(z0)
                else:
                    val = float(z1)
                nus[q] = (self.gamma_par * pi) * val
        else:
            s = 8
            c = np.sqrt(float(s))
            for q in wires_sel:
                rG = self._r_index(fam="G", layer=layer, wire=q)
                val = self._channel_value(x=x_G, s=s, r=rG, half=False) / c
                val += self._rho_8 * (self._channel_value(x=x_G, s=s, r=rG, half=True) / c)
                nus[q] = (self.gamma_par * pi) * val

        # choose alternate axes for injected rotations per sector
        alt_axes = {"Z": ("X", "Y"), "X": ("Z", "Y"), "Y": ("X", "Z")}
        sigma = self._choose_sigma(n=self.n_qubits, layer=layer + 1, alpha_idx={"Z": 0, "X": 1, "Y": 2}[alpha])
        if alpha == "Z":
            self._apply_EZ(sigma=sigma)
        elif alpha == "X":
            self._apply_EX(sigma=sigma)
        else:
            self._apply_EY(sigma=sigma)

        for q in wires_sel:
            ax = alt_axes[alpha][(q + layer) % 2]
            th = nus[q]
            if ax == "X":
                qml.RX(phi=th, wires=q)
            elif ax == "Y":
                qml.RY(phi=th, wires=q)
            else:
                qml.RZ(phi=th, wires=q)

        if alpha == "Z":
            self._apply_EZ(sigma=sigma)
        elif alpha == "X":
            self._apply_EX(sigma=sigma)
        else:
            self._apply_EY(sigma=sigma)
