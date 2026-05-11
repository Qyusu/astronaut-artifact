import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple, Dict
from math import gcd, pi


class OMFCZChordPARSEAAQFM(BaseFeatureMap):
    """OMF-CZChord PARSE-AA-QFM feature map class.

    - On-wire multi-scale orthogonal fusion per family (D/L/G)
    - CZ-unified echoes for Z/X/Y sectors
    - One coprime long-range CZ chord per echo graph per layer

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): circuit depth (number of macro-layers). Defaults to 3.
        enc_scale (float, optional): base encoding strength multiplier. Defaults to 1.2.
        layer_decay (float, optional): per-layer decay factor for encoding strength. Defaults to 0.85.
        lambda_amp (float, optional): amplitude upload strength for RY-triads. Defaults to 0.9.
        gamma_par (float, optional): parity microblock strength. Defaults to 0.6.
        use_long_chord (bool, optional): whether to add long-range CZ chord. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        enc_scale: float = 1.2,
        layer_decay: float = 0.85,
        lambda_amp: float = 0.9,
        gamma_par: float = 0.6,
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
        self._parity_density: float = 0.5  # fraction of wires used in each parity mask
        self._triad_weights: np.ndarray = np.array([0.5, 0.3, 0.2], dtype=float)  # L1-balanced
        self._fam_names: Tuple[str, str, str] = ("D", "L", "G")
        # family/component coefficients (beta_{f,k}) tuned for stable non-commuting interference
        self._beta: Dict[str, Tuple[float, float]] = {"D": (0.9, 0.5), "L": (0.8, 0.45), "G": (0.7, 0.4)}

        # schedulers for feature indices (coprime hops vs d=80); values chosen to be coprime to 80
        self._r_offsets: Dict[str, int] = {"D": 7, "L": 13, "G": 19}
        self._r_hop_l: Dict[str, int] = {"D": 49, "L": 37, "G": 43}  # layer hop
        self._r_hop_q: Dict[str, int] = {"D": 31, "L": 29, "G": 27}  # wire hop

        # sector order cycling for dual-parity schedule
        self._dual_pairs: Tuple[Tuple[str, str], ...] = (("Z", "X"), ("X", "Y"), ("Y", "Z"))

        # lazy-initialized, dimension-dependent buffers
        self._init_done: bool = False
        self._d: Optional[int] = None
        self._srht_m: Optional[int] = None
        self._srht_sign: Optional[np.ndarray] = None
        self._srht_perm: Optional[np.ndarray] = None
        self._dct_mat: Optional[np.ndarray] = None
        self._O4: Optional[np.ndarray] = None
        self._O5: Optional[np.ndarray] = None

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data compressed to 80 dimensions by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        d = int(x.shape[0])
        self._ensure_precomputed(d)

        # family-split orthogonalization
        x_D = self._srht(x)
        x_L = self._dct2(x)
        x_G = self._srht(x)
        x_amp = self._srht(x)  # for amplitude uploads

        # pre-center amplitude channel for stability
        x_amp_c = x_amp - 0.5

        # main layered unitary
        for l in range(self.depth):
            # amplitude upload A_l: RY triads per wire
            for q in range(self.n_qubits):
                phi_a = self._amplitude_angle_for_wire(x_amp_c, layer=l, wire=q)
                qml.RY(phi=phi_a, wires=q)

            # on-wire multi-scale orthogonal fusion S_l: per family, two fused components, axis-twirled RZ
            for fam in self._fam_names:
                for q in range(self.n_qubits):
                    z1, z2 = self._fused_components(fam=fam, layer=l, wire=q, x_D=x_D, x_L=x_L, x_G=x_G)
                    alpha_l = (self.enc_scale * (self.layer_decay ** l)) * pi
                    b1, b2 = self._beta[fam]
                    phi1 = alpha_l * b1 * z1
                    phi2 = alpha_l * b2 * z2

                    # axis twirl schedule alternating between H and S@H
                    if ((q + l + self._fam_names.index(fam)) % 2) == 0:
                        self._twirled_RZ(phi=phi1, wire=q, mode="H")
                        self._twirled_RZ(phi=phi2, wire=q, mode="SH")
                    else:
                        self._twirled_RZ(phi=phi1, wire=q, mode="SH")
                        self._twirled_RZ(phi=phi2, wire=q, mode="H")

            # echo blocks M_Z, M_X, M_Y with sector-specific angles (reusing fused features implicit via family mapping)
            # build per-sector angles by reusing z1 (dominant fused component) from each family
            theta_Z = [self._sector_angle_from_family("D", l, q, x_D, x_L, x_G) for q in range(self.n_qubits)]
            theta_X = [self._sector_angle_from_family("L", l, q, x_D, x_L, x_G) for q in range(self.n_qubits)]
            theta_Y = [self._sector_angle_from_family("G", l, q, x_D, x_L, x_G) for q in range(self.n_qubits)]

            # select coprime chord per layer/sector
            sig_Z = self._choose_sigma(n=self.n_qubits, layer=l, alpha_idx=0)
            sig_X = self._choose_sigma(n=self.n_qubits, layer=l, alpha_idx=1)
            sig_Y = self._choose_sigma(n=self.n_qubits, layer=l, alpha_idx=2)

            self._echo_block(alpha="Z", thetas=theta_Z, sigma=sig_Z)
            self._echo_block(alpha="X", thetas=theta_X, sigma=sig_X)
            self._echo_block(alpha="Y", thetas=theta_Y, sigma=sig_Y)

            # rotating dual-parity microblocks (two sectors active per layer)
            pair = self._dual_pairs[l % 3]
            # disjoint blue-noise masks
            mask1 = self._blue_noise_mask(n=self.n_qubits, density=self._parity_density, layer=l, seed=11)
            mask2_all = self._blue_noise_mask(n=self.n_qubits, density=self._parity_density, layer=l, seed=23)
            mask2 = [w for w in mask2_all if w not in set(mask1)]

            self._parity_microblock(alpha=pair[0], wires_sel=mask1, layer=l, x_D=x_D, x_L=x_L, x_G=x_G)
            self._parity_microblock(alpha=pair[1], wires_sel=mask2, layer=l, x_D=x_D, x_L=x_L, x_G=x_G)

    # -------------------- helpers: classical preprocessing --------------------
    def _ensure_precomputed(self, d: int) -> None:
        if self._init_done and self._d == d:
            return
        self._d = d
        # SRHT parameters
        m = 1
        while m < d:
            m <<= 1
        self._srht_m = m
        rng = np.random.RandomState(1231)
        self._srht_sign = rng.choice([-1.0, 1.0], size=m).astype(float)
        self._srht_perm = rng.permutation(m)

        # DCT-II orthonormal matrix (d x d)
        self._dct_mat = self._make_dct2_matrix(d)

        # orthogonal fusion matrices O_4 and O_5
        # O_4: 4x4 orthonormal Hadamard-like
        H4 = np.array(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float
        )
        self._O4 = H4 / 2.0
        # O_5: QR of a fixed random matrix for a stable orthogonal basis
        rng5 = np.random.RandomState(4242)
        A5 = rng5.randn(5, 5)
        Q5, _ = np.linalg.qr(A5)
        # ensure determinant +1 (proper rotation)
        if np.linalg.det(Q5) < 0:
            Q5[:, 0] *= -1.0
        self._O5 = Q5

        self._init_done = True

    def _make_dct2_matrix(self, N: int) -> np.ndarray:
        # Orthonormal DCT-II (like scipy.fftpack.dct(..., type=2, norm='ortho'))
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        M = np.cos(pi / N * (n + 0.5) * k)
        M[0, :] *= 1.0 / np.sqrt(2.0)
        M *= np.sqrt(2.0 / N)
        return M

    def _fwht_inplace(self, y: np.ndarray) -> None:
        # Fast Walsh-Hadamard Transform in-place (length must be power of 2)
        h = 1
        N = y.shape[0]
        while h < N:
            for i in range(0, N, h * 2):
                a = y[i : i + h]
                b = y[i + h : i + 2 * h]
                temp = a.copy()
                y[i : i + h] = temp + b
                y[i + h : i + 2 * h] = temp - b
            h <<= 1
        y /= np.sqrt(N)

    def _srht(self, x: np.ndarray) -> np.ndarray:
        # Subsampled Randomized Hadamard Transform (deterministic seed)
        m = self._srht_m
        y = np.zeros(m, dtype=float)
        y[: x.shape[0]] = x
        y *= self._srht_sign  # Rademacher
        self._fwht_inplace(y)
        y = y[self._srht_perm]
        return y[: self._d]

    def _dct2(self, x: np.ndarray) -> np.ndarray:
        return self._dct_mat @ x

    # -------------------- helpers: multi-scale channels --------------------
    def _scales_for_family(self, layer: int) -> List[int]:
        base = [1, 2, 4, 8]
        if (layer % 2) == 0:
            base.append(16)
        return base

    def _family_vector(self, fam: str, x_D: np.ndarray, x_L: np.ndarray, x_G: np.ndarray) -> np.ndarray:
        if fam == "D":
            return x_D
        if fam == "L":
            return x_L
        return x_G

    def _r_index(self, fam: str, layer: int, wire: int) -> int:
        # quasi-uniform coverage using coprime hops
        d = self._d
        r = (
            self._r_offsets[fam]
            + self._r_hop_l[fam] * layer
            + self._r_hop_q[fam] * wire
        ) % d
        return int(r)

    def _channel_value(self, x: np.ndarray, s: int, r: int, half: bool) -> float:
        d = x.shape[0]
        if s <= 1:
            return float(x[r % d])
        J = d // s
        j = (r // s) % J
        start = (j * s + (s // 2 if half else 0)) % d
        acc = 0.0
        for k in range(s):
            acc += x[(start + k) % d]
        return acc / float(s)

    def _fusion_matrix(self, K: int) -> np.ndarray:
        if K == 4:
            return self._O4
        if K == 5:
            return self._O5
        # fallback: identity (should not hit for our schedule)
        return np.eye(K)

    def _fused_components(
        self,
        fam: str,
        layer: int,
        wire: int,
        x_D: np.ndarray,
        x_L: np.ndarray,
        x_G: np.ndarray,
    ) -> Tuple[float, float]:
        x_f = self._family_vector(fam, x_D, x_L, x_G)
        r = self._r_index(fam=fam, layer=layer, wire=wire)
        scales = self._scales_for_family(layer=layer)
        v = []
        for s in scales:
            c = np.sqrt(float(s))  # energy balance per scale
            if s in (8, 16):
                main = self._channel_value(x=x_f, s=s, r=r, half=False) / c
                half = self._channel_value(x=x_f, s=s, r=r, half=True) / c
                rho = self._rho_for_s(s)
                yhat = main + rho * half
            else:
                yhat = self._channel_value(x=x_f, s=s, r=r, half=False) / c
            v.append(yhat)
        v = np.asarray(v, dtype=float)
        O = self._fusion_matrix(K=len(scales))
        z = O @ v
        # use first two fused components
        return float(z[0]), float(z[1])

    def _rho_for_s(self, s: int) -> float:
        if s == 8:
            return self._rho_8
        if s == 16:
            return self._rho_16
        return 0.0

    def _sector_angle_from_family(
        self,
        fam: str,
        layer: int,
        wire: int,
        x_D: np.ndarray,
        x_L: np.ndarray,
        x_G: np.ndarray,
    ) -> float:
        # reuse dominant fused component as sector angle
        z1, _ = self._fused_components(fam=fam, layer=layer, wire=wire, x_D=x_D, x_L=x_L, x_G=x_G)
        alpha_l = (self.enc_scale * (self.layer_decay ** layer)) * pi
        b1 = self._beta[fam][0]
        return alpha_l * b1 * z1

    def _amplitude_angle_for_wire(self, x_amp_c: np.ndarray, layer: int, wire: int) -> float:
        # indices chosen via additive generator, triad of coordinates
        d = self._d
        g = 49  # coprime w.r.t. 80
        base = (7 * (layer + 1) + 3 * (wire + 1)) % d
        idxs = [int((base + j * g) % d) for j in range(3)]
        w = self._triad_weights
        v = float(np.sum(w * x_amp_c[idxs]))
        return (self.lambda_amp * pi) * v

    # -------------------- helpers: quantum subroutines --------------------
    def _twirled_RZ(self, phi: float, wire: int, mode: str) -> None:
        if mode == "H":
            qml.Hadamard(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.Hadamard(wires=wire)
        else:  # "SH"
            qml.S(wires=wire)
            qml.Hadamard(wires=wire)
            qml.RZ(phi=phi, wires=wire)
            qml.Hadamard(wires=wire)
            qml.adjoint(qml.S)(wires=wire)

    def _choose_sigma(self, n: int, layer: int, alpha_idx: int) -> int:
        # base set, then adjust to be coprime w.r.t. n
        base_list = [max(1, n // 3), max(1, (2 * n) // 5), max(1, (3 * n) // 8)]
        s = base_list[(layer + alpha_idx) % len(base_list)]
        s = s % n
        if s == 0:
            s = 1
        # adjust to nearest coprime hop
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
        # X-sector via CZ-uniformization using H on odd wires
        odds = [q for q in range(self.n_qubits) if (q % 2) == 1]
        for q in odds:
            qml.Hadamard(wires=q)
        self._apply_EZ(sigma=sigma)
        for q in odds:
            qml.Hadamard(wires=q)

    def _apply_EY(self, sigma: int) -> None:
        # Y-sector via (S H) on odd wires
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
        else:  # "Y"
            self._apply_EY(sigma=sigma)
            for q, th in enumerate(thetas):
                qml.RY(phi=th, wires=q)
            self._apply_EY(sigma=sigma)

    def _blue_noise_mask(self, n: int, density: float, layer: int, seed: int) -> List[int]:
        # quasi-blue-noise via additive generator, layer-offset
        k = max(1, int(round(n * max(0.0, min(1.0, density)))))
        g = 3 + (seed % 5)  # small odd generator
        while gcd(g, n) != 1:
            g += 1
        start = (layer * (seed % n)) % n
        mask = []
        seen = set()
        j = 0
        while len(mask) < k and j < 5 * n:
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
        # angle source from scale s=8 (+half shift) of mapped family
        fam = {"Z": "D", "X": "L", "Y": "G"}[alpha]
        # build angles nu for selected wires
        nus: Dict[int, float] = {}
        for q in wires_sel:
            r = self._r_index(fam=fam, layer=layer, wire=q)
            x_f = self._family_vector(fam=fam, x_D=x_D, x_L=x_L, x_G=x_G)
            c = np.sqrt(8.0)
            main = self._channel_value(x=x_f, s=8, r=r, half=False) / c
            half = self._channel_value(x=x_f, s=8, r=r, half=True) / c
            val = main + self._rho_8 * half
            nus[q] = (self.gamma_par * pi) * val

        # alternative axis per qubit (choose from the two not equal to alpha)
        alt_axes = {
            "Z": ("X", "Y"),
            "X": ("Z", "Y"),
            "Y": ("X", "Z"),
        }
        alt = alt_axes[alpha]

        # entangler echo around masked single-qubit rotations (parity microblock)
        sigma = self._choose_sigma(n=self.n_qubits, layer=layer + 1, alpha_idx={"Z": 0, "X": 1, "Y": 2}[alpha])
        if alpha == "Z":
            self._apply_EZ(sigma=sigma)
        elif alpha == "X":
            self._apply_EX(sigma=sigma)
        else:
            self._apply_EY(sigma=sigma)

        for q in wires_sel:
            ax = alt[(q + layer) % 2]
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
