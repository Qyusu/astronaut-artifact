import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class ALTMxTriParityAAQFMFeatureMap(BaseFeatureMap):
    """ALT-Mx TriParity-AA-QFM: Alternating Orthogonal Transforms, Tri‑Sector Parity, Half‑Stride Anti‑Aliasing.

    Dynamic in qubit count; designed for 10-qubit noiseless simulator with 80-dim inputs in [0,1].

    Args:
        n_qubits (int): number of qubits.
        layers (int, optional): circuit depth (number of alternating-transform layers). Defaults to 3.
        amp_strength (float, optional): amplitude upload scale for RY uploads. Defaults to 1.1.
        twirl_strength (float, optional): base scale for S_l axis-twirled phase channels. Defaults to 1.0.
        ladder_strength (float, optional): scale for echo ladders M_{Z/X/Y}. Defaults to 0.6.
        parity_strength (float, optional): scale for parity microblocks (Z/X/Y sectors). Defaults to 0.8.
        shift_weight (float, optional): anti-alias mixing rho for half-stride channels at s in {8,16}. Defaults to 0.3.
        enable_swizzle (bool, optional): apply per-layer wire swizzle (lightweight Pi_l). Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        amp_strength: float = 1.1,
        twirl_strength: float = 1.0,
        ladder_strength: float = 0.6,
        parity_strength: float = 0.8,
        shift_weight: float = 0.3,
        enable_swizzle: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.amp_strength: float = float(amp_strength)
        self.twirl_strength: float = float(twirl_strength)
        self.ladder_strength: float = float(ladder_strength)
        self.parity_strength: float = float(parity_strength)
        self.shift_weight: float = float(shift_weight)
        self.enable_swizzle: bool = bool(enable_swizzle)

        # internal constants
        self._d: Optional[int] = None  # feature dimension, set on first call
        self._M_dct: Optional[np.ndarray] = None
        self._M_srht: Optional[np.ndarray] = None  # SRHT-like orthonormal (via QR of Rademacher)
        self._rng_seed: int = 314159  # deterministic

        # coprime hops for families
        self._hops = {"D": 7, "L": 13, "G": 17}
        # per-scale beta weights (s in [1,2,4,8,16])
        self._beta_by_scale = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}

    # ---------------------- linear pre-transforms ----------------------
    def _ensure_transforms(self, d: int) -> None:
        if self._d == d and self._M_dct is not None and self._M_srht is not None:
            return
        self._d = d
        self._M_dct = self._build_dct2(d)
        self._M_srht = self._build_srht_like(d, seed=self._rng_seed)

    @staticmethod
    def _build_dct2(n: int) -> np.ndarray:
        # Orthonormal DCT-II matrix (type-II, orthonormal columns)
        M = np.zeros((n, n), dtype=float)
        factor0 = np.sqrt(1.0 / n)
        factor = np.sqrt(2.0 / n)
        j = np.arange(n, dtype=float)
        M[0, :] = factor0
        for k in range(1, n):
            M[k, :] = factor * np.cos(np.pi * (j + 0.5) * k / n)
        return M

    @staticmethod
    def _build_srht_like(n: int, seed: int = 0) -> np.ndarray:
        # SRHT-like: random Rademacher matrix + QR -> deterministic orthonormal
        rng = np.random.default_rng(seed)
        R = rng.choice([-1.0, 1.0], size=(n, n))
        # add slight structure for stability (diagonal dominance)
        R[np.diag_indices(n)] *= 1.0
        Q, _ = np.linalg.qr(R)
        # ensure right-handed orientation (deterministic sign) using slogdet for numerical stability
        sign, _ = np.linalg.slogdet(Q)
        if sign < 0:
            Q[:, 0] *= -1.0
        return Q

    def _pre_transform(self, x: np.ndarray, l: int) -> np.ndarray:
        # Alternate SRHT-like (odd layers) and DCT-II (even layers)
        M = self._M_srht if (l % 2 == 1) else self._M_dct
        return M @ x

    # ---------------------- linear channels and anti-aliasing ----------------------
    @staticmethod
    def _circ_shift(a: np.ndarray, k: int) -> np.ndarray:
        if k == 0:
            return a
        return np.roll(a, k)

    @staticmethod
    def _box_filter(x: np.ndarray, s: int) -> np.ndarray:
        # DC-preserving local average over window length s
        if s <= 1:
            return x.copy()
        out = np.zeros_like(x, dtype=float)
        for t in range(s):
            out += np.roll(x, t)
        out /= float(s)
        return out

    @staticmethod
    def _laplacian_filter(x: np.ndarray, s: int) -> np.ndarray:
        # Local second-difference at stride s (DC-balanced)
        if s <= 0:
            return x.copy()
        return x - 0.5 * (np.roll(x, s) + np.roll(x, -s))

    @staticmethod
    def _chirplet_filter(x: np.ndarray, s: int) -> np.ndarray:
        # Localized chirplet-like channel via Gaussian-windowed cosine at scale s
        n = x.shape[0]
        if s <= 1:
            return x.copy()
        half = max(1, s // 2)
        k = np.arange(-half, half + 1)
        sigma = max(1.0, s / 3.0)
        w = np.exp(-0.5 * (k / sigma) ** 2)
        carrier = np.cos(2.0 * np.pi * k / max(2 * s, 2))
        kernel = w * carrier
        kernel /= np.sum(np.abs(kernel)) + 1e-9
        # circular convolution
        out = np.zeros_like(x, dtype=float)
        for idx, coeff in enumerate(kernel):
            shift = k[idx]
            out += coeff * np.roll(x, shift)
        return out

    def _family_channel(self, family: str, s: int, x_l: np.ndarray, l: int) -> np.ndarray:
        # Apply P_f(l) via permutation, then W_f^{(s)}
        d = x_l.shape[0]
        hop = self._hops[family]
        perm = (np.arange(d) + hop * l) % d
        x_p = x_l[perm]
        if family == "D":
            y = self._box_filter(x_p, s)
        elif family == "L":
            y = self._laplacian_filter(x_p, s)
        else:  # "G"
            y = self._chirplet_filter(x_p, s)
        # energy balance
        c = np.sqrt(np.mean(y * y) + 1e-9)
        y = y / c
        # anti-alias half-stride for long strides
        if s in (8, 16):
            x_half = self._circ_shift(x_p, s // 2)
            if family == "D":
                y_half = self._box_filter(x_half, s)
            elif family == "L":
                y_half = self._laplacian_filter(x_half, s)
            else:
                y_half = self._chirplet_filter(x_half, s)
            c2 = np.sqrt(np.mean(y_half * y_half) + 1e-9)
            y_half = y_half / c2
            y = y + self.shift_weight * y_half
        return y

    # ---------------------- basis twirls ----------------------
    @staticmethod
    def _basis_enter(option: int, wire: int) -> None:
        # option 0: H  -> maps RZ to RX
        # option 1: S^† then H -> maps RZ to RY
        if option == 0:
            qml.Hadamard(wires=wire)
        else:
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)

    @staticmethod
    def _basis_exit(option: int, wire: int) -> None:
        # adjoint of enter
        if option == 0:
            qml.Hadamard(wires=wire)
        else:
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)

    # ---------------------- echo entanglers ----------------------
    def _echo_cz(self) -> None:
        # nearest-neighbor CZ chain (self-inverse)
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])

    def _echo_cnot(self) -> None:
        # nearest-neighbor CNOT ladder (self-inverse)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

    # ---------------------- masks (blue-noise style) ----------------------
    def _blue_noise_mask(self, l: int, size: int, density: float, hop: int, offset: int) -> List[int]:
        n = self.n_qubits
        k = max(1, min(n, int(np.floor(n * density))))
        start = (offset + (l + 1) * (hop + 1)) % n
        idxs: List[int] = []
        i = start
        step = hop if np.gcd(hop, n) == 1 else (hop + 1)
        while len(idxs) < k:
            if i not in idxs:
                idxs.append(i)
            i = (i + step) % n
        return idxs

    # ---------------------- stacks and blocks ----------------------
    def _apply_amplitude_upload(self, x_l: np.ndarray, l: int) -> None:
        # RY amplitude upload with L1-balanced sparse taps per qubit
        d = x_l.shape[0]
        for q in range(self.n_qubits):
            # 3-tap deterministic selection
            j0 = (q * 7 + 13 * (l + 1)) % d
            j1 = (j0 + 17) % d
            j2 = (j1 + 19) % d
            w = np.array([1.0, -1.0, 1.0], dtype=float)
            w /= np.sum(np.abs(w))
            val = w[0] * x_l[j0] + w[1] * x_l[j1] + w[2] * x_l[j2]
            angle = self.amp_strength * float(val)
            qml.RY(phi=angle, wires=q)

    def _apply_stack_S(self, x_l: np.ndarray, l: int) -> None:
        # axis-twirled per-family per-scale RZ pulses conjugated into RX/RY
        scales = [1, 2, 4, 8]
        if l % 2 == 0:
            scales = [1, 2, 4, 8, 16]
        families = ["D", "L", "G"]
        alpha_l = (0.9 ** l) * self.twirl_strength
        for f_idx, fam in enumerate(families):
            hop = self._hops[fam]
            for s in scales:
                y = self._family_channel(fam, s, x_l, l)
                beta = self._beta_by_scale.get(s, 0.0)
                gamma = alpha_l * beta
                for q in range(self.n_qubits):
                    r = (q + hop * l) % y.shape[0]
                    phi = gamma * float(y[r])
                    option = (q + l + s + f_idx) % 2  # {H, S^†H}
                    self._basis_enter(option=option, wire=q)
                    qml.RZ(phi=phi, wires=q)
                    self._basis_exit(option=option, wire=q)

    def _parity_block_Z(self, x_l: np.ndarray, l: int) -> None:
        # Z-sector microblock with D_8 source and half-stride anti-aliasing
        d = x_l.shape[0]
        y = self._family_channel("D", 8, x_l, l)
        gamma = self.parity_strength * (0.9 ** l)
        # mask ~ n/3 density, disjointness will be approximated by staggered offsets
        mask = self._blue_noise_mask(l=l, size=self.n_qubits, density=1.0 / 3.0, hop=5, offset=2)
        self._echo_cz()
        for q in mask:
            r = (q + 21 * l) % d
            angle = gamma * float(y[r])
            if (q % 2) == 0:
                qml.RX(phi=angle, wires=q)
            else:
                qml.RY(phi=angle, wires=q)
        self._echo_cz()

    def _parity_block_X(self, x_l: np.ndarray, l: int) -> None:
        # X-sector microblock with L_8 source and half-stride anti-aliasing
        d = x_l.shape[0]
        y = self._family_channel("L", 8, x_l, l)
        gamma = self.parity_strength * (0.9 ** l)
        # mask ~ n/3 density, offset to reduce overlap with Z mask
        mask = self._blue_noise_mask(l=l + 1, size=self.n_qubits, density=1.0 / 3.0, hop=7, offset=3)
        self._echo_cnot()
        for q in mask:
            r = (q + 23 * l) % d
            angle = gamma * float(y[r])
            if (q % 2) == 0:
                qml.RZ(phi=angle, wires=q)
            else:
                qml.RY(phi=angle, wires=q)
        self._echo_cnot()

    def _parity_block_Y(self, x_l: np.ndarray, l: int) -> None:
        # Y-sector parity (even layers only) using chirplet atoms at s=8 with phase-offset companion
        if (l % 2) == 1:
            return
        d = x_l.shape[0]
        base = self._family_channel("G", 8, x_l, l)
        gamma = 0.75 * self.parity_strength * (0.9 ** l)
        # mask ~ n/5 density, staggered for disjointness
        mask = self._blue_noise_mask(l=l + 2, size=self.n_qubits, density=1.0 / 5.0, hop=9, offset=5)
        self._echo_cz()
        for q in mask:
            # localized chirplet projection index
            m = (q * 11 + 7 * (l + 1)) % d
            # half-offset via circular shift of pre-transform (anti-aliasing)
            off = self._circ_shift(base, 4)
            val = base[m] + self.shift_weight * off[m]
            # normalize against G_8 scale c
            angle = gamma * float(val)
            if (q % 2) == 0:
                qml.RX(phi=angle, wires=q)
            else:
                qml.RZ(phi=angle, wires=q)
        self._echo_cz()

    def _echo_ladder(self, family: str, axes: str, x_l: np.ndarray, l: int) -> None:
        # Echo ladder M_alpha: aggregate scales {1,2,4} from the designated family and apply axis-specific rotations
        scales = [1, 2, 4]
        alpha = self.ladder_strength * (0.9 ** l)
        hop = self._hops[family]
        # choose entangler per axis (all self-inverse)
        if axes == "Z":
            ent = self._echo_cz
            rot = lambda angle, q: qml.RZ(phi=angle, wires=q)
        elif axes == "X":
            ent = self._echo_cnot
            rot = lambda angle, q: qml.RX(phi=angle, wires=q)
        else:  # "Y"
            ent = self._echo_cz
            rot = lambda angle, q: qml.RY(phi=angle, wires=q)
        # pre-compute channels
        ys = [self._family_channel(family, s, x_l, l) for s in scales]
        betas = [self._beta_by_scale[s] for s in scales]
        ent()
        for q in range(self.n_qubits):
            # sample with coprime hop, blend scales
            vals = []
            for y in ys:
                r = (q + hop * l) % y.shape[0]
                vals.append(float(y[r]))
            angle = alpha * float(np.dot(betas, vals))
            rot(angle, q)
        ent()

    def _swizzle(self, l: int) -> None:
        # Lightweight wire permutation Pi_l: even-odd neighbor swaps on odd layers
        if not self.enable_swizzle:
            return
        if (l % 2) == 1:
            for i in range(0, self.n_qubits - 1, 2):
                qml.SWAP(wires=[i, i + 1])

    # ---------------------- main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure transforms
        x = np.asarray(x, dtype=float).reshape(-1)
        d = x.shape[0]
        self._ensure_transforms(d)

        # layer loop (1-indexed for formulas)
        for l in range(1, self.layers + 1):
            x_l = self._pre_transform(x, l)

            # Amplitude upload A_l
            self._apply_amplitude_upload(x_l=x_l, l=l)

            # Axis-twirled stack S_l
            self._apply_stack_S(x_l=x_l, l=l)

            # Parity microblocks (Z, X, Y-even)
            self._parity_block_Z(x_l=x_l, l=l)
            self._parity_block_X(x_l=x_l, l=l)
            self._parity_block_Y(x_l=x_l, l=l)

            # Echo ladders M_Z, M_X, M_Y (from D, L, G at scales {1,2,4})
            self._echo_ladder(family="D", axes="Z", x_l=x_l, l=l)
            self._echo_ladder(family="L", axes="X", x_l=x_l, l=l)
            self._echo_ladder(family="G", axes="Y", x_l=x_l, l=l)

            # Wire swizzle Pi_l
            self._swizzle(l=l)
