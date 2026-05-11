import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class FAMSPLITROTPARSEAAQFMFeatureMap(BaseFeatureMap):
    """FAM-SPLIT ROT-PARSE-AA-QFM: Family‑Split Orthogonalization, Rotating Dual‑Parity Cycle,
    and Anti‑Aliased Long Strides.

    Dynamic in qubit count; defaults tuned for a 10-qubit noiseless simulator with 80-dim inputs in [0,1].

    Args:
        n_qubits (int): number of qubits.
        layers (int, optional): number of layers (3-layer rotating parity cycle repeats). Defaults to 3.
        amp_strength (float, optional): scale for RY amplitude upload. Defaults to 1.1.
        twirl_strength (float, optional): base scale for stack axis-twirled channels. Defaults to 1.0.
        ladder_strength (float, optional): scale for echo ladders M_{Z/X/Y}. Defaults to 0.6.
        parity_strength (float, optional): scale for parity microblocks. Defaults to 0.8.
        aa_weight8 (float, optional): anti-alias mixing weight for s=8 channels. Defaults to 0.3.
        aa_weight16 (float, optional): anti-alias mixing weight for s=16 channels (stacks only). Defaults to 0.25.
        enable_swizzle (bool, optional): apply lightweight wire permutations per layer. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        amp_strength: float = 1.1,
        twirl_strength: float = 1.0,
        ladder_strength: float = 0.6,
        parity_strength: float = 0.8,
        aa_weight8: float = 0.3,
        aa_weight16: float = 0.25,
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
        self.aa_weight8: float = float(aa_weight8)
        self.aa_weight16: float = float(aa_weight16)
        self.enable_swizzle: bool = bool(enable_swizzle)

        # internal constants
        self._d: Optional[int] = None
        self._M_srht: Optional[np.ndarray] = None  # used for D, G, amplitude
        self._M_dct: Optional[np.ndarray] = None   # used for L
        self._rng_seed: int = 271828  # deterministic
        self._hops = {"D": 7, "L": 13, "G": 17}
        self._beta_by_scale = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}

    # ---------------------- orthonormal transforms ----------------------
    def _ensure_transforms(self, d: int) -> None:
        if self._d == d and self._M_srht is not None and self._M_dct is not None:
            return
        self._d = d
        self._M_srht = self._build_srht_like(d=d, seed=self._rng_seed)
        self._M_dct = self._build_dct2(n=d)

    @staticmethod
    def _build_dct2(n: int) -> np.ndarray:
        # Orthonormal DCT-II matrix
        M = np.zeros((n, n), dtype=float)
        j = np.arange(n, dtype=float)
        M[0, :] = np.sqrt(1.0 / n)
        factor = np.sqrt(2.0 / n)
        for k in range(1, n):
            M[k, :] = factor * np.cos(np.pi * (j + 0.5) * k / n)
        return M

    @staticmethod
    def _build_srht_like(d: int, seed: int = 0) -> np.ndarray:
        # SRHT-like random orthonormal matrix via QR of Rademacher matrix
        rng = np.random.default_rng(seed)
        R = rng.choice([-1.0, 1.0], size=(d, d))
        Q, _ = np.linalg.qr(R)
        # Use slogdet to avoid numerical warnings from det
        sign, _ = np.linalg.slogdet(Q)
        if sign < 0:
            Q[:, 0] *= -1.0
        return Q

    # ---------------------- helpers: linear channels ----------------------
    @staticmethod
    def _circ_shift(a: np.ndarray, k: int) -> np.ndarray:
        if k == 0:
            return a
        return np.roll(a, shift=k)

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
        # Local second-difference at stride s (balanced, suppresses DC)
        if s <= 0:
            return x.copy()
        return x - 0.5 * (np.roll(x, s) + np.roll(x, -s))

    @staticmethod
    def _chirplet_filter(x: np.ndarray, s: int) -> np.ndarray:
        # Hann-windowed cosine chirplet-like convolution at scale s (circular)
        n = x.shape[0]
        if s <= 1:
            return x.copy()
        half = max(1, s // 2)
        k = np.arange(-half, half + 1)
        hann = 0.5 * (1.0 + np.cos(2.0 * np.pi * k / (2 * half + 1)))
        carrier = np.cos(2.0 * np.pi * k / max(2 * s, 2))
        kernel = hann * carrier
        kernel /= np.sum(np.abs(kernel)) + 1e-9
        out = np.zeros_like(x, dtype=float)
        for idx, coeff in enumerate(kernel):
            out += coeff * np.roll(x, int(k[idx]))
        return out

    def _family_channel(self, family: str, s: int, x_pre: np.ndarray, l: int, allow_s16: bool) -> np.ndarray:
        # Apply permutation P_f(l), then W_f^{(s)}; normalize energy and anti-alias for long strides
        d = x_pre.shape[0]
        hop = self._hops[family]
        perm = (np.arange(d) + hop * l) % d
        x_p = x_pre[perm]
        if family == "D":
            y = self._box_filter(x=x_p, s=s)
        elif family == "L":
            y = self._laplacian_filter(x=x_p, s=s)
        else:  # "G"
            y = self._chirplet_filter(x=x_p, s=s)
        # energy balance
        c = np.sqrt(np.mean(y * y) + 1e-9)
        y = y / c
        # anti-aliasing
        if s == 8:
            x_half = self._circ_shift(x_p, s // 2)
            if family == "D":
                y_half = self._box_filter(x=x_half, s=s)
            elif family == "L":
                y_half = self._laplacian_filter(x=x_half, s=s)
            else:
                y_half = self._chirplet_filter(x=x_half, s=s)
            c2 = np.sqrt(np.mean(y_half * y_half) + 1e-9)
            y = y + self.aa_weight8 * (y_half / c2)
        if s == 16 and allow_s16:
            x_half = self._circ_shift(x_p, s // 2)
            if family == "D":
                y_half = self._box_filter(x=x_half, s=s)
            elif family == "L":
                y_half = self._laplacian_filter(x=x_half, s=s)
            else:
                y_half = self._chirplet_filter(x=x_half, s=s)
            c2 = np.sqrt(np.mean(y_half * y_half) + 1e-9)
            y = y + self.aa_weight16 * (y_half / c2)
        return y

    # ---------------------- basis twirls ----------------------
    @staticmethod
    def _basis_enter(option: int, wire: int) -> None:
        # option 0: H ; option 1: S^† then H
        if option == 0:
            qml.Hadamard(wires=wire)
        else:
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)

    @staticmethod
    def _basis_exit(option: int, wire: int) -> None:
        if option == 0:
            qml.Hadamard(wires=wire)
        else:
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)

    # ---------------------- echo entanglers ----------------------
    def _echo_cz(self) -> None:
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])

    def _echo_cnot(self) -> None:
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

    # ---------------------- masks ----------------------
    def _blue_noise_mask(self, n: int, k: int, hop: int, start: int) -> List[int]:
        k = max(0, min(n, k))
        if k == 0:
            return []
        step = hop if np.gcd(hop, n) == 1 else (hop + 1)
        idxs: List[int] = []
        i = start % n
        while len(idxs) < k:
            if i not in idxs:
                idxs.append(i)
            i = (i + step) % n
        return idxs

    def _disjoint_masks_pair(
        self, l: int, dens1: float, dens2: float, hop1: int, hop2: int, off1: int, off2: int
    ) -> Tuple[List[int], List[int]]:
        n = self.n_qubits
        k1 = max(1, int(np.floor(n * dens1)))
        k2 = max(1, int(np.floor(n * dens2)))
        m1 = self._blue_noise_mask(n=n, k=k1, hop=hop1, start=(off1 + (l + 1) * (hop1 + 1)))
        # build m2 disjoint from m1
        base = self._blue_noise_mask(n=n, k=n, hop=hop2, start=(off2 + (l + 1) * (hop2 + 1)))
        m2: List[int] = []
        for i in base:
            if i not in m1 and i not in m2:
                m2.append(i)
            if len(m2) >= k2:
                break
        return m1, m2

    # ---------------------- amplitude upload ----------------------
    def _apply_amplitude_upload(self, x_amp: np.ndarray, l: int) -> None:
        d = x_amp.shape[0]
        for q in range(self.n_qubits):
            j0 = (q * 7 + 11 * (l + 1)) % d
            j1 = (j0 + 17) % d
            j2 = (j1 + 19) % d
            w = np.array([1.0, -1.0, 1.0], dtype=float)
            w /= np.sum(np.abs(w))
            val = w[0] * x_amp[j0] + w[1] * x_amp[j1] + w[2] * x_amp[j2]
            qml.RY(phi=self.amp_strength * float(val), wires=q)

    # ---------------------- stack S_l ----------------------
    def _apply_stack_S(self, x_D: np.ndarray, x_L: np.ndarray, x_G: np.ndarray, l: int) -> None:
        alpha_l = (0.9 ** l) * self.twirl_strength
        # D and L include s=16; G uses up to s=8
        scales_DL = [1, 2, 4, 8, 16]
        scales_G = [1, 2, 4, 8]
        # D-family
        for s in scales_DL:
            y = self._family_channel("D", s, x_pre=x_D, l=l, allow_s16=True)
            beta = self._beta_by_scale.get(s, 0.0)
            gamma = alpha_l * beta
            hop = self._hops["D"]
            for q in range(self.n_qubits):
                r = (q + hop * l) % y.shape[0]
                option = (q + l + s) % 2
                self._basis_enter(option=option, wire=q)
                qml.RZ(phi=gamma * float(y[r]), wires=q)
                self._basis_exit(option=option, wire=q)
        # L-family
        for s in scales_DL:
            y = self._family_channel("L", s, x_pre=x_L, l=l, allow_s16=True)
            beta = self._beta_by_scale.get(s, 0.0)
            gamma = alpha_l * beta
            hop = self._hops["L"]
            for q in range(self.n_qubits):
                r = (q + hop * l) % y.shape[0]
                option = (q + l + s + 1) % 2
                self._basis_enter(option=option, wire=q)
                qml.RZ(phi=gamma * float(y[r]), wires=q)
                self._basis_exit(option=option, wire=q)
        # G-family (chirplet)
        for s in scales_G:
            y = self._family_channel("G", s, x_pre=x_G, l=l, allow_s16=False)
            beta = self._beta_by_scale.get(s, 0.0)
            gamma = alpha_l * beta
            hop = self._hops["G"]
            for q in range(self.n_qubits):
                r = (q + hop * l) % y.shape[0]
                option = (q + l + s + 2) % 2
                self._basis_enter(option=option, wire=q)
                qml.RZ(phi=gamma * float(y[r]), wires=q)
                self._basis_exit(option=option, wire=q)

    # ---------------------- rotating dual-parity blocks ----------------------
    def _layer_type(self, l: int) -> str:
        # l starts at 1
        m = (l - 1) % 3
        return ["T0", "T1", "T2"][m]

    def _parity_block_Z(self, x_D: np.ndarray, l: int, mask: List[int]) -> None:
        d = x_D.shape[0]
        y = self._family_channel("D", 8, x_pre=x_D, l=l, allow_s16=False)
        gamma = self.parity_strength * (0.9 ** l)
        self._echo_cz()
        for q in mask:
            r = (q + 21 * l) % d
            angle = gamma * float(y[r])
            if (q % 2) == 0:
                qml.RX(phi=angle, wires=q)
            else:
                qml.RY(phi=angle, wires=q)
        self._echo_cz()

    def _parity_block_X(self, x_L: np.ndarray, l: int, mask: List[int]) -> None:
        d = x_L.shape[0]
        y = self._family_channel("L", 8, x_pre=x_L, l=l, allow_s16=False)
        gamma = self.parity_strength * (0.9 ** l)
        self._echo_cnot()
        for q in mask:
            r = (q + 23 * l) % d
            angle = gamma * float(y[r])
            if (q % 2) == 0:
                qml.RZ(phi=angle, wires=q)
            else:
                qml.RY(phi=angle, wires=q)
        self._echo_cnot()

    def _parity_block_Y(self, x_G: np.ndarray, l: int, mask: List[int]) -> None:
        # chirplet-based with phase-offset anti-aliasing at s=8
        base = self._family_channel("G", 8, x_pre=x_G, l=l, allow_s16=False)
        off = self._circ_shift(base, 4)
        gamma = 0.75 * self.parity_strength * (0.9 ** l)
        d = base.shape[0]
        self._echo_cz()
        for q in mask:
            m = (q * 11 + 7 * (l + 1)) % d
            val = base[m] + self.aa_weight8 * off[m]
            angle = gamma * float(val)
            if (q % 2) == 0:
                qml.RX(phi=angle, wires=q)
            else:
                qml.RZ(phi=angle, wires=q)
        self._echo_cz()

    # ---------------------- echo ladders M_alpha ----------------------
    def _echo_ladder(self, family: str, axis: str, x_pre: np.ndarray, l: int) -> None:
        scales = [1, 2, 4]
        alpha = self.ladder_strength * (0.9 ** l)
        hop = self._hops[family]
        # entangler and single-qubit rotation for the axis
        if axis == "Z":
            ent = self._echo_cz
            rot = lambda angle, q: qml.RZ(phi=angle, wires=q)
        elif axis == "X":
            ent = self._echo_cnot
            rot = lambda angle, q: qml.RX(phi=angle, wires=q)
        else:  # "Y"
            ent = self._echo_cz
            rot = lambda angle, q: qml.RY(phi=angle, wires=q)
        chans = [self._family_channel(family, s, x_pre=x_pre, l=l, allow_s16=False) for s in scales]
        betas = [self._beta_by_scale[s] for s in scales]
        ent()
        for q in range(self.n_qubits):
            vals = []
            for y in chans:
                r = (q + hop * l) % y.shape[0]
                vals.append(float(y[r]))
            angle = alpha * float(np.dot(betas, vals))
            rot(angle, q)
        ent()

    # ---------------------- wire permutation ----------------------
    def _swizzle(self, l: int) -> None:
        if not self.enable_swizzle:
            return
        mode = (l - 1) % 3
        if mode == 0:
            for i in range(0, self.n_qubits - 1, 2):
                qml.SWAP(wires=[i, i + 1])
        elif mode == 1:
            for i in range(1, self.n_qubits - 1, 2):
                qml.SWAP(wires=[i, i + 1])
        else:
            # edge swap if even length
            if self.n_qubits >= 2:
                qml.SWAP(wires=[0, self.n_qubits - 1])

    # ---------------------- main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        self._ensure_transforms(d=x.shape[0])

        # family-split orthogonalization
        x_D = self._M_srht @ x   # used by D family and Z parity
        x_L = self._M_dct @ x    # used by L family and X parity
        x_G = self._M_srht @ x   # used by G family and Y parity
        x_amp = self._M_srht @ x # amplitude upload

        for l in range(1, self.layers + 1):
            # Amplitude upload A_l(x)
            self._apply_amplitude_upload(x_amp=x_amp, l=l)

            # Axis-twirled stacks S_l(x)
            self._apply_stack_S(x_D=x_D, x_L=x_L, x_G=x_G, l=l)

            # Rotating dual-parity cycle
            ltype = self._layer_type(l=l)
            # Build disjoint masks for the two active sectors
            m1, m2 = self._disjoint_masks_pair(
                l=l, dens1=(1.0 / 3.0), dens2=(1.0 / 4.0), hop1=5, hop2=7, off1=2, off2=3
            )
            if ltype == "T0":  # (Z, X)
                self._parity_block_Z(x_D=x_D, l=l, mask=m1)
                self._parity_block_X(x_L=x_L, l=l, mask=m2)
            elif ltype == "T1":  # (X, Y)
                self._parity_block_X(x_L=x_L, l=l, mask=m1)
                self._parity_block_Y(x_G=x_G, l=l, mask=m2)
            else:  # "T2" -> (Y, Z)
                self._parity_block_Y(x_G=x_G, l=l, mask=m1)
                self._parity_block_Z(x_D=x_D, l=l, mask=m2)

            # Echo ladders M_Z, M_X, M_Y
            self._echo_ladder(family="D", axis="Z", x_pre=x_D, l=l)
            self._echo_ladder(family="L", axis="X", x_pre=x_L, l=l)
            self._echo_ladder(family="G", axis="Y", x_pre=x_G, l=l)

            # Wire permutation Pi_l
            self._swizzle(l=l)
