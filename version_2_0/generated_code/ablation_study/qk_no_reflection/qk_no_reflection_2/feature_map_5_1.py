import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional
from math import gcd, pi


class BlueChirpletDCTFeatureMap(BaseFeatureMap):
    """BLUE-CHIRPLET-DCT PARSE-QFM: Low-Discrepancy Dual Parity + DCT Decorrelated Chirplet Stacks

    Key components:
    - Orthonormal DCT-II pre-transform to decorrelate PCA features
    - Blue-noise (golden-ratio) parity masks for echoed parity microblocks
    - Multi-family stacks: D (sum/stride), L (diff/stride), G (localized chirplets)
    - Echo ladder with axis-dependent graphs and lightweight twirls in {H, HS}

    Notes:
    - No measurements are performed. This prepares a state embedding only.
    - Works with arbitrary number of qubits (n_qubits). Evaluation target: n_qubits=10.
    - Input x is a length-d vector, typically d=80 after PCA.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_layers: int = 3,
        encoding_scale_amp: float = 1.1,
        stack_strength: float = 0.9,
        parity_strength_z: float = 0.8,
        parity_strength_x: float = 0.8,
        include_scale16: bool = True,
        layer_decay: float = 1.0,
    ) -> None:
        """Initialize the BLUE-CHIRPLET-DCT feature map.

        Args:
            n_qubits (int): number of qubits
            depth_layers (int, optional): number of encoding layers (circuit depth). Defaults to 3.
            encoding_scale_amp (float, optional): amplitude (RY triads) scaling. Defaults to 1.1.
            stack_strength (float, optional): base scaling for D/L/G stacks. Defaults to 0.9.
            parity_strength_z (float, optional): scaling for Z-parity echoed block. Defaults to 0.8.
            parity_strength_x (float, optional): scaling for X-parity echoed block. Defaults to 0.8.
            include_scale16 (bool, optional): include s=16 scale for S_l on even layers. Defaults to True.
            layer_decay (float, optional): per-layer decay factor for all angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth_layers: int = max(1, int(depth_layers))
        self.encoding_scale_amp: float = float(encoding_scale_amp)
        self.stack_strength: float = float(stack_strength)
        self.parity_strength_z: float = float(parity_strength_z)
        self.parity_strength_x: float = float(parity_strength_x)
        self.include_scale16: bool = bool(include_scale16)
        self.layer_decay: float = float(layer_decay)

        # fixed design constants
        self._eps: float = 1e-9
        # coprime hops per family (from idea)
        self._hop_A: int = 11
        self._hop_D: int = 7
        self._hop_L: int = 13
        self._hop_D8: int = 21
        self._hop_L8: int = 23
        # beta per scale (energy-balanced)
        self._beta: Dict[int, float] = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}

        # DCT cache
        self._dct_dim: Optional[int] = None
        self._dct_matrix: Optional[np.ndarray] = None

    # ============================
    # Utility helpers (classical)
    # ============================
    def _ensure_dct(self, d: int) -> None:
        if self._dct_dim == d and self._dct_matrix is not None:
            return
        # Orthonormal DCT-II matrix (d x d)
        M = np.zeros((d, d), dtype=float)
        factor0 = np.sqrt(1.0 / d)
        factor = np.sqrt(2.0 / d)
        j = np.arange(d)
        M[0, :] = factor0
        for k in range(1, d):
            M[k, :] = factor * np.cos(pi * (j + 0.5) * k / d)
        self._dct_matrix = M
        self._dct_dim = d

    def _dct2(self, x: np.ndarray) -> np.ndarray:
        d = int(x.shape[0])
        self._ensure_dct(d)
        return self._dct_matrix @ x  # type: ignore

    def _golden_coprime(self, n: int) -> int:
        # choose from {floor(phi*n)-1, floor(phi*n), floor(phi*n)+1} coprime to n
        phi = (np.sqrt(5.0) - 1.0) / 2.0
        base = int(np.floor(phi * n))
        candidates = [base - 1, base, base + 1]
        for h in candidates:
            if h <= 0:
                continue
            if gcd(h, n) == 1:
                return h
        # fallback: smallest coprime > 1
        for h in range(2, n):
            if gcd(h, n) == 1:
                return h
        return 1

    def _mask_indices(self, n: int, m: int, hop: int, offset: int) -> List[int]:
        sel: List[int] = []
        seen = set()
        cur = offset % n
        for _ in range(m * 2 + 2):  # small safety overshoot
            if cur not in seen:
                sel.append(cur)
                seen.add(cur)
                if len(sel) >= m:
                    break
            cur = (cur + hop) % n
        return sel

    def _hann(self, L: int) -> np.ndarray:
        if L <= 1:
            return np.ones((L,), dtype=float)
        n = np.arange(L)
        return 0.5 - 0.5 * np.cos(2.0 * pi * n / (L - 1))

    def _twirl_rz(self, wire: int, angle: float, use_hs: bool) -> None:
        # B RZ B^† with B in {H, HS}
        if use_hs:
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
            qml.RZ(phi=angle, wires=wire)
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)
        else:
            qml.Hadamard(wires=wire)
            qml.RZ(phi=angle, wires=wire)
            qml.Hadamard(wires=wire)

    # ============================
    # Graph echoes (quantum)
    # ============================
    def _edges_for_axis(self, axis: str, layer: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        # axis-dependent step schedule (mild variation across layers)
        if axis == 'Z':
            step = 1 + (layer % 2)
        elif axis == 'X':
            step = 2 + ((layer + 1) % 2)
        else:  # 'Y'
            step = 3 if n > 3 else 1
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + step) % n
            if i < j:
                edges.append((i, j))
        return edges

    def _enter_echo(self, axis: str, layer: int) -> None:
        odd_wires = [w for w in range(self.n_qubits) if (w % 2) == 1]
        if axis == 'X':
            for w in odd_wires:
                qml.Hadamard(wires=w)
        elif axis == 'Y':
            for w in odd_wires:
                qml.S(wires=w)
                qml.Hadamard(wires=w)
        for (u, v) in self._edges_for_axis('Z', layer):
            qml.CZ(wires=(u, v))

    def _exit_echo(self, axis: str, layer: int) -> None:
        for (u, v) in self._edges_for_axis('Z', layer):
            qml.CZ(wires=(u, v))
        odd_wires = [w for w in range(self.n_qubits) if (w % 2) == 1]
        if axis == 'X':
            for w in odd_wires:
                qml.Hadamard(wires=w)
        elif axis == 'Y':
            for w in odd_wires:
                qml.Hadamard(wires=w)
            for w in odd_wires:
                qml.adjoint(qml.S)(wires=w)

    # ============================
    # Feature construction
    # ============================
    def _build_D_channels(self, xp: np.ndarray, scales: List[int]) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
        d = xp.shape[0]
        channels: Dict[int, np.ndarray] = {}
        norms: Dict[int, float] = {}
        for s in scales:
            v = 0.5 * xp + 0.5 * np.roll(xp, -s)
            channels[s] = v
            norms[s] = float(np.sqrt(np.mean(v * v)) + self._eps)
        return channels, norms

    def _build_L_channels(self, xp: np.ndarray, scales: List[int]) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
        d = xp.shape[0]
        channels: Dict[int, np.ndarray] = {}
        norms: Dict[int, float] = {}
        for s in scales:
            v = 0.5 * xp - 0.5 * np.roll(xp, -s)
            channels[s] = v
            norms[s] = float(np.sqrt(np.mean(v * v)) + self._eps)
        return channels, norms

    def _build_G_bank(self, xp: np.ndarray, scales: List[int]) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, np.ndarray]]:
        # Returns per-scale dictionaries of projections and norms per tile index
        # projections[s]["cos"][m], projections[s]["sin"][m]
        # norms[s][m]
        d = xp.shape[0]
        projections: Dict[int, Dict[str, np.ndarray]] = {}
        norms: Dict[int, np.ndarray] = {}
        j = np.arange(d)
        # base frequencies per scale
        for s in scales:
            wlen = max(2, d // (2 * s))
            hop = max(1, wlen // 2)
            starts = list(range(0, max(1, d - wlen + 1), hop))
            M = len(starts)
            k_s = max(1, s)
            cos_all = np.cos(2.0 * pi * k_s * j / d)
            sin_all = np.sin(2.0 * pi * k_s * j / d)
            proj_cos = np.zeros((M,), dtype=float)
            proj_sin = np.zeros((M,), dtype=float)
            norm_m = np.zeros((M,), dtype=float)
            hann_win = self._hann(wlen)
            for mi, st in enumerate(starts):
                idx = np.arange(st, st + wlen)
                w = hann_win
                xc = xp[idx]
                c = w * cos_all[idx]
                s_ = w * sin_all[idx]
                proj_cos[mi] = float(np.sum(xc * c))
                proj_sin[mi] = float(np.sum(xc * s_))
                norm_m[mi] = float(np.sqrt(np.sum(c * c) + np.sum(s_ * s_)) + self._eps)
            projections[s] = {"cos": proj_cos, "sin": proj_sin}
            norms[s] = norm_m
        return projections, norms

    def _amplitude_triads(self, xp: np.ndarray, layer: int, qubit: int) -> Tuple[float, float, float]:
        # L1-balanced triads: Fourier, cas, chirp-like
        d = xp.shape[0]
        j = np.arange(d)
        # Fourier modes drift mildly with layer and qubit
        k1 = 1 + (layer % 2)
        k2 = 2 + ((qubit + layer) % 3)
        w1 = np.cos(2.0 * pi * k1 * j / d)
        w2 = np.cos(2.0 * pi * k2 * j / d) + np.sin(2.0 * pi * k2 * j / d)
        # chirp centered via coprime hop
        center = (qubit + self._hop_A * layer) % d
        # quadratic phase chirp, softly windowed
        chirp = np.cos(2.0 * pi * ((j - center) ** 2) / max(4.0, float(d)))
        w3 = 0.5 * (self._hann(d)) * chirp + 0.5 * chirp
        def l1_norm(u: np.ndarray) -> float:
            s = float(np.sum(np.abs(u)))
            return s if s > self._eps else 1.0
        a1 = float(np.dot(xp, w1) / l1_norm(w1))
        a2 = float(np.dot(xp, w2) / l1_norm(w2))
        a3 = float(np.dot(xp, w3) / l1_norm(w3))
        return a1, a2, a3

    # ============================
    # Main feature map (quantum)
    # ============================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # 1) DCT-II pre-transform (orthonormal)
        x = np.asarray(x, dtype=float).reshape(-1)
        d = int(x.shape[0])
        xp = self._dct2(x)

        # 2) Precompute channels and energy norms
        core_scales = [1, 2, 4, 8]
        all_scales = core_scales + ([16] if self.include_scale16 else [])
        Dch, Dnorm = self._build_D_channels(xp, all_scales)
        Lch, Lnorm = self._build_L_channels(xp, all_scales)
        Gproj, Gnorm = self._build_G_bank(xp, core_scales + ([16] if self.include_scale16 else []))

        # handy funcs for phase extraction per family
        def r_idx(hop: int, l: int, q: int) -> int:
            return (q + hop * l) % d

        def alpha_l(l: int) -> float:
            return float((self.layer_decay ** l))

        # 3) Blue-noise mask parameters for parity microblocks
        n = self.n_qubits
        hopZ = self._golden_coprime(n)
        hopX = self._golden_coprime(n - 1 if n > 2 else n)  # distinct but still coprime
        dZ = self._golden_coprime(n)
        dX = self._golden_coprime(n - 2 if n > 3 else n)
        mZ = max(1, n // 3)
        mX = max(1, n // 3)

        # 4) Apply layers
        for l in range(self.depth_layers):
            # A_l: amplitude upload with enriched RY triads
            for q in range(n):
                a1, a2, a3 = self._amplitude_triads(xp, l, q)
                sA = self.encoding_scale_amp * alpha_l(l)
                qml.RY(phi=sA * a1, wires=q)
                qml.RY(phi=sA * a2, wires=q)
                qml.RY(phi=sA * a3, wires=q)

            # S_l: axis-twirled stacks over families/scales (B in {H, HS})
            use_scales = list(core_scales)
            if self.include_scale16 and (l % 2 == 0):
                use_scales.append(16)
            for f_idx, fam in enumerate(["D", "L", "G"]):
                for s in use_scales:
                    beta = self._beta.get(s, 1.0)
                    for q in range(n):
                        if fam == "D":
                            idx = r_idx(self._hop_D, l, q)
                            val = Dch.get(s, Dch[core_scales[0]])[idx] / Dnorm.get(s, 1.0)
                        elif fam == "L":
                            idx = r_idx(self._hop_L, l, q)
                            val = Lch.get(s, Lch[core_scales[0]])[idx] / Lnorm.get(s, 1.0)
                        else:  # G family
                            # tile assignment via coprime hop 5
                            k_s = max(1, s)
                            # construct tiles count M for scale s used in G bank
                            wlen = max(2, d // (2 * s))
                            hop = max(1, wlen // 2)
                            M = max(1, len(list(range(0, max(1, d - wlen + 1), hop))))
                            m = (q + 5 * l) % M
                            # alternate cos/sin by qubit parity
                            if (q % 2) == 0:
                                raw = Gproj[s]["cos"][m]
                            else:
                                raw = Gproj[s]["sin"][m]
                            val = raw / Gnorm[s][m]
                        gamma = self.stack_strength * alpha_l(l) * beta
                        angle = gamma * val
                        # deterministic twirl schedule
                        s_idx = use_scales.index(s)
                        use_hs = ((f_idx + s_idx + l + q) % 2) == 1
                        self._twirl_rz(wire=q, angle=angle, use_hs=use_hs)

            # M_par^Z: echoed parity microblock (Z-sector)
            maskZ = self._mask_indices(n=n, m=mZ, hop=hopZ, offset=(l * dZ))
            self._enter_echo(axis='Z', layer=l)
            for t, q in enumerate(maskZ):
                idx_d8 = (q + self._hop_D8 * l) % d
                v = Dch[8][idx_d8] / Dnorm[8]
                ang = self.parity_strength_z * alpha_l(l) * v
                if (t % 2) == 0:
                    qml.RX(phi=ang, wires=q)
                else:
                    qml.RY(phi=ang, wires=q)
            self._exit_echo(axis='Z', layer=l)

            # M_par^X: echoed parity microblock (X-sector)
            maskX = self._mask_indices(n=n, m=mX, hop=hopX, offset=(l * dX + 1))
            self._enter_echo(axis='X', layer=l)
            for t, q in enumerate(maskX):
                idx_l8 = (q + self._hop_L8 * l) % d
                v = Lch[8][idx_l8] / Lnorm[8]
                ang = self.parity_strength_x * alpha_l(l) * v
                if (t % 2) == 0:
                    qml.RZ(phi=ang, wires=q)
                else:
                    qml.RY(phi=ang, wires=q)
            self._exit_echo(axis='X', layer=l)

            # M_Z: D-family phases under Z-echo
            self._enter_echo(axis='Z', layer=l)
            for q in range(n):
                phi_z = 0.0
                for s in [1, 2, 4]:
                    beta = self._beta[s]
                    idx = r_idx(self._hop_D, l, q)
                    phi_z += self.stack_strength * alpha_l(l) * beta * (Dch[s][idx] / Dnorm[s])
                qml.RZ(phi=phi_z, wires=q)
            self._exit_echo(axis='Z', layer=l)

            # M_X: L-family phases under X-echo
            self._enter_echo(axis='X', layer=l)
            for q in range(n):
                phi_x = 0.0
                for s in [1, 2, 4]:
                    beta = self._beta[s]
                    idx = r_idx(self._hop_L, l, q)
                    phi_x += self.stack_strength * alpha_l(l) * beta * (Lch[s][idx] / Lnorm[s])
                qml.RX(phi=phi_x, wires=q)
            self._exit_echo(axis='X', layer=l)

            # M_Y: G-family phases under Y-echo
            self._enter_echo(axis='Y', layer=l)
            for q in range(n):
                phi_y = 0.0
                for s in [1, 2, 4]:
                    beta = self._beta[s]
                    wlen = max(2, d // (2 * s))
                    hop = max(1, wlen // 2)
                    M = max(1, len(list(range(0, max(1, d - wlen + 1), hop))))
                    m = (q + 5 * l) % M
                    if (q % 2) == 0:
                        raw = Gproj[s]["cos"][m]
                    else:
                        raw = Gproj[s]["sin"][m]
                    val = raw / Gnorm[s][m]
                    phi_y += self.stack_strength * alpha_l(l) * beta * val
                qml.RY(phi=phi_y, wires=q)
            self._exit_echo(axis='Y', layer=l)

        # End of feature_map: no measurements
