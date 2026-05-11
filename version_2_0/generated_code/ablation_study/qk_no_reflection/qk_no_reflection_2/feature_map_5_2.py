import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional
from math import gcd, pi


class SrhtBlueDualParseFeatureMap(BaseFeatureMap):
    """SRHT-BLUE DUAL-PARSE-QFM: SRHT Decorrelated, Chirplet-G, Low-Discrepancy Dual Parity Echo.

    - SRHT pre-transform (deterministic, orthogonal d x d) for decorrelation
    - Blue-noise parity masks with golden-ratio coprime hops
    - Multi-scale D/L/G stacks with twirls {H, HS}
    - Dual echoed parity microblocks on Z and X sectors

    Notes:
    - No measurements; state preparation only.
    - Dimension-agnostic in input d and qubit count n_qubits.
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
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            depth_layers (int, optional): number of layers. Defaults to 3.
            encoding_scale_amp (float, optional): amplitude RY scale. Defaults to 1.1.
            stack_strength (float, optional): base scaling for D/L/G stacks. Defaults to 0.9.
            parity_strength_z (float, optional): Z-parity microblock scale. Defaults to 0.8.
            parity_strength_x (float, optional): X-parity microblock scale. Defaults to 0.8.
            include_scale16 (bool, optional): include s=16 in stacks on even layers. Defaults to True.
            layer_decay (float, optional): per-layer multiplicative decay. Defaults to 1.0.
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

        # fixed constants
        self._eps: float = 1e-9
        self._hop_A: int = 11
        self._hop_D: int = 7
        self._hop_L: int = 13
        self._hop_D8: int = 21
        self._hop_L8: int = 23
        self._beta: Dict[int, float] = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}

        # SRHT cache per input dimension
        self._srht_dim: Optional[int] = None
        self._srht_matrix: Optional[np.ndarray] = None

    # -----------------------------
    # Classical helpers
    # -----------------------------
    def _hadamard_matrix(self, N: int) -> np.ndarray:
        """Construct normalized Walsh–Hadamard matrix of size N (power of 2)."""
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < N:
            H = (1.0 / np.sqrt(2.0)) * np.block([[H, H], [H, -H]])
        return H

    def _golden_coprime(self, n: int) -> int:
        phi = (np.sqrt(5.0) - 1.0) / 2.0
        base = int(np.floor(phi * max(2, n)))
        for h in [base - 1, base, base + 1, base + 2]:
            if h > 0 and gcd(h, max(1, n)) == 1:
                return h
        for h in range(2, max(2, n)):
            if gcd(h, n) == 1:
                return h
        return 1

    def _deterministic_signs(self, N: int) -> np.ndarray:
        idx = np.arange(N, dtype=float) + 1.0
        r = np.sin(idx * 12.9898 + 78.233) * 43758.5453
        s = np.where((r - np.floor(r)) >= 0.5, 1.0, -1.0)
        return s.astype(float)

    def _ensure_srht(self, d: int) -> None:
        if self._srht_dim == d and self._srht_matrix is not None:
            return
        # Build SRHT-like orthogonal matrix M (d x d), deterministic
        N = 1
        while N < d:
            N *= 2
        HN = self._hadamard_matrix(N)  # N x N, orthogonal
        # Select first d rows (rectangular embedding)
        Hsel = HN[:d, :]
        # Rademacher signs and permutation
        S = self._deterministic_signs(N)  # length N
        a = self._golden_coprime(N)
        b = N // 3
        perm = (a * np.arange(N) + b) % N
        col_idx = perm[:d].astype(int)
        # Form raw d x d matrix: Hsel[:, col_idx] * S[col_idx]
        M_raw = Hsel[:, col_idx] * S[col_idx][np.newaxis, :]
        # Orthonormalize columns via QR (deterministic)
        Q, R = np.linalg.qr(M_raw)
        diagR = np.diag(R)
        signs = np.where(np.abs(diagR) > 0.0, np.sign(diagR), 1.0)
        M = Q @ np.diag(signs)
        self._srht_matrix = M.astype(float)
        self._srht_dim = d

    def _srht(self, x: np.ndarray) -> np.ndarray:
        d = int(x.shape[0])
        self._ensure_srht(d)
        return self._srht_matrix @ x  # type: ignore

    def _hann(self, L: int) -> np.ndarray:
        if L <= 1:
            return np.ones((L,), dtype=float)
        n = np.arange(L, dtype=float)
        return 0.5 - 0.5 * np.cos(2.0 * pi * n / (L - 1))

    def _mask_indices(self, n: int, m: int, hop: int, offset: int) -> List[int]:
        sel: List[int] = []
        seen = set()
        cur = offset % max(1, n)
        for _ in range(m * 3 + 3):
            if cur not in seen:
                sel.append(cur)
                seen.add(cur)
                if len(sel) >= m:
                    break
            cur = (cur + hop) % n
        return sel

    def _disjoint_masks(self, n: int, mZ: int, mX: int, hopZ: int, hopX: int, offZ: int, offX: int) -> Tuple[List[int], List[int]]:
        maskZ = self._mask_indices(n=n, m=mZ, hop=hopZ, offset=offZ)
        maskX_raw = self._mask_indices(n=n, m=mX, hop=hopX, offset=offX)
        setZ = set(maskZ)
        maskX: List[int] = []
        cur = offX % n
        # Build X mask disjoint from Z mask
        for _ in range(n * 2):
            if cur not in setZ and cur not in maskX:
                maskX.append(cur)
                if len(maskX) >= mX:
                    break
            cur = (cur + hopX) % n
        if len(maskX) < mX:
            # fill by linear scan if needed
            for j in range(n):
                if j not in setZ and j not in maskX:
                    maskX.append(j)
                    if len(maskX) >= mX:
                        break
        return maskZ, maskX

    def _twirl_rz(self, wire: int, angle: float, use_hs: bool) -> None:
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

    # -----------------------------
    # Entangler echo ladder
    # -----------------------------
    def _edges_for_axis(self, axis: str, layer: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n <= 1:
            return []
        if axis == 'Z':
            step = 1 + (layer % 2)
        elif axis == 'X':
            step = 2 + ((layer + 1) % 2)
        else:
            step = 3 if n > 3 else 1
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + step) % n
            if i < j:
                edges.append((i, j))
        return edges

    def _enter_echo(self, axis: str, layer: int) -> None:
        odd = [w for w in range(self.n_qubits) if (w % 2) == 1]
        if axis == 'X':
            for w in odd:
                qml.Hadamard(wires=w)
        elif axis == 'Y':
            for w in odd:
                qml.S(wires=w)
                qml.Hadamard(wires=w)
        for (u, v) in self._edges_for_axis('Z', layer):
            qml.CZ(wires=(u, v))

    def _exit_echo(self, axis: str, layer: int) -> None:
        for (u, v) in self._edges_for_axis('Z', layer):
            qml.CZ(wires=(u, v))
        odd = [w for w in range(self.n_qubits) if (w % 2) == 1]
        if axis == 'X':
            for w in odd:
                qml.Hadamard(wires=w)
        elif axis == 'Y':
            for w in odd:
                qml.Hadamard(wires=w)
            for w in odd:
                qml.adjoint(qml.S)(wires=w)

    # -----------------------------
    # Channels and features
    # -----------------------------
    def _build_D_channels(self, xp: np.ndarray, scales: List[int]) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
        channels: Dict[int, np.ndarray] = {}
        norms: Dict[int, float] = {}
        d = xp.shape[0]
        for s in scales:
            v = 0.5 * xp + 0.5 * np.roll(xp, -s % d)
            channels[s] = v
            norms[s] = float(np.sqrt(np.mean(v * v)) + self._eps)
        return channels, norms

    def _build_L_channels(self, xp: np.ndarray, scales: List[int]) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
        channels: Dict[int, np.ndarray] = {}
        norms: Dict[int, float] = {}
        d = xp.shape[0]
        for s in scales:
            v = 0.5 * xp - 0.5 * np.roll(xp, -s % d)
            channels[s] = v
            norms[s] = float(np.sqrt(np.mean(v * v)) + self._eps)
        return channels, norms

    def _build_G_bank(self, xp: np.ndarray, scales: List[int]) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, np.ndarray]]:
        projections: Dict[int, Dict[str, np.ndarray]] = {}
        norms: Dict[int, np.ndarray] = {}
        d = xp.shape[0]
        j = np.arange(d, dtype=float)
        for s in scales:
            wlen = max(2, d // (2 * s))
            hop = max(1, wlen // 2)
            starts = list(range(0, max(1, d - wlen + 1), hop))
            M = len(starts)
            k_s = max(1, s)
            cos_all = np.cos(2.0 * pi * k_s * j / float(d))
            sin_all = np.sin(2.0 * pi * k_s * j / float(d))
            proj_cos = np.zeros((M,), dtype=float)
            proj_sin = np.zeros((M,), dtype=float)
            norm_m = np.zeros((M,), dtype=float)
            hw = self._hann(wlen)
            for mi, st in enumerate(starts):
                idx = np.arange(st, st + wlen)
                xc = xp[idx]
                c = hw * cos_all[idx]
                s_ = hw * sin_all[idx]
                proj_cos[mi] = float(np.sum(xc * c))
                proj_sin[mi] = float(np.sum(xc * s_))
                norm_m[mi] = float(np.sqrt(np.sum(c * c) + np.sum(s_ * s_)) + self._eps)
            projections[s] = {"cos": proj_cos, "sin": proj_sin}
            norms[s] = norm_m
        return projections, norms

    def _amplitude_triads(self, xp: np.ndarray, layer: int, qubit: int) -> Tuple[float, float, float]:
        d = xp.shape[0]
        j = np.arange(d, dtype=float)
        k1 = 1 + (layer % 2)
        k2 = 2 + ((qubit + layer) % 3)
        w1 = np.cos(2.0 * pi * k1 * j / float(d))
        w2 = np.cos(2.0 * pi * k2 * j / float(d)) + np.sin(2.0 * pi * k2 * j / float(d))
        center = (qubit + self._hop_A * layer) % d
        chirp = np.cos(2.0 * pi * ((j - float(center)) ** 2) / max(4.0, float(d)))
        w3 = 0.5 * self._hann(d) * chirp + 0.5 * chirp
        def l1(u: np.ndarray) -> float:
            s = float(np.sum(np.abs(u)))
            return s if s > self._eps else 1.0
        a1 = float(np.dot(xp, w1) / l1(w1))
        a2 = float(np.dot(xp, w2) / l1(w2))
        a3 = float(np.dot(xp, w3) / l1(w3))
        return a1, a2, a3

    # -----------------------------
    # Main feature map
    # -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        d = int(x.shape[0])

        # 1) SRHT pre-transform
        xp = self._srht(x)

        # 2) Build channels and energy norms
        core_scales = [1, 2, 4, 8]
        all_scales = core_scales + ([16] if self.include_scale16 else [])
        Dch, Dnorm = self._build_D_channels(xp, all_scales)
        Lch, Lnorm = self._build_L_channels(xp, all_scales)
        Gproj, Gnorm = self._build_G_bank(xp, core_scales + ([16] if self.include_scale16 else []))

        def r_idx(hop: int, l: int, q: int) -> int:
            return (q + hop * l) % d

        def alpha_l(l: int) -> float:
            return float(self.layer_decay ** l)

        # 3) Parity mask params
        n = self.n_qubits
        mZ = max(1, n // 3)
        mX = max(1, n // 3)
        hopZ = self._golden_coprime(n)
        hopX = self._golden_coprime(n - 1 if n > 2 else n)
        dZ = self._golden_coprime(n)
        dX = self._golden_coprime(n - 2 if n > 3 else n)

        # 4) Layers
        for l in range(self.depth_layers):
            # A_l: enriched amplitude RY triads
            for q in range(n):
                a1, a2, a3 = self._amplitude_triads(xp, l, q)
                sA = self.encoding_scale_amp * alpha_l(l)
                qml.RY(phi=sA * a1, wires=q)
                qml.RY(phi=sA * a2, wires=q)
                qml.RY(phi=sA * a3, wires=q)

            # S_l: axis-twirled stacks with {H, HS}
            use_scales = list(core_scales)
            if self.include_scale16 and (l % 2 == 0):
                use_scales.append(16)
            for f_idx, fam in enumerate(["D", "L", "G"]):
                for s in use_scales:
                    beta = self._beta.get(s, 1.0)
                    for q in range(n):
                        if fam == "D":
                            idx = r_idx(self._hop_D, l, q)
                            val = Dch.get(s, Dch[1])[idx] / Dnorm.get(s, 1.0)
                        elif fam == "L":
                            idx = r_idx(self._hop_L, l, q)
                            val = Lch.get(s, Lch[1])[idx] / Lnorm.get(s, 1.0)
                        else:
                            wlen = max(2, d // (2 * s))
                            hop = max(1, wlen // 2)
                            Mtiles = max(1, len(list(range(0, max(1, d - wlen + 1), hop))))
                            m = (q + 5 * l) % Mtiles
                            raw = Gproj[s]["cos"][m] if (q % 2) == 0 else Gproj[s]["sin"][m]
                            val = raw / Gnorm[s][m]
                        gamma = self.stack_strength * alpha_l(l) * beta
                        angle = gamma * val
                        s_idx = use_scales.index(s)
                        use_hs = ((f_idx + s_idx + l + q) % 2) == 1
                        self._twirl_rz(wire=q, angle=angle, use_hs=use_hs)

            # Parity microblocks (disjoint masks)
            maskZ, maskX = self._disjoint_masks(
                n=n, mZ=mZ, mX=mX, hopZ=hopZ, hopX=hopX, offZ=l * dZ, offX=l * dX + 1
            )

            # M_par^Z: echoed with D8 channel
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

            # M_par^X: echoed with L8 channel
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

            # Partitioned echoes per family
            # M_Z: D family
            self._enter_echo(axis='Z', layer=l)
            for q in range(n):
                phi_z = 0.0
                for s in [1, 2, 4, 8]:
                    beta = self._beta[s]
                    idx = r_idx(self._hop_D, l, q)
                    phi_z += self.stack_strength * alpha_l(l) * beta * (Dch[s][idx] / Dnorm[s])
                qml.RZ(phi=phi_z, wires=q)
            self._exit_echo(axis='Z', layer=l)

            # M_X: L family
            self._enter_echo(axis='X', layer=l)
            for q in range(n):
                phi_x = 0.0
                for s in [1, 2, 4, 8]:
                    beta = self._beta[s]
                    idx = r_idx(self._hop_L, l, q)
                    phi_x += self.stack_strength * alpha_l(l) * beta * (Lch[s][idx] / Lnorm[s])
                qml.RX(phi=phi_x, wires=q)
            self._exit_echo(axis='X', layer=l)

            # M_Y: G family
            self._enter_echo(axis='Y', layer=l)
            for q in range(n):
                phi_y = 0.0
                for s in [1, 2, 4, 8]:
                    beta = self._beta[s]
                    wlen = max(2, d // (2 * s))
                    hop = max(1, wlen // 2)
                    Mtiles = max(1, len(list(range(0, max(1, d - wlen + 1), hop))))
                    m = (q + 5 * l) % Mtiles
                    raw = Gproj[s]["cos"][m] if (q % 2) == 0 else Gproj[s]["sin"][m]
                    val = raw / Gnorm[s][m]
                    phi_y += self.stack_strength * alpha_l(l) * beta * val
                qml.RY(phi=phi_y, wires=q)
            self._exit_echo(axis='Y', layer=l)

        # End of feature_map: no measurements
