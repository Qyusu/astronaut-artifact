import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Dict, Tuple, List


class GivensO3XfmParseQFM(BaseFeatureMap):
    """Givens‑O3 XFM PARSE QFM: Sector Givens Sweep + Staggered s=4 Parity + Two‑Stage cas‑Chirplet Y

    Deterministic, multi-scale, data-dependent feature map that works for any n_qubits.
    Designed for strong performance on n_qubits=10.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers in the (Z+X),(X+Y),(Y+Z) cycle. Defaults to 6.
        phase_scale (float, optional): global scale for sector stack rotations. Defaults to 1.0.
        echo_gain (float, optional): strength multiplier for echoed parity rotations. Defaults to 0.85.
        par_gain8 (float, optional): s=8 parity gain. Defaults to 0.6.
        par_gain4 (float, optional): s=4 microblock gain (sparse). Defaults to 0.22.
        parity_density (float, optional): fraction of wires for s=4 microblock mask (≈ n/5). Defaults to 0.2.
        upload_scale (float, optional): scale for L1-balanced per-layer RY uploads. Defaults to 0.9.
        include_s16 (bool, optional): include s=16 channel in Z/X stacks. Defaults to True.
        seed (int, optional): base seed for deterministic SRHT variants and masks. Defaults to 1337.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 6,
        phase_scale: float = 1.0,
        echo_gain: float = 0.85,
        par_gain8: float = 0.6,
        par_gain4: float = 0.22,
        parity_density: float = 0.2,
        upload_scale: float = 0.9,
        include_s16: bool = True,
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.phase_scale: float = float(phase_scale)
        self.echo_gain: float = float(echo_gain)
        self.par_gain8: float = float(par_gain8)
        self.par_gain4: float = float(par_gain4)
        self.parity_density: float = float(np.clip(parity_density, 0.05, 0.6))
        self.upload_scale: float = float(upload_scale)
        self.include_s16: bool = bool(include_s16)
        self.seed: int = int(seed)

        # Mixers
        rt2 = 1.0 / math.sqrt(2.0)
        self.R_plus: np.ndarray = rt2 * np.array([[1.0, 1.0], [-1.0, 1.0]])
        self.R_minus: np.ndarray = rt2 * np.array([[1.0, -1.0], [1.0, 1.0]])
        self.R_swap: np.ndarray = np.array([[0.0, 1.0], [1.0, 0.0]])

        # Anti-alias weights for half-stride augmentation
        self.rho8: float = 0.30
        self.rho16: float = 0.25

        # Scale coefficients (β) per sector and per s; emphasize mid-scales
        self.beta_Z: Dict[int, float] = {1: 0.25, 2: 0.35, 4: 0.55, 8: 0.65, 16: 0.40}
        self.beta_X: Dict[int, float] = {1: 0.22, 2: 0.35, 4: 0.50, 8: 0.65, 16: 0.40}
        self.beta_Y: Dict[int, float] = {1: 0.20, 2: 0.30, 4: 0.45, 8: 0.70}

        # DCT cache
        self._dct_cache: Dict[Tuple[int, int], np.ndarray] = {}

        # Pre-compute constant Givens angle for XZ rotation: arctan(1/sqrt(2)) ≈ 35.264°
        self.theta_xz_base: float = float(math.atan(1.0 / math.sqrt(2.0)))

    # ------------------------- Core pipeline -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        N: int = int(x.shape[0])
        n: int = int(self.n_qubits)
        assert N > 0, "Input vector must be non-empty"

        for l in range(self.depth):
            # Pre-transforms per family
            x_D = self._srht(x=x, variant=("A" if (l % 2 == 0) else "B"), layer=l, channel_tag=11)
            x_G = self._srht(x=x, variant=("B" if (l % 2 == 0) else "A"), layer=l, channel_tag=22)
            x_amp = self._srht(x=x, variant="A", layer=l, channel_tag=33)
            x_L = self._dct(x=x, kind=(2 if (l % 2 == 0) else 4))

            # Scales
            scales_ZX: List[int] = [1, 2, 4, 8] + ([16] if self.include_s16 else [])
            scales_Y: List[int] = [1, 2, 4, 8]

            # Family-scale tiles with Hann windows + half-stride anti-aliasing
            fam_tiles: Dict[Tuple[str, int], np.ndarray] = {}
            for s in set(scales_ZX + scales_Y):
                fam_tiles[("D", s)] = self._tiles_with_alias(x_D, s)
                fam_tiles[("L", s)] = self._tiles_with_alias(x_L, s)
                fam_tiles[("G", s)] = self._tiles_with_alias(x_G, s)
            # Energy normalization
            for (f, s), vec in list(fam_tiles.items()):
                fam_tiles[(f, s)] = self._norm_rms(vec)

            # Per-wire phase stacks
            phi_Z = np.zeros(n)
            phi_X = np.zeros(n)
            phi_Y = np.zeros(n)
            alpha_l: float = 0.92 ** l  # mild decay

            # Cross-family fusion D-L -> Z/X stacks across scales
            for q in range(n):
                for s in scales_ZX:
                    idx_D = self._map_index(s=s, q=q, l=l, family_tag=101)
                    idx_L = self._map_index(s=s, q=q, l=l, family_tag=202)
                    u = np.array([
                        fam_tiles[("D", s)][idx_D],
                        fam_tiles[("L", s)][idx_L],
                    ])
                    R = self._R_selector(s=s, l=l)
                    zeta = R @ u
                    phi_Z[q] += alpha_l * self.beta_Z.get(s, 0.0) * zeta[0]
                    phi_X[q] += alpha_l * self.beta_X.get(s, 0.0) * zeta[1]

            # Y-sector two-stage cas-chirplet fusion at s=8 + others
            for q in range(n):
                # s in {1,2,4}
                for s in [1, 2, 4]:
                    idx_G = self._map_index(s=s, q=q, l=l, family_tag=303)
                    phi_Y[q] += alpha_l * self.beta_Y.get(s, 0.0) * fam_tiles[("G", s)][idx_G]
                # s=8: two-stage fusion
                z8 = self._y_cas_chirplet_two_stage(x_G=x_G, s=8, q=q, l=l)
                phi_Y[q] += alpha_l * self.beta_Y.get(8, 0.0) * z8

            # Sector Givens sweep (per wire): Ψ = G_YZ(theta1) G_XZ(theta2) Φ
            G = self._givens_O3(l)
            psi_Z = np.zeros(n)
            psi_X = np.zeros(n)
            psi_Y = np.zeros(n)
            for q in range(n):
                vec = np.array([phi_Z[q], phi_X[q], phi_Y[q]])
                out = G @ vec
                psi_Z[q], psi_X[q], psi_Y[q] = out[0], out[1], out[2]

            # L1-balanced RY upload per layer (amplitude channel)
            amp_vals = self._upload_values(x_amp=x_amp, n=n, l=l)
            for q in range(n):
                if amp_vals[q] != 0.0:
                    qml.RY(phi=self.upload_scale * amp_vals[q], wires=q)

            # Rotating parity blocks (two sectors per layer)
            cycle = l % 3  # 0:(Z+X), 1:(X+Y), 2:(Y+Z)

            # Build base parity angles: Z/X share fused s=8; Y uses two-stage s=8
            angZ, angX = self._parity_angles_ZX(fam_tiles=fam_tiles, l=l, n=n)
            angY = self._parity_angles_Y(fam_tiles=fam_tiles, l=l, n=n, x_G=x_G)

            if cycle == 0:  # Z+X
                self._echo_block(sector="Z", angles=angZ, layer=l)
                self._echo_block(sector="X", angles=angX, layer=l)
            elif cycle == 1:  # X+Y
                self._echo_block(sector="X", angles=angX, layer=l)
                self._echo_block(sector="Y", angles=angY, layer=l)
            else:  # Y+Z
                self._echo_block(sector="Y", angles=angY, layer=l)
                self._echo_block(sector="Z", angles=angZ, layer=l)

            # Staggered s=4 parity microblock (sparse) on Z+X layers
            if cycle == 0:
                occurrence = l // 3
                # odd Z+X -> D4→Z, even Z+X -> L4→X
                use_Z = (occurrence % 2 == 1)
                mask = self._blue_noise_mask(l=l, n=n, density=self.parity_density, salt=(17 if use_Z else 29))
                phi_small = np.zeros(n)
                s4_vals = fam_tiles[("D", 4)] if use_Z else fam_tiles[("L", 4)]
                for q in range(n):
                    if not mask[q]:
                        continue
                    idx = self._map_index(s=4, q=q, l=l, family_tag=(404 if use_Z else 505))
                    phi_small[q] = self.par_gain4 * s4_vals[idx]
                self._echo_block(sector=("Z" if use_Z else "X"), angles=phi_small, layer=l + 1000)

            # Axis-twirled stack: apply per-sector rotations using fused phases
            for q in range(n):
                if psi_Z[q] != 0.0:
                    qml.RZ(phi=self.phase_scale * psi_Z[q], wires=q)
                if psi_X[q] != 0.0:
                    qml.RX(phi=self.phase_scale * psi_X[q], wires=q)
                if psi_Y[q] != 0.0:
                    qml.RY(phi=self.phase_scale * psi_Y[q], wires=q)

    # ------------------------- Helpers: math/transforms -------------------------
    def _norm_rms(self, v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
        rms = float(np.sqrt(np.mean(np.square(v)) + eps))
        return v / rms

    def _hann(self, L: int) -> np.ndarray:
        if L <= 1:
            return np.ones(L)
        n = np.arange(L)
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (L - 1)))

    def _tiles_with_alias(self, x: np.ndarray, s: int) -> np.ndarray:
        # Tile projections with Hann window; half-stride aliasing for s in {8,16}
        N = x.shape[0]
        L = int(math.ceil(N / max(1, s)))
        vals = np.zeros(s)
        w = self._hann(L)
        w = w / (np.linalg.norm(w) + 1e-12)
        for i in range(s):
            start = i * L
            end = min(N, (i + 1) * L)
            seg = np.zeros(L)
            seg[: max(0, end - start)] = x[start:end]
            vals[i] = float(np.dot(seg, w))
        if s in (8, 16):
            rho = self.rho8 if s == 8 else self.rho16
            vals_shift = np.zeros(s)
            offset = max(1, L // 2)
            for i in range(s):
                start = i * L + offset
                end = start + L
                seg = np.zeros(L)
                if start < N:
                    seg[: max(0, min(N, end) - start)] = x[start:min(N, end)]
                vals_shift[i] = float(np.dot(seg, w))
            vals = vals + rho * vals_shift
        return vals

    def _srht(self, x: np.ndarray, variant: str, layer: int, channel_tag: int) -> np.ndarray:
        # Subsampled Randomized Hadamard Transform variant (deterministic by seed)
        N = x.shape[0]
        m = 1 << (int(math.ceil(math.log2(max(1, N)))))
        z = np.zeros(m)
        z[:N] = x
        rng = np.random.RandomState(self.seed + 97 * layer + 13 * channel_tag + (1 if variant == "A" else 2))
        signs = rng.choice(np.array([1.0, -1.0]), size=m)
        z = z * signs
        h = 1
        while h < m:
            for i in range(0, m, h * 2):
                for j in range(i, i + h):
                    x0 = z[j]
                    x1 = z[j + h]
                    z[j] = x0 + x1
                    z[j + h] = x0 - x1
            h *= 2
        z = z / math.sqrt(m)
        perm = rng.permutation(m)
        z = z[perm][:N]
        return z

    def _dct(self, x: np.ndarray, kind: int = 2) -> np.ndarray:
        # Orthonormal DCT-II or DCT-IV via cached explicit matrix
        N = x.shape[0]
        key = (N, kind)
        if key not in self._dct_cache:
            n = np.arange(N)
            k = np.arange(N).reshape(-1, 1)
            if kind == 2:
                mat = np.cos(np.pi * (n + 0.5) * k / N)
                mat[0, :] = mat[0, :] * (1.0 / math.sqrt(2.0))
                mat = math.sqrt(2.0 / N) * mat
            else:
                mat = np.cos(np.pi * (n + 0.5) * (k + 0.5) / N)
                mat = math.sqrt(2.0 / N) * mat
            self._dct_cache[key] = mat
        return self._dct_cache[key] @ x

    # ------------------------- Helpers: mapping and mixers -------------------------
    def _R_selector(self, s: int, l: int) -> np.ndarray:
        # cycle among R_plus, R_minus, swap by kappa_s(l) = (a_s*s + b_s*l + c_s) % 3
        a_s = 2
        b_s = 1
        c_s = 1
        k = (a_s * s + b_s * l + c_s) % 3
        return self.R_plus if k == 0 else (self.R_minus if k == 1 else self.R_swap)

    def _golden_hop(self, size: int) -> int:
        if size <= 1:
            return 1
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        hop = max(1, int(round(size / phi)))
        while math.gcd(hop, size) != 1:
            hop = (hop + 1) % size
            if hop == 0:
                hop = 1
        return hop

    def _map_index(self, s: int, q: int, l: int, family_tag: int) -> int:
        T = max(1, s)
        hop = self._golden_hop(T)
        start = (3 * l + 11 * family_tag + 5) % T
        return (start + q * hop) % T

    def _coprime_list(self, n: int) -> List[int]:
        vals = [k for k in range(2, max(2, n)) if math.gcd(k, n) == 1]
        return vals if vals else [1]

    # ------------------------- Givens O3 sweep -------------------------
    def _givens_angles(self, l: int) -> Tuple[float, float]:
        # (theta1, theta2) in {(+pi/4, +base), (-pi/4, +base), (+pi/4, -base)} cycling by layer
        base = self.theta_xz_base
        if l % 3 == 0:
            return (math.pi / 4.0, base)
        if l % 3 == 1:
            return (-math.pi / 4.0, base)
        return (math.pi / 4.0, -base)

    def _givens_O3(self, l: int) -> np.ndarray:
        # Build 3x3 rotation that applies G_YZ(theta1) * G_XZ(theta2) on vector [Z, X, Y]
        th1, th2 = self._givens_angles(l)
        # XZ rotation: indices (0:Z, 1:X)
        RXZ = np.eye(3)
        c2, s2 = math.cos(th2), math.sin(th2)
        RXZ[0, 0] = c2
        RXZ[0, 1] = -s2
        RXZ[1, 0] = s2
        RXZ[1, 1] = c2
        # YZ rotation: indices (0:Z, 2:Y)
        RYZ = np.eye(3)
        c1, s1 = math.cos(th1), math.sin(th1)
        RYZ[0, 0] = c1
        RYZ[0, 2] = -s1
        RYZ[2, 0] = s1
        RYZ[2, 2] = c1
        return RYZ @ RXZ

    # ------------------------- Y: two-stage cas-chirplet fusion -------------------------
    def _y_cas_chirplet_two_stage(self, x_G: np.ndarray, s: int, q: int, l: int) -> float:
        if s != 8:
            raise ValueError("two-stage cas-chirplet is defined for s=8 only")
        N = x_G.shape[0]
        T = 8
        L = int(math.ceil(N / T))
        # choose tiles m and m' = m + Delta (Delta coprime with T)
        m = self._map_index(s=T, q=q, l=l, family_tag=707)
        deltas = [k for k in range(1, T) if math.gcd(k, T) == 1]
        Delta = deltas[(2 * l + 1) % len(deltas)] if deltas else 1
        mp = (m + Delta) % T
        w = self._hann(L)
        w = w / (np.linalg.norm(w) + 1e-12)

        def proj_cs(tile_idx: int) -> Tuple[float, float]:
            start = tile_idx * L
            end = min(N, (tile_idx + 1) * L)
            seg = np.zeros(L)
            seg[: max(0, end - start)] = x_G[start:end]
            n = np.arange(L)
            c = np.cos(2.0 * np.pi * (n + 0.5) / max(2, L))
            s_ = np.sin(2.0 * np.pi * (n + 0.5) / max(2, L))
            c = c / (np.linalg.norm(c) + 1e-12)
            s_ = s_ / (np.linalg.norm(s_) + 1e-12)
            c_proj = float(np.dot(seg * w, c))
            s_proj = float(np.dot(seg * w, s_))
            # energy normalize per tile
            norm = math.sqrt(c_proj * c_proj + s_proj * s_proj + 1e-12)
            return c_proj / norm, s_proj / norm

        c1, s1 = proj_cs(m)
        c2, s2 = proj_cs(mp)

        # Synchronize cos/sin mixer with R_8(l)
        Q = self._R_selector(s=8, l=l)
        v1 = Q @ np.array([c1, s1])
        v2 = Q @ np.array([c2, s2])
        # Tile mix synchronized with R_8(l)
        RY = self._R_selector(s=8, l=l)
        fused = RY @ np.array([v1[0], v2[0]])  # use first mixed component from each tile
        return float(fused[0])

    # ------------------------- Parity angles and echoes -------------------------
    def _parity_angles_ZX(self, fam_tiles: Dict[Tuple[str, int], np.ndarray], l: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
        # Base from s in {1,2,4}: D→Z, L→X; s=8 from fused D8/L8 with R_8(l)
        angZ = np.zeros(n)
        angX = np.zeros(n)
        for q in range(n):
            # s=1,2,4
            for s in [1, 2, 4]:
                idxD = self._map_index(s=s, q=q, l=l, family_tag=818)
                idxL = self._map_index(s=s, q=q, l=l, family_tag=919)
                angZ[q] += 0.35 * fam_tiles[("D", s)][idxD]
                angX[q] += 0.35 * fam_tiles[("L", s)][idxL]
            # s=8 fused
            idxD8 = self._map_index(s=8, q=q, l=l, family_tag=808)
            idxL8 = self._map_index(s=8, q=q, l=l, family_tag=909)
            u = np.array([fam_tiles[("D", 8)][idxD8], fam_tiles[("L", 8)][idxL8]])
            R8 = self._R_selector(s=8, l=l)
            zeta = R8 @ u
            angZ[q] += self.par_gain8 * zeta[0]
            angX[q] += self.par_gain8 * zeta[1]
        # Apply echo_gain
        return self.echo_gain * angZ, self.echo_gain * angX

    def _parity_angles_Y(self, fam_tiles: Dict[Tuple[str, int], np.ndarray], l: int, n: int, x_G: np.ndarray) -> np.ndarray:
        angY = np.zeros(n)
        for q in range(n):
            acc = 0.0
            for s in [1, 2, 4]:
                idx = self._map_index(s=s, q=q, l=l, family_tag=1001)
                acc += 0.32 * fam_tiles[("G", s)][idx]
            val8 = self._y_cas_chirplet_two_stage(x_G=x_G, s=8, q=q, l=l)
            acc += self.par_gain8 * val8
            angY[q] = self.echo_gain * acc
        return angY

    def _sector_sigma(self, n: int, l: int, sector_key: int) -> int:
        # choose a coprime chord per sector per (echo) layer
        cop = self._coprime_list(n)
        idx = (7 * l + 3 * sector_key + self.seed) % len(cop)
        return cop[idx]

    def _apply_EZ(self, sigma: int) -> None:
        # CZ pattern with chords 1,2,sigma; unique pairs only
        n = self.n_qubits
        seen = set()
        chords = [1, 2, max(1, sigma % max(1, n))]
        for q in range(n):
            for d in chords:
                if n <= 1:
                    continue
                t = (q + d) % n
                a, b = (q, t) if q < t else (t, q)
                key = (a, b)
                if a != b and key not in seen:
                    seen.add(key)
                    qml.CZ(wires=[a, b])

    def _echo_block(self, sector: str, angles: np.ndarray, layer: int) -> None:
        # E_alpha [prod_q R_alpha(phi_q)] E_alpha with basis twirls on odd wires for X/Y
        n = self.n_qubits
        key = 1 if sector == "Z" else (2 if sector == "X" else 3)
        sigma = self._sector_sigma(n=n, l=layer, sector_key=key)

        if sector == "Z":
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                if angles[q] != 0.0:
                    qml.RZ(phi=angles[q], wires=q)
            self._apply_EZ(sigma=sigma)
            return

        odd_wires = [q for q in range(n) if (q % 2 == 1)]

        if sector == "X":
            for q in odd_wires:
                qml.Hadamard(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                if angles[q] != 0.0:
                    qml.RX(phi=angles[q], wires=q)
            self._apply_EZ(sigma=sigma)
            for q in odd_wires:
                qml.Hadamard(wires=q)
            return

        if sector == "Y":
            def _pre(w: int) -> None:
                qml.S(wires=w)
                qml.Hadamard(wires=w)

            def _post(w: int) -> None:
                qml.adjoint(qml.Hadamard)(wires=w)
                qml.adjoint(qml.S)(wires=w)

            for q in odd_wires:
                _pre(q)
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                if angles[q] != 0.0:
                    qml.RY(phi=angles[q], wires=q)
            self._apply_EZ(sigma=sigma)
            for q in odd_wires:
                _post(q)
            return

    def _blue_noise_mask(self, l: int, n: int, density: float, salt: int = 0) -> List[bool]:
        m = max(1, int(round(density * n)))
        mask = [False] * n
        hop = self._golden_hop(max(1, n))
        start = (7 * l + 5 * self.seed + 3 + salt) % max(1, n)
        idx = start
        for _ in range(m):
            mask[idx] = True
            idx = (idx + hop) % max(1, n)
        return mask

    def _upload_values(self, x_amp: np.ndarray, n: int, l: int) -> np.ndarray:
        # L1-balanced mapping for RY uploads
        N = x_amp.shape[0]
        vals = np.zeros(n)
        denom = float(np.sum(np.abs(x_amp)) + 1e-9)
        T = max(1, min(N, 97))
        for q in range(n):
            idx = (self._map_index(s=T, q=q, l=l, family_tag=606)) % N
            vals[q] = x_amp[idx] / denom * N
        return vals

