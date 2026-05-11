import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Dict, Tuple, List


class TriSectorO3ParseQFM(BaseFeatureMap):
    """TriSector-O3 PARSE QFM: Per-Wire 3×3 Sector Fusion + Alternating s=4 Parity + cas‑Chirplet Y

    Deterministic, data-dependent feature map with multi-scale linear preprocessing
    and structured entangling echoes. Works for any number of qubits (n_qubits >= 2 recommended).

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers in the (Z+X),(X+Y),(Y+Z) cycle. Defaults to 6.
        phase_scale (float, optional): global phase scale for sector stack rotations. Defaults to 1.0.
        echo_gain (float, optional): strength multiplier for echoed parity rotations. Defaults to 0.85.
        par_gain8 (float, optional): s=8 parity gain. Defaults to 0.6.
        par_gain4 (float, optional): s=4 microblock gain (sparse). Defaults to 0.25.
        parity_density (float, optional): fraction of wires for s=4 microblock mask (≈ n/5). Defaults to 0.2.
        upload_scale (float, optional): scale for L1-balanced initial RY uploads per layer. Defaults to 0.9.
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
        par_gain4: float = 0.25,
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

        # Fixed constants and mixers
        rt2 = 1.0 / math.sqrt(2.0)
        self.O3_list: List[np.ndarray] = [
            np.array([[rt2, rt2, 0.0], [rt2, -rt2, 0.0], [0.0, 0.0, 1.0]]),
            np.array([[rt2, 0.0, rt2], [0.0, 1.0, 0.0], [rt2, 0.0, -rt2]]),
            np.array([[1.0, 0.0, 0.0], [0.0, rt2, rt2], [0.0, rt2, -rt2]]),
        ]
        self.p1: int = 2
        self.p0: int = 1

        self.R_plus: np.ndarray = rt2 * np.array([[1.0, 1.0], [-1.0, 1.0]])
        self.R_minus: np.ndarray = rt2 * np.array([[1.0, -1.0], [1.0, 1.0]])
        self.R_swap: np.ndarray = np.array([[0.0, 1.0], [1.0, 0.0]])
        self.Q_cas: np.ndarray = rt2 * np.array([[1.0, 1.0], [-1.0, 1.0]])

        # Anti-alias weights for half-stride augmentation
        self.rho8: float = 0.3
        self.rho16: float = 0.25

        # Scale coefficients (β) per sector and per s; emphasize mid-scales
        self.beta_Z: Dict[int, float] = {1: 0.25, 2: 0.35, 4: 0.55, 8: 0.65, 16: 0.40}
        self.beta_X: Dict[int, float] = {1: 0.20, 2: 0.35, 4: 0.50, 8: 0.65, 16: 0.40}
        self.beta_Y: Dict[int, float] = {1: 0.20, 2: 0.30, 4: 0.45, 8: 0.70}

        # DCT cache
        self._dct_cache: Dict[Tuple[int, int], np.ndarray] = {}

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

        # main 3-cycle over layers
        for l in range(self.depth):
            # Pre-transforms per family
            x_D = self._srht(x=x, variant=("A" if (l % 2 == 0) else "B"), layer=l, channel_tag=11)
            x_G = self._srht(x=x, variant=("B" if (l % 2 == 0) else "A"), layer=l, channel_tag=22)
            x_amp = self._srht(x=x, variant="A", layer=l, channel_tag=33)
            x_L = self._dct(x=x, kind=(2 if (l % 2 == 0) else 4))

            # Scales and tiles
            scales_ZX: List[int] = [1, 2, 4, 8] + ([16] if self.include_s16 else [])
            scales_Y: List[int] = [1, 2, 4, 8]

            # Build family+scale tile values with Hann windows and anti-aliasing for s in {8,16}
            fam_tiles: Dict[Tuple[str, int], np.ndarray] = {}
            for s in set(scales_ZX + scales_Y):
                fam_tiles[("D", s)] = self._tiles_with_alias(x_D, s)
                fam_tiles[("L", s)] = self._tiles_with_alias(x_L, s)
                fam_tiles[("G", s)] = self._tiles_with_alias(x_G, s)

            # Energy normalization (RMS) per family-scale
            for (f, s), vec in list(fam_tiles.items()):
                fam_tiles[(f, s)] = self._norm_rms(vec)

            # Per-wire phase stacks for Z, X, Y
            phi_Z = np.zeros(n)
            phi_X = np.zeros(n)
            phi_Y = np.zeros(n)

            alpha_l: float = 0.92 ** l  # mild per-layer decay

            # Cross-family fusion D-L -> Z/X stacks
            for q in range(n):
                for s in scales_ZX:
                    # maps for D and L indices (golden hop with layer-dependent drift)
                    idx_D = self._map_index(s=s, q=q, l=l, family_tag=101)
                    idx_L = self._map_index(s=s, q=q, l=l, family_tag=202)
                    u = np.array([
                        fam_tiles[("D", s)][idx_D],
                        fam_tiles[("L", s)][idx_L],
                    ])
                    R = self._R_selector(s=s, l=l)
                    zeta = R @ u
                    betaZ = self.beta_Z.get(s, 0.0)
                    betaX = self.beta_X.get(s, 0.0)
                    phi_Z[q] += alpha_l * betaZ * zeta[0]
                    phi_X[q] += alpha_l * betaX * zeta[1]

            # Y-sector cas-chirplet fusion at s=8 and regular for others
            for q in range(n):
                # s != 8
                for s in [1, 2, 4]:
                    idx_G = self._map_index(s=s, q=q, l=l, family_tag=303)
                    betaY = self.beta_Y.get(s, 0.0)
                    phi_Y[q] += alpha_l * betaY * fam_tiles[("G", s)][idx_G]
                # s=8 cas-chirplet
                zeta_G8 = self._y_cas_chirplet(
                    x_G=x_G,
                    s=8,
                    q=q,
                    l=l,
                    fam_tiles=fam_tiles,
                )
                phi_Y[q] += alpha_l * self.beta_Y.get(8, 0.0) * zeta_G8

            # Per-wire 3x3 sector fusion (O3)
            O3 = self._O3(l)
            psi_Z = np.zeros(n)
            psi_X = np.zeros(n)
            psi_Y = np.zeros(n)
            for q in range(n):
                vec = np.array([phi_Z[q], phi_X[q], phi_Y[q]])
                out = O3 @ vec
                psi_Z[q], psi_X[q], psi_Y[q] = out[0], out[1], out[2]

            # L1-balanced RY upload per layer (amplitude channel)
            amp_vals = self._upload_values(x_amp=x_amp, n=n, l=l)
            for q in range(n):
                if abs(amp_vals[q]) > 0.0:
                    qml.RY(phi=self.upload_scale * amp_vals[q], wires=q)

            # Rotating parity microblocks with blue-noise masks
            # Cycle: 0 -> (Z+X), 1 -> (X+Y), 2 -> (Y+Z)
            cycle = l % 3
            active_sectors: List[str] = ["Z", "X"] if cycle == 0 else (["X", "Y"] if cycle == 1 else ["Y", "Z"])

            # Base parity angles from s in {1,2,4} + s=8 echoed with coprime chord
            # D→Z, L→X, G→Y
            if "Z" in active_sectors:
                phi_par_Z = self._parity_angles_from_family(fam_tiles, family="D", l=l, n=n)
                self._echo_block(sector="Z", angles=phi_par_Z, layer=l)
            if "X" in active_sectors:
                phi_par_X = self._parity_angles_from_family(fam_tiles, family="L", l=l, n=n)
                self._echo_block(sector="X", angles=phi_par_X, layer=l)
            if "Y" in active_sectors:
                phi_par_Y = self._parity_angles_from_family(fam_tiles, family="G", l=l, n=n, use_cas_for_8=True, x_G=x_G)
                self._echo_block(sector="Y", angles=phi_par_Y, layer=l)

            # Add alternating mid-scale s=4 parity microblock on (Z+X) layers
            if cycle == 0:
                mask = self._blue_noise_mask(l=l, n=n, density=self.parity_density)
                use_Z = ((l // 3) % 2 == 0)
                s4_vals = fam_tiles[("D", 4)] if use_Z else fam_tiles[("L", 4)]
                phi_small = np.zeros(n)
                for q in range(n):
                    idx = self._map_index(s=4, q=q, l=l, family_tag=(404 if use_Z else 505))
                    phi_small[q] = self.par_gain4 * s4_vals[idx]
                    if not mask[q]:
                        phi_small[q] = 0.0
                self._echo_block(sector=("Z" if use_Z else "X"), angles=phi_small, layer=l + 1000)

            # Axis-twirled stack: apply rotations per sector using fused phases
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
        # tile-mean with Hann window; anti-alias half-stride for s in {8,16}
        N = x.shape[0]
        L = int(math.ceil(N / s))
        vals = np.zeros(s)
        w = self._hann(L)
        w = w / (np.linalg.norm(w) + 1e-12)
        for i in range(s):
            start = i * L
            end = min(N, (i + 1) * L)
            seg = np.zeros(L)
            seg[: max(0, end - start)] = x[start:end]
            vals[i] = float(np.dot(seg, w))
        # half-stride alias addition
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
        # pad to next power of two
        m = 1 << (int(math.ceil(math.log2(max(1, N)))))
        z = np.zeros(m)
        z[:N] = x
        # random sign flips D
        rng = np.random.RandomState(self.seed + 97 * layer + 13 * channel_tag + (1 if variant == "A" else 2))
        signs = rng.choice(np.array([1.0, -1.0]), size=m)
        z = z * signs
        # FWHT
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
        # random permutation P and subsample back to N (deterministic)
        perm = rng.permutation(m)
        z = z[perm][:N]
        return z

    def _dct(self, x: np.ndarray, kind: int = 2) -> np.ndarray:
        # Orthonormal DCT-II or DCT-IV implemented via explicit matrix (cached)
        N = x.shape[0]
        key = (N, kind)
        if key not in self._dct_cache:
            n = np.arange(N)
            k = np.arange(N).reshape(-1, 1)
            if kind == 2:
                mat = np.cos(np.pi * (n + 0.5) * k / N)
                mat[0, :] = mat[0, :] * (1.0 / math.sqrt(2.0))
                mat = math.sqrt(2.0 / N) * mat
            else:  # kind == 4
                mat = np.cos(np.pi * (n + 0.5) * (k + 0.5) / N)
                mat = math.sqrt(2.0 / N) * mat
            self._dct_cache[key] = mat
        return self._dct_cache[key] @ x

    # ------------------------- Helpers: mapping and mixers -------------------------
    def _O3(self, l: int) -> np.ndarray:
        idx = (self.p1 * l + self.p0) % 3
        return self.O3_list[idx]

    def _R_selector(self, s: int, l: int) -> np.ndarray:
        # cycle among R_plus, R_minus, swap by kappa_s(l) = (a_s*s + b_s*l + c_s) % 3
        a_s = 2
        b_s = 1
        c_s = 1
        k = (a_s * s + b_s * l + c_s) % 3
        return self.R_plus if k == 0 else (self.R_minus if k == 1 else self.R_swap)

    def _coprime_list(self, n: int) -> List[int]:
        vals = [k for k in range(2, max(2, n)) if math.gcd(k, n) == 1]
        return vals if vals else [1]

    def _sector_sigma(self, n: int, l: int, sector_key: int) -> int:
        # choose a single coprime chord per sector per layer
        cop = self._coprime_list(n)
        idx = (7 * l + 3 * sector_key + self.seed) % len(cop)
        return cop[idx]

    def _golden_hop(self, size: int) -> int:
        # choose a hop coprime to size using golden ratio heuristic
        if size <= 1:
            return 1
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        hop = max(1, int(round(size / phi)))
        # ensure coprime
        while math.gcd(hop, size) != 1:
            hop = (hop + 1) % size
            if hop == 0:
                hop = 1
        return hop

    def _map_index(self, s: int, q: int, l: int, family_tag: int) -> int:
        # golden-hop mapping with drifting starts
        T = max(1, s)
        hop = self._golden_hop(T)
        start = (3 * l + 11 * family_tag + 5) % T
        return (start + q * hop) % T

    def _upload_values(self, x_amp: np.ndarray, n: int, l: int) -> np.ndarray:
        # L1-balanced mapping for RY uploads
        N = x_amp.shape[0]
        vals = np.zeros(n)
        denom = float(np.sum(np.abs(x_amp)) + 1e-9)
        for q in range(n):
            # use SRHT order via map_index on s=N tiles notionally
            idx = (self._map_index(s=max(1, min(N, 97)), q=q, l=l, family_tag=606)) % N
            vals[q] = x_amp[idx] / denom * N  # L1 balance
        return vals

    # ------------------------- Helpers: Y cas-chirplet -------------------------
    def _y_cas_chirplet(
        self,
        x_G: np.ndarray,
        s: int,
        q: int,
        l: int,
        fam_tiles: Dict[Tuple[str, int], np.ndarray],
    ) -> float:
        # s=8 cas-chirplet fusion: mix cos/sin per tile, then mix across paired tiles
        if s != 8:
            idx_G = self._map_index(s=s, q=q, l=l, family_tag=303)
            return float(fam_tiles[("G", s)][idx_G])

        N = x_G.shape[0]
        T = s  # number of tiles
        L = int(math.ceil(N / T))
        # choose base tile m via golden mapping
        m = self._map_index(s=T, q=q, l=l, family_tag=707)
        # choose delta coprime to T
        deltas = [k for k in range(1, T) if math.gcd(k, T) == 1]
        delta = deltas[(2 * l + 1) % len(deltas)] if deltas else 1
        mp = (m + delta) % T
        # window
        w = self._hann(L)
        w = w / (np.linalg.norm(w) + 1e-12)

        def proj_cs(tile_idx: int) -> Tuple[float, float]:
            start = tile_idx * L
            end = min(N, (tile_idx + 1) * L)
            seg = np.zeros(L)
            seg[: max(0, end - start)] = x_G[start:end]
            n = np.arange(L)
            # one-cycle cos/sin within tile domain (DC-preserving via Hann)
            c = np.cos(2.0 * np.pi * (n + 0.5) / max(2, L))
            s_ = np.sin(2.0 * np.pi * (n + 0.5) / max(2, L))
            c = c / (np.linalg.norm(c) + 1e-12)
            s_ = s_ / (np.linalg.norm(s_) + 1e-12)
            c_proj = float(np.dot(seg * w, c))
            s_proj = float(np.dot(seg * w, s_))
            # energy normalize per tile
            norm = math.sqrt((c_proj * c_proj + s_proj * s_proj) + 1e-12)
            return c_proj / norm, s_proj / norm

        c1, s1 = proj_cs(m)
        c2, s2 = proj_cs(mp)
        # cas/anti-cas mix within tiles (Q)
        v1 = self.Q_cas @ np.array([c1, s1])
        v2 = self.Q_cas @ np.array([c2, s2])
        # mix across tiles with R selector
        RY = self._R_selector(s=8, l=l)
        fused = RY @ np.array([v1[0], v2[0]])  # use cas components
        # return single fused channel
        return float(fused[0])

    # ------------------------- Helpers: parity angles and echoes -------------------------
    def _parity_angles_from_family(
        self,
        fam_tiles: Dict[Tuple[str, int], np.ndarray],
        family: str,
        l: int,
        n: int,
        use_cas_for_8: bool = False,
        x_G: np.ndarray = None,
    ) -> np.ndarray:
        # Angles from s in {1,2,4} and s=8 with specialized fusion for G family if requested
        angles = np.zeros(n)
        for q in range(n):
            acc = 0.0
            # s=1,2,4 linear angles
            for s in [1, 2, 4]:
                idx = self._map_index(s=s, q=q, l=l, family_tag=(808 + ord(family[0])))
                val = fam_tiles[(family, s)][idx]
                acc += 0.35 * val
            # s=8
            if family == "G" and use_cas_for_8 and x_G is not None:
                val8 = self._y_cas_chirplet(x_G=x_G, s=8, q=q, l=l, fam_tiles=fam_tiles)
            else:
                idx8 = self._map_index(s=8, q=q, l=l, family_tag=(909 + ord(family[0])))
                val8 = fam_tiles[(family, 8)][idx8]
            acc += self.par_gain8 * val8
            angles[q] = self.echo_gain * acc
        return angles

    def _apply_EZ(self, sigma: int) -> None:
        # CZ pattern with chords 1,2,sigma; ensure unique unordered pairs
        n = self.n_qubits
        seen = set()
        chords = [1, 2, max(1, sigma % n)]
        for q in range(n):
            for d in chords:
                t = (q + d) % n
                a, b = (q, t) if q < t else (t, q)
                key = (a, b)
                if a != b and key not in seen:
                    seen.add(key)
                    qml.CZ(wires=[a, b])

    def _echo_block(self, sector: str, angles: np.ndarray, layer: int) -> None:
        # E_alpha [prod_q R_alpha(phi_q)] E_alpha with axis-specific basis twirls on odd wires
        n = self.n_qubits
        # choose coprime chord per sector
        key = 1 if sector == "Z" else (2 if sector == "X" else 3)
        sigma = self._sector_sigma(n=n, l=layer, sector_key=key)

        if sector == "Z":
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                if angles[q] != 0.0:
                    qml.RZ(phi=angles[q], wires=q)
            self._apply_EZ(sigma=sigma)
            return

        # prepare basis toggles on odd wires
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
            def _pre(w):
                qml.S(wires=w)
                qml.Hadamard(wires=w)

            def _post(w):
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

    def _blue_noise_mask(self, l: int, n: int, density: float) -> List[bool]:
        m = max(1, int(round(density * n)))
        mask = [False] * n
        hop = self._golden_hop(n)
        start = (7 * l + 5 * self.seed + 3) % n
        idx = start
        for _ in range(m):
            mask[idx] = True
            idx = (idx + hop) % n
        return mask

