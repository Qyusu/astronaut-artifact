import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict


class Givens_LAT_XScale_KCover_PARSE_QFM(BaseFeatureMap):
    """Givens-LAT XScale KCover PARSE-QFM feature map.

    Deterministic, parameter-free feature map implementing:
    - Family-split orthogonal pre-transforms (SRHT variants and DCT-II/IV)
    - Cross-family 2x2 D–L mixers per scale and layer
    - Sector-specific cross-scale fusion (3x3 orthogonal mixers)
    - Per-wire Givens sector sweep (two rotations across sector axes)
    - Exact-cover, chord-aware s=8 parity masks (K=2 per 3-layer cycle)
    - CZ-uniform echoes with a coprime chord per sector/layer
    - L1-balanced RY amplitude upload

    Works for any number of qubits; defaults tuned for n_qubits≈10.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        lambda_phase: float = 1.05,
        lambda_echo_z: float = 0.50,
        lambda_echo_x: float = 0.50,
        lambda_echo_y: float = 0.50,
        lambda_amp: float = 0.90,
        lambda_parity8: float = 0.50,
        lambda_parity4: float = 0.22,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            n_layers (int, optional): circuit depth and K-cover cycle length. Defaults to 3.
            lambda_phase (float, optional): global scale for sector stack phases. Defaults to 1.05.
            lambda_echo_z (float, optional): scale for Z-echo rotations. Defaults to 0.50.
            lambda_echo_x (float, optional): scale for X-echo rotations. Defaults to 0.50.
            lambda_echo_y (float, optional): scale for Y-echo rotations. Defaults to 0.50.
            lambda_amp (float, optional): scale for amplitude upload RY. Defaults to 0.90.
            lambda_parity8 (float, optional): scale for s=8 PauliRot parity blocks. Defaults to 0.50.
            lambda_parity4 (float, optional): scale for thin s=4 parity block. Defaults to 0.22.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.lambda_phase: float = float(lambda_phase)
        self.lambda_echo: Dict[str, float] = {
            "Z": float(lambda_echo_z),
            "X": float(lambda_echo_x),
            "Y": float(lambda_echo_y),
        }
        self.lambda_amp: float = float(lambda_amp)
        self.lambda_parity8: float = float(lambda_parity8)
        self.lambda_parity4: float = float(lambda_parity4)

        # Design constants
        self.input_dim: int = 80
        self.scales: Tuple[int, int, int] = (2, 4, 8)

        # Mixer schedules per scale: kappa_s(l)=(a_s*s+b_s*l+c_s) mod 3 -> {R+,R-,swap}
        self.scale_sched_params: Dict[int, Tuple[int, int, int]] = {
            2: (1, 1, 0),
            4: (1, 2, 1),
            8: (2, 1, 2),
        }

        # Energy balancing per sector/scale
        self.beta_sector: Dict[str, Dict[int, float]] = {
            "Z": {2: 1.0, 4: 0.9, 8: 0.8},
            "X": {2: 1.0, 4: 0.95, 8: 0.85},
            "Y": {2: 1.0, 4: 0.95, 8: 0.9},
        }

        # Half-stride anti-aliasing for long strides
        self.rho_halfstride: Dict[int, float] = {2: 0.0, 4: 0.0, 8: 0.30}

        # Precompute orthonormal DCT-II and DCT-IV (80x80)
        self.C2 = self._make_dct2_matrix(self.input_dim)
        self.C4 = self._make_dct4_matrix(self.input_dim)

        # 2x2 mixers per scale
        self.R_plus = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]])
        self.R_minus = (1.0 / np.sqrt(2.0)) * np.array([[1.0, -1.0], [1.0, 1.0]])
        self.R_swap = np.array([[0.0, 1.0], [1.0, 0.0]])

        # Sector-specific cross-scale mixers O_scale^{sector} (orthogonal 3x3)
        s2 = 1.0 / np.sqrt(2.0)
        s3 = 1.0 / np.sqrt(3.0)
        # Z favors low+mid
        self.OZ = np.array([[s2, s2, 0.0], [0.0, 0.0, 1.0], [s2, -s2, 0.0]])
        # X favors mid+high
        self.OX = np.array([[0.0, s2, s2], [1.0, 0.0, 0.0], [0.0, s2, -s2]])
        # Y balanced
        self.OY = np.array([[s3, s3, s3], [s2, -s2, 0.0], [1.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0), -2.0 / np.sqrt(6.0)]])

        # Givens sector sweep angles set {±pi/4, ±atan(1/sqrt(2))}
        self._theta_set = np.array([
            +np.pi / 4.0,
            -np.pi / 4.0,
            +np.arctan(1.0 / np.sqrt(2.0)),
            -np.arctan(1.0 / np.sqrt(2.0)),
        ])
        self._T = 4
        # Index maps kappa_i(q,l)=(a_i q + b_i l + c_i) mod T
        self.kappa1_params = (2, 1, 0)  # for G_YZ
        self.kappa2_params = (3, 1, 1)  # for G_XZ

        # Small constants
        self._eps = 1e-9
        self._blue_noise_step_default = 5

    # ---------------------- Classical helper transforms ---------------------
    def _next_pow2(self, m: int) -> int:
        p = 1
        while p < m:
            p <<= 1
        return p

    def _hadamard_inplace(self, v: np.ndarray) -> None:
        # In-place FWHT on length power-of-two, normalized
        n = v.shape[0]
        h = 1
        while h < n:
            for i in range(0, n, h * 2):
                for j in range(i, i + h):
                    x = v[j]
                    y = v[j + h]
                    v[j] = x + y
                    v[j + h] = x - y
            h *= 2
        v *= (1.0 / np.sqrt(n))

    def _srht(self, x: np.ndarray, layer: int, variant: int) -> np.ndarray:
        # Deterministic SRHT-like transform to 80 dims
        m = self.input_dim
        P = self._next_pow2(m)
        v = np.zeros(P, dtype=float)
        v[:m] = x
        # Deterministic sign pattern via sinusoid
        alpha = 0.61803398875 if variant == 0 else 0.36602540378
        idx = np.arange(P)
        signs = np.sign(np.sin(2.0 * np.pi * alpha * (idx + 1 + 7 * layer)))
        signs[signs == 0] = 1.0
        v *= signs
        # Hadamard
        self._hadamard_inplace(v)
        # Roll and deterministic subsample
        shift = (13 * variant + 7 * layer) % P
        v = np.roll(v, shift)
        step = max(1, P // m)
        take = (np.arange(m) * step) % P
        return v[take]

    def _make_dct2_matrix(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        C = np.cos(np.pi * (n + 0.5) * k / N)
        C *= np.sqrt(2.0 / N)
        C[0, :] *= 1.0 / np.sqrt(2.0)
        return C

    def _make_dct4_matrix(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        C = np.cos(np.pi * (n + 0.5) * (k + 0.5) / N)
        C *= np.sqrt(2.0 / N)
        return C

    def _transform_family(self, x: np.ndarray, family: str, layer: int) -> np.ndarray:
        # Families: D,G,amp -> SRHT variants; L -> alternating DCT-II/DCT-IV
        if family in ("D", "G", "amp"):
            variant = 0 if family == "D" else 1
            return self._srht(x=x, layer=layer, variant=variant)
        if family == "L":
            return self.C2 @ x if (layer % 2 == 0) else self.C4 @ x
        return x.copy()

    def _idx_map(self, m: int, q: int, s: int, l: int, skew: int) -> int:
        # Scale-aware index with co-prime style hops
        a = 3 * s + 1
        b = 5 * s + 1
        c = 7
        return (a * q + b * l + c * s + skew) % m

    def _halfstride_alias(self, vec: np.ndarray, s: int, base_idx: int) -> float:
        rho = self.rho_halfstride.get(s, 0.0)
        if rho == 0.0:
            return 0.0
        hop = max(1, s // 2)
        return rho * vec[(base_idx + hop) % vec.shape[0]]

    def _select_R(self, s: int, l: int) -> np.ndarray:
        a_s, b_s, c_s = self.scale_sched_params.get(s, (1, 1, 0))
        t = (a_s * s + b_s * l + c_s) % 3
        return self.R_plus if t == 0 else (self.R_minus if t == 1 else self.R_swap)

    def _givens(self, v: np.ndarray, i: int, j: int, theta: float) -> np.ndarray:
        # Apply Givens rotation in the (i,j) plane: [c s; -s c]
        c = np.cos(theta)
        s = np.sin(theta)
        out = v.copy()
        vi, vj = v[i], v[j]
        out[i] = c * vi + s * vj
        out[j] = -s * vi + c * vj
        return out

    # ---------------------- Echo and parity helpers -------------------------
    def _coprime_hop(self, n: int, pref: int) -> int:
        if n <= 2:
            return 1
        for delta in range(0, n):
            for cand in (pref - delta, pref + delta):
                if cand <= 1 or cand >= n:
                    continue
                if np.gcd(cand, n) == 1:
                    return cand
        return 1

    def _apply_EZ(self, sigma: int) -> None:
        # Unique CZ pairs for (q,q+1),(q,q+2),(q,q+sigma)
        n = self.n_qubits
        pairs = set()
        for q in range(n):
            for d in (1, 2, sigma % n):
                tgt = (q + d) % n
                a, b = (q, tgt) if q < tgt else (tgt, q)
                if a != b:
                    pairs.add((a, b))
        for a, b in sorted(pairs):
            qml.CZ(wires=[a, b])

    def _apply_echo(self, alpha: str, phis: np.ndarray, l: int) -> None:
        # CZ-uniform echo sandwich with coprime long chord; rotate on axis alpha
        n = self.n_qubits
        base = {"Z": 3, "X": 5, "Y": 7}[alpha]
        sigma = self._coprime_hop(n=n, pref=base + l)
        self._apply_EZ(sigma=sigma)
        for q in range(n):
            angle = float(phis[q])
            if alpha == "Z":
                qml.RZ(phi=angle, wires=q)
            elif alpha == "X":
                qml.RX(phi=angle, wires=q)
            else:
                qml.RY(phi=angle, wires=q)
        self._apply_EZ(sigma=sigma)

    def _gen_kcover_masks(self, l: int, sigmas_by_layer: Dict[int, Dict[str, int]]) -> List[Tuple[str, List[int]]]:
        # Build six masks over 3-layer cycle with exact K=2 cover, chord-aware
        n = self.n_qubits
        if n == 0:
            return []
        l0 = l - (l % 3)
        layout = [
            (l0 + 0, "Z"),
            (l0 + 0, "X"),
            (l0 + 1, "X"),
            (l0 + 1, "Y"),
            (l0 + 2, "Y"),
            (l0 + 2, "Z"),
        ]
        total_needed = 2 * n
        base_size = total_needed // 6
        rem = total_needed - 6 * base_size
        sizes = [base_size + (1 if i < rem else 0) for i in range(6)]
        hop = self._coprime_hop(n, pref=3 + l0)
        starts = [((2 * i + 1) * (l0 + 1)) % n for i in range(6)]
        cover = np.zeros(n, dtype=int)
        masks: List[Tuple[str, List[int]]] = []
        for mi, (ell, sector) in enumerate(layout):
            target = sizes[mi]
            sigma = sigmas_by_layer.get(ell, {}).get(sector, self._coprime_hop(n, 3 + ell))
            mask: List[int] = []
            used = set()
            k = 0
            attempts = 0
            while len(mask) < target and attempts < 6 * n:
                q = (starts[mi] + k * hop) % n
                k += 1
                attempts += 1
                if cover[q] >= 2:
                    continue
                partner = (q + sigma) % n
                if partner in used:
                    continue
                used.add(q)
                mask.append(q)
                cover[q] += 1
            masks.append((sector, mask))
        # Fix deficits to reach exact cover
        for q in range(n):
            while cover[q] < 2:
                best_idx = None
                best_len = 10**9
                for mi, (ell, sector) in enumerate(layout):
                    sigma = sigmas_by_layer.get(ell, {}).get(sector, self._coprime_hop(n, 3 + ell))
                    partner = (q + sigma) % n
                    if partner in masks[mi][1]:
                        continue
                    if len(masks[mi][1]) < best_len:
                        best_len = len(masks[mi][1])
                        best_idx = mi
                if best_idx is None:
                    break
                masks[best_idx][1].append(q)
                cover[q] += 1
        return masks

    def _blue_noise_mask(self, l: int, exclude: List[int]) -> List[int]:
        n = self.n_qubits
        if n == 0:
            return []
        step = self._coprime_hop(n, max(2, self._blue_noise_step_default))
        start = (3 * l + 1) % n
        approx = max(1, n // 5)
        mask: List[int] = []
        k = 0
        while len(mask) < approx and k < 3 * n:
            q = (start + k * step) % n
            if q not in exclude:
                mask.append(q)
            k += 1
        return mask

    # -------------------------- Main circuit --------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.input_dim
        n = self.n_qubits

        for l in range(self.n_layers):
            # Pre-transforms per family
            x_D = self._transform_family(x=x, family="D", layer=l)
            x_L = self._transform_family(x=x, family="L", layer=l)
            x_G = self._transform_family(x=x, family="G", layer=l)
            x_A = self._transform_family(x=x, family="amp", layer=l)

            # Per-sector, per-scale aggregates
            phiZ_s = {s: np.zeros(n) for s in self.scales}
            phiX_s = {s: np.zeros(n) for s in self.scales}
            phiY_s = {s: np.zeros(n) for s in self.scales}

            s8_Z = np.zeros(n)
            s8_X = np.zeros(n)
            s8_Y = np.zeros(n)

            for q in range(n):
                for s in self.scales:
                    # D/L indices and fusion
                    idxD = self._idx_map(self.input_dim, q, s, l, skew=1)
                    idxL = self._idx_map(self.input_dim, q, s, l, skew=5)
                    dval = x_D[idxD] + self._halfstride_alias(x_D, s, idxD)
                    lval = x_L[idxL] + self._halfstride_alias(x_L, s, idxL)
                    R = self._select_R(s=s, l=l)
                    zeta = R @ np.array([dval, lval])

                    phiZ_s[s][q] = self.beta_sector["Z"][s] * zeta[0]
                    phiX_s[s][q] = self.beta_sector["X"][s] * zeta[1]

                    # G family; s=8 cas-chirplet dual-tile fusion surrogate
                    idxG0 = self._idx_map(self.input_dim, q, s, l, skew=9)
                    g_main = x_G[idxG0] + self._halfstride_alias(x_G, s, idxG0)
                    if s == 8:
                        idxG1 = self._idx_map(self.input_dim, (q + 1) % n if n > 0 else 0, s, l, skew=11)
                        cas = (g_main + x_G[idxG1]) / np.sqrt(2.0)
                        anti = (g_main - x_G[idxG1]) / np.sqrt(2.0)
                        g_fused = (cas + anti) / np.sqrt(2.0)
                        phiY_s[s][q] = self.beta_sector["Y"][s] * g_fused
                    else:
                        phiY_s[s][q] = self.beta_sector["Y"][s] * g_main

                s8_Z[q] = phiZ_s[8][q]
                s8_X[q] = phiX_s[8][q]
                s8_Y[q] = phiY_s[8][q]

            # Cross-scale micro-fusion per sector (take first row of O)
            barZ = np.zeros(n)
            barX = np.zeros(n)
            barY = np.zeros(n)
            for q in range(n):
                vZ = np.array([phiZ_s[2][q], phiZ_s[4][q], phiZ_s[8][q]])
                vX = np.array([phiX_s[2][q], phiX_s[4][q], phiX_s[8][q]])
                vY = np.array([phiY_s[2][q], phiY_s[4][q], phiY_s[8][q]])
                barZ[q] = float(self.OZ[0] @ vZ)
                barX[q] = float(self.OX[0] @ vX)
                barY[q] = float(self.OY[0] @ vY)

            # Per-wire Givens sector sweep: G_YZ(theta1) then G_XZ(theta2)
            psiZ = np.zeros(n)
            psiX = np.zeros(n)
            psiY = np.zeros(n)
            a1, b1, c1 = self.kappa1_params
            a2, b2, c2 = self.kappa2_params
            for q in range(n):
                vec = np.array([barZ[q], barX[q], barY[q]])
                k1 = (a1 * q + b1 * l + c1) % self._T
                k2 = (a2 * q + b2 * l + c2) % self._T
                th1 = float(self._theta_set[k1])
                th2 = float(self._theta_set[k2])
                vec = self._givens(vec, i=0, j=2, theta=th1)  # YZ plane
                vec = self._givens(vec, i=0, j=1, theta=th2)  # XZ plane
                psiZ[q], psiX[q], psiY[q] = vec[0], vec[1], vec[2]

            # Axis-twirled sector stack: directly apply RZ, RX, RY
            for q in range(n):
                qml.RZ(phi=float(self.lambda_phase * psiZ[q]), wires=q)
                qml.RX(phi=float(self.lambda_phase * psiX[q]), wires=q)
                qml.RY(phi=float(self.lambda_phase * psiY[q]), wires=q)

            # Parity blocks (s=8 exact K=2 cover) with chord-aware exclusion
            sigmas_by_layer: Dict[int, Dict[str, int]] = {}
            l0 = l - (l % 3)
            for dl in range(3):
                ell = l0 + dl
                sigmas_by_layer[ell] = {
                    "Z": self._coprime_hop(n, pref=3 + ell),
                    "X": self._coprime_hop(n, pref=5 + ell),
                    "Y": self._coprime_hop(n, pref=7 + ell),
                }
            masks6 = self._gen_kcover_masks(l=l, sigmas_by_layer=sigmas_by_layer)
            lmod = l % 3
            if lmod == 0:
                active = [masks6[0], masks6[1]]  # (Z, X)
            elif lmod == 1:
                active = [masks6[2], masks6[3]]  # (X, Y)
            else:
                active = [masks6[4], masks6[5]]  # (Y, Z)

            used_in_s8: List[int] = []
            for sector, wires in active:
                if len(wires) == 0:
                    continue
                if sector == "Z":
                    vals = s8_Z
                    pauli = "Z"
                elif sector == "X":
                    vals = s8_X
                    pauli = "X"
                else:
                    vals = s8_Y
                    pauli = "Y"
                used_in_s8.extend(wires)
                angle = float(self.lambda_parity8 * (np.sum(vals[wires]) / max(1, len(wires))))
                qml.PauliRot(theta=angle, pauli_word=pauli * len(wires), wires=wires)

            # Thin s=4 parity block on Z+X layers (lmod==0), disjoint blue-noise mask
            if lmod == 0:
                bn_mask = self._blue_noise_mask(l=l, exclude=used_in_s8)
                if len(bn_mask) > 0:
                    if (l % 2) == 1:
                        vals = phiZ_s[4]
                        pauli = "Z"
                    else:
                        vals = phiX_s[4]
                        pauli = "X"
                    angle = float(self.lambda_parity4 * (np.sum(vals[bn_mask]) / max(1, len(bn_mask))))
                    qml.PauliRot(theta=angle, pauli_word=pauli * len(bn_mask), wires=bn_mask)

            # Echo stacks with small-scale phases (s=2,4)
            phiZ_echo = self.lambda_echo["Z"] * (0.6 * phiZ_s[2] + 0.4 * phiZ_s[4])
            phiX_echo = self.lambda_echo["X"] * (0.6 * phiX_s[2] + 0.4 * phiX_s[4])
            phiY_echo = self.lambda_echo["Y"] * (0.6 * phiY_s[2] + 0.4 * phiY_s[4])
            self._apply_echo(alpha="Z", phis=phiZ_echo, l=l)
            self._apply_echo(alpha="X", phis=phiX_echo, l=l)
            self._apply_echo(alpha="Y", phis=phiY_echo, l=l)

            # Amplitude upload: L1-balanced tile from amp channel
            m = self.input_dim
            hop = 7  # coprime with 80
            tile = 4
            wts = np.array([1.0, -1.0, 1.0, -1.0], dtype=float)
            wts /= np.sum(np.abs(wts)) + self._eps
            for q in range(n):
                base_idx = self._idx_map(m, q, s=3, l=l, skew=17)
                idxs = [(base_idx + k * hop) % m for k in range(tile)]
                amp_val = float(np.sum(wts * x_A[idxs]))
                qml.RY(phi=self.lambda_amp * amp_val, wires=q)
