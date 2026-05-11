import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict


class LAT_O3_XScale_KCover_PARSE_QFM(BaseFeatureMap):
    """LAT-O3 XScale KCover PARSE-QFM feature map.

    Implements: Per-wire Latin 3x3 sector fusion + Cross-scale micro-fusion + chord-aware exact K-cover parities.

    Notes:
    - Deterministic, parameter-free (no training). Angles computed linearly from input x.
    - Works for any number of qubits; defaults tuned for n_qubits≈10.
    - Input x must be shape (80,), values in [0,1].
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        lambda_phase: float = 1.1,
        lambda_echo_z: float = 0.55,
        lambda_echo_x: float = 0.55,
        lambda_echo_y: float = 0.55,
        lambda_amp: float = 0.9,
        lambda_parity8: float = 0.48,
        lambda_parity4: float = 0.22,
    ) -> None:
        """Initialize the LAT-O3 XScale KCover PARSE-QFM feature map.

        Args:
            n_qubits (int): number of qubits
            n_layers (int, optional): circuit depth (also the cycle length for K-cover scheduling). Defaults to 3.
            lambda_phase (float, optional): global scale for sector stack phases. Defaults to 1.1.
            lambda_echo_z (float, optional): scale for Z-echo single-qubit rotations. Defaults to 0.55.
            lambda_echo_x (float, optional): scale for X-echo single-qubit rotations. Defaults to 0.55.
            lambda_echo_y (float, optional): scale for Y-echo single-qubit rotations. Defaults to 0.55.
            lambda_amp (float, optional): scale for amplitude upload RY. Defaults to 0.9.
            lambda_parity8 (float, optional): scale for s=8 PauliRot parity blocks. Defaults to 0.48.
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

        # Core design constants (fixed):
        self.input_dim: int = 80
        self.scales: Tuple[int, int, int] = (2, 4, 8)  # cross-scale fusion set

        # Latin map for O3(q,l): small coprime hops
        self.latin_a: int = 2
        self.latin_b: int = 1
        self.latin_c: int = 1

        # Per-scale mixer schedule kappa_s(l)=(a_s*s + b_s*l + c_s) mod 3
        self.scale_sched_params: Dict[int, Tuple[int, int, int]] = {
            2: (1, 1, 0),
            4: (1, 2, 1),
            8: (2, 1, 2),
        }

        # Energy balancing coefficients per sector/scale (fixed small tilt)
        self.beta_sector: Dict[str, Dict[int, float]] = {
            "Z": {2: 1.0, 4: 0.9, 8: 0.8},
            "X": {2: 1.0, 4: 0.95, 8: 0.85},
            "Y": {2: 1.0, 4: 0.95, 8: 0.9},
        }

        # Anti-aliasing mix for long strides: only s=8 used
        self.rho_halfstride: Dict[int, float] = {2: 0.0, 4: 0.0, 8: 0.30}

        # Precompute orthonormal DCT-II and DCT-IV matrices (80x80)
        self.C2 = self._make_dct2_matrix(self.input_dim)
        self.C4 = self._make_dct4_matrix(self.input_dim)

        # 3x3 cross-scale orthogonal mixers per sector (Hadamard-like)
        h3 = (1.0 / np.sqrt(3.0)) * np.array(
            [[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]
        )
        self.O_scale: Dict[str, np.ndarray] = {"Z": h3, "X": h3, "Y": h3}

        # 2x2 mixers per scale
        self.R_plus = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]])
        self.R_minus = (1.0 / np.sqrt(2.0)) * np.array([[1.0, -1.0], [1.0, 1.0]])
        self.R_swap = np.array([[0.0, 1.0], [1.0, 0.0]])

        # O3 per-wire sector fusers (Z,X,Y order): pairwise 45° rotations
        self.O_A = np.array(
            [
                [1 / np.sqrt(2), 1 / np.sqrt(2), 0.0],
                [1 / np.sqrt(2), -1 / np.sqrt(2), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )  # mix (Z,X)
        self.O_B = np.array(
            [
                [1 / np.sqrt(2), 0.0, 1 / np.sqrt(2)],
                [0.0, 1.0, 0.0],
                [1 / np.sqrt(2), 0.0, -1 / np.sqrt(2)],
            ]
        )  # mix (Z,Y)
        self.O_C = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1 / np.sqrt(2), 1 / np.sqrt(2)],
                [0.0, 1 / np.sqrt(2), -1 / np.sqrt(2)],
            ]
        )  # mix (X,Y)

        # Small constants
        self._eps = 1e-9
        self._parity_blue_noise_step_default = 5

    # ---------------------- Classical helper transforms ---------------------
    def _next_pow2(self, m: int) -> int:
        p = 1
        while p < m:
            p <<= 1
        return p

    def _hadamard_inplace(self, v: np.ndarray) -> None:
        # In-place iterative Walsh-Hadamard transform, len(v) power of two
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
        scale = 1.0 / np.sqrt(n)
        v *= scale

    def _srht(self, x: np.ndarray, layer: int, variant: int) -> np.ndarray:
        # Deterministic SRHT-like transform to 80 dims
        m = self.input_dim
        P = self._next_pow2(m)
        v = np.zeros(P, dtype=float)
        v[:m] = x
        # Deterministic sign pattern (no randomness)
        if variant == 0:
            alpha = 0.61803398875  # 1/phi
        else:
            alpha = 0.36602540378  # sqrt(3)/5 approx
        idx = np.arange(P)
        signs = np.sign(np.sin(2.0 * np.pi * alpha * (idx + 1 + 7 * layer)))
        signs[signs == 0] = 1.0
        v = v * signs
        # Hadamard
        self._hadamard_inplace(v)
        # Permutation: cyclic shift + stride pick
        shift = (13 * variant + 7 * layer) % P
        v = np.roll(v, shift)
        # Subsample deterministically to 80 entries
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
        # Families: D,G,amp use SRHT variants; L alternates DCT-II/DCT-IV
        if family in ("D", "G", "amp"):
            variant = 0 if (family == "D") else 1
            return self._srht(x=x, layer=layer, variant=variant)
        elif family == "L":
            if layer % 2 == 0:
                return self.C2 @ x
            else:
                return self.C4 @ x
        else:
            return x.copy()

    def _idx_map(self, m: int, q: int, s: int, l: int, skew: int) -> int:
        # Scale-aware index map using co-prime hops; ensures even coverage
        # idx = (a*q + b*l + c*s + skew) mod m
        a = 3 * s + 1
        b = 5 * s + 1
        c = 7
        return (a * q + b * l + c * s + skew) % m

    def _halfstride_alias(self, vec: np.ndarray, s: int, base_idx: int) -> float:
        if s not in self.rho_halfstride or self.rho_halfstride[s] == 0.0:
            return 0.0
        rho = self.rho_halfstride[s]
        m = vec.shape[0]
        hop = max(1, s // 2)
        return rho * vec[(base_idx + hop) % m]

    def _select_R(self, s: int, l: int) -> np.ndarray:
        a_s, b_s, c_s = self.scale_sched_params.get(s, (1, 1, 0))
        t = (a_s * s + b_s * l + c_s) % 3
        if t == 0:
            return self.R_plus
        elif t == 1:
            return self.R_minus
        else:
            return self.R_swap

    def _o3_lat(self, q: int, l: int, v: np.ndarray) -> np.ndarray:
        t = (self.latin_a * q + self.latin_b * l + self.latin_c) % 3
        if t == 0:
            M = self.O_A
        elif t == 1:
            M = self.O_B
        else:
            M = self.O_C
        return M @ v

    # ---------------------- Echo and parity helpers -------------------------
    def _coprime_hop(self, n: int, pref: int) -> int:
        # Return a hop in [2..n-1] coprime with n, near pref
        if n <= 2:
            return 1
        for delta in range(0, n):
            for cand in [pref - delta, pref + delta]:
                if cand <= 1:
                    continue
                if cand >= n:
                    continue
                if np.gcd(cand, n) == 1:
                    return cand
        return 1

    def _apply_EZ(self, sigma: int) -> None:
        # Build unique CZ pairs for ring: (q,q+1),(q,q+2),(q,q+sigma)
        pairs = set()
        n = self.n_qubits
        for q in range(n):
            for d in (1, 2, sigma % n):
                tgt = (q + d) % n
                a, b = (q, tgt) if q < tgt else (tgt, q)
                if a != b:
                    pairs.add((a, b))
        for a, b in sorted(pairs):
            qml.CZ(wires=[a, b])

    def _apply_echo(self, alpha: str, phis: np.ndarray, l: int) -> None:
        # E_alpha sandwich around single-qubit R_alpha rotations
        n = self.n_qubits
        # Long-range chord selection per sector/layer (coprime with n)
        base = {"Z": 3, "X": 5, "Y": 7}[alpha]
        sigma = self._coprime_hop(n=n, pref=base + l)

        if alpha == "Z":
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                qml.RZ(phi=float(phis[q]), wires=q)
            self._apply_EZ(sigma=sigma)
        elif alpha == "X":
            # H on odd wires -> E_Z -> H on odd wires
            for q in range(n):
                if q % 2 == 1:
                    qml.H(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                if q % 2 == 1:
                    qml.H(wires=q)
            for q in range(n):
                qml.RX(phi=float(phis[q]), wires=q)
            for q in range(n):
                if q % 2 == 1:
                    qml.H(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                if q % 2 == 1:
                    qml.H(wires=q)
        else:  # Y
            # (S H) on odd wires -> E_Z -> (S H)^
            for q in range(n):
                if q % 2 == 1:
                    qml.S(wires=q)
                    qml.H(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                if q % 2 == 1:
                    qml.H(wires=q)
                    qml.adjoint(qml.S)(wires=q)
            for q in range(n):
                qml.RY(phi=float(phis[q]), wires=q)
            for q in range(n):
                if q % 2 == 1:
                    qml.S(wires=q)
                    qml.H(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(n):
                if q % 2 == 1:
                    qml.H(wires=q)
                    qml.adjoint(qml.S)(wires=q)

    def _gen_kcover_masks(
        self, l: int, sigmas_by_layer: Dict[int, Dict[str, int]]
    ) -> List[Tuple[str, List[int]]]:
        # Generate 6 masks over a 3-layer cycle with exact K=2 cover
        # Return list of tuples (sector, mask_wires) in order:
        # layer l0: (Z,mask0),(X,mask1); l0+1: (X,mask2),(Y,mask3); l0+2: (Y,mask4),(Z,mask5)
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
        # hop and starts: deterministic, co-prime hop
        hop = self._coprime_hop(n, pref=3 + l0)
        starts = [((2 * i + 1) * (l0 + 1)) % n for i in range(6)]
        cover = np.zeros(n, dtype=int)
        masks: List[Tuple[str, List[int]]] = []
        for mi, (ell, sector) in enumerate(layout):
            target = sizes[mi]
            sigma = sigmas_by_layer.get(ell, {}).get(sector, self._coprime_hop(n, 3 + ell))
            mask: List[int] = []
            used = set()
            # Greedy fill
            k = 0
            attempts = 0
            while len(mask) < target and attempts < 5 * n:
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
        # Second pass: fix deficits if any
        for q in range(n):
            while cover[q] < 2:
                # add to the shortest mask that doesn't violate chord constraint
                best_idx = None
                best_len = 1e9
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
        step = self._coprime_hop(n, max(2, self._parity_blue_noise_step_default))
        start = (3 * l + 1) % n
        approx = max(1, n // 5)
        mask = []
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
            # Families
            x_D = self._transform_family(x=x, family="D", layer=l)
            x_L = self._transform_family(x=x, family="L", layer=l)
            x_G = self._transform_family(x=x, family="G", layer=l)
            x_A = self._transform_family(x=x, family="amp", layer=l)

            # Per-wire sector per-scale aggregates
            phiZ_s = {s: np.zeros(n) for s in self.scales}
            phiX_s = {s: np.zeros(n) for s in self.scales}
            phiY_s = {s: np.zeros(n) for s in self.scales}

            # Also keep s=8 contributions for parity
            s8_Z = np.zeros(n)
            s8_X = np.zeros(n)
            s8_Y = np.zeros(n)

            # Build per-wire quantities
            for q in range(n):
                # Per-scale fusion for D/L -> Z/X; G -> Y
                for s in self.scales:
                    idxD = self._idx_map(self.input_dim, q, s, l, skew=1)
                    idxL = self._idx_map(self.input_dim, q, s, l, skew=5)
                    dval = x_D[idxD] + self._halfstride_alias(x_D, s, idxD)
                    lval = x_L[idxL] + self._halfstride_alias(x_L, s, idxL)
                    u = np.array([dval, lval])
                    R = self._select_R(s=s, l=l)
                    zeta = R @ u  # [sum,diff]-like
                    # Sector weights
                    phiZ_s[s][q] = self.beta_sector["Z"][s] * zeta[0]
                    phiX_s[s][q] = self.beta_sector["X"][s] * zeta[1]
                    # G family (chirplet surrogate via alternate SRHT picks)
                    idxG0 = self._idx_map(self.input_dim, q, s, l, skew=9)
                    g_main = x_G[idxG0] + self._halfstride_alias(x_G, s, idxG0)
                    if s == 8:
                        # cas-chirplet fusion surrogate: mix two overlapped tiles
                        idxG1 = self._idx_map(self.input_dim, (q + 1) % n if n > 0 else 0, s, l, skew=11)
                        cas = (g_main + x_G[idxG1]) / np.sqrt(2.0)
                        anti = (g_main - x_G[idxG1]) / np.sqrt(2.0)
                        g_fused = (cas + anti) / np.sqrt(2.0)
                        phiY_s[s][q] = self.beta_sector["Y"][s] * g_fused
                    else:
                        phiY_s[s][q] = self.beta_sector["Y"][s] * g_main

                # Keep s=8 for parity
                s8_Z[q] = phiZ_s[8][q]
                s8_X[q] = phiX_s[8][q]
                s8_Y[q] = phiY_s[8][q]

            # Cross-scale micro-fusion per sector: take first component
            barZ = np.zeros(n)
            barX = np.zeros(n)
            barY = np.zeros(n)
            for q in range(n):
                vZ = np.array([phiZ_s[2][q], phiZ_s[4][q], phiZ_s[8][q]])
                vX = np.array([phiX_s[2][q], phiX_s[4][q], phiX_s[8][q]])
                vY = np.array([phiY_s[2][q], phiY_s[4][q], phiY_s[8][q]])
                barZ[q] = float(self.O_scale["Z"][0] @ vZ)
                barX[q] = float(self.O_scale["X"][0] @ vX)
                barY[q] = float(self.O_scale["Y"][0] @ vY)

            # Per-wire Latin O3(q,l) fusion of sectors
            psiZ = np.zeros(n)
            psiX = np.zeros(n)
            psiY = np.zeros(n)
            for q in range(n):
                fused = self._o3_lat(q=q, l=l, v=np.array([barZ[q], barX[q], barY[q]]))
                psiZ[q], psiX[q], psiY[q] = fused[0], fused[1], fused[2]

            # Axis-twirled stack S_l: implement via basis conjugations to realize Z/X/Y
            for q in range(n):
                # Z component: RZ directly
                qml.RZ(phi=float(self.lambda_phase * psiZ[q]), wires=q)
                # X via H RZ H
                qml.H(wires=q)
                qml.RZ(phi=float(self.lambda_phase * psiX[q]), wires=q)
                qml.H(wires=q)
                # Y via (S^\dagger H) RZ (H S)
                qml.adjoint(qml.S)(wires=q)
                qml.H(wires=q)
                qml.RZ(phi=float(self.lambda_phase * psiY[q]), wires=q)
                qml.H(wires=q)
                qml.S(wires=q)

            # Parity blocks (s=8 exact K=2 cover, two sectors active/layer)
            # Prepare chords per sector for each layer in the 3-layer cycle (for constraints)
            sigmas_by_layer: Dict[int, Dict[str, int]] = {}
            for dl in range(3):
                ell = (l - (l % 3)) + dl
                sigmas_by_layer[ell] = {
                    "Z": self._coprime_hop(n, pref=3 + ell),
                    "X": self._coprime_hop(n, pref=5 + ell),
                    "Y": self._coprime_hop(n, pref=7 + ell),
                }
            masks6 = self._gen_kcover_masks(l=l, sigmas_by_layer=sigmas_by_layer)
            # Select the two masks for current layer
            lmod = l % 3
            if lmod == 0:
                active = [masks6[0], masks6[1]]  # (Z, X)
            elif lmod == 1:
                active = [masks6[2], masks6[3]]  # (X, Y)
            else:
                active = [masks6[4], masks6[5]]  # (Y, Z)
            used_in_s8 = []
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

            # Thin s=4 parity block when Y parity inactive (lmod==0)
            if lmod == 0:
                bn_mask = self._blue_noise_mask(l=l, exclude=used_in_s8)
                if len(bn_mask) > 0:
                    if l % 2 == 0:
                        vals = phiZ_s[4]
                        pauli = "Z"
                    else:
                        vals = phiX_s[4]
                        pauli = "X"
                    angle = float(self.lambda_parity4 * (np.sum(vals[bn_mask]) / max(1, len(bn_mask))))
                    qml.PauliRot(theta=angle, pauli_word=pauli * len(bn_mask), wires=bn_mask)

            # Echo stacks M_Z, M_X, M_Y with per-family small-scale phases
            phiZ_echo = self.lambda_echo["Z"] * (0.6 * phiZ_s[2] + 0.4 * phiZ_s[4])
            phiX_echo = self.lambda_echo["X"] * (0.6 * phiX_s[2] + 0.4 * phiX_s[4])
            phiY_echo = self.lambda_echo["Y"] * (0.6 * phiY_s[2] + 0.4 * phiY_s[4])
            self._apply_echo(alpha="Z", phis=phiZ_echo, l=l)
            self._apply_echo(alpha="X", phis=phiX_echo, l=l)
            self._apply_echo(alpha="Y", phis=phiY_echo, l=l)

            # Amplitude upload A_l: L1-balanced RY per wire from amp channel
            # Each wire uses a small tile of indices with alternating signs
            m = self.input_dim
            hop = 7  # coprime with 80
            tile = 4
            for q in range(n):
                base_idx = self._idx_map(m, q, s=3, l=l, skew=17)
                idxs = [(base_idx + k * hop) % m for k in range(tile)]
                weights = np.array([1, -1, 1, -1], dtype=float)
                weights /= np.sum(np.abs(weights)) + self._eps
                amp_val = float(np.sum(weights * x_A[idxs]))
                qml.RY(phi=self.lambda_amp * amp_val, wires=q)
