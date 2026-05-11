import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Dict
import pennylane as qml


class LATO345TwirlDecoupledS8ParityQFM(BaseFeatureMap):
    """LAT-O3-45 Twirl+Decoupled-s8 Parity QFM

    Deterministic, depth-layered quantum feature map with:
    - Alternating orthogonal pre-transforms (SRHT^A/B and DCT-II/IV)
    - Cross-family D–L fusion per scale with rotating 2x2 mixers and anti-alias for s in {8,16}
    - Localized, DC-preserving chirplet G (cas-chirplet dual-tile at s=8)
    - Fully-mixing Latin O3(q,l) with 45° pairwise mixers and {H,HS} basis twirls
    - CZ-uniform echoes with a coprime chord and small echoed s=3 trickle
    - Strict s=8 parity angles with exact K=2 chord-aware masks split across axes
    - Decoupled s=8: Z/X stacks use reduced β_{8}=0.20, Y stack keeps β_{8}=0.35, while parity uses full s=8

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers. Defaults to 6.
        amp_scale (float, optional): scale for amplitude RY upload. Defaults to 1.1.
        parity_scale (float, optional): sector parity scale factor. Defaults to 1.2.
        layer_decay (float, optional): per-layer global decay factor alpha_l. Defaults to 0.96.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 6,
        amp_scale: float = 1.1,
        parity_scale: float = 1.2,
        layer_decay: float = 0.96,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.amp_scale: float = float(amp_scale)
        self.parity_scale: float = float(parity_scale)
        self.layer_decay: float = float(layer_decay)

        # data dimension (fixed by PCA)
        self._d: int = 80

        # Precompute orthonormal DCT-II and DCT-IV matrices (80x80)
        self._dct2: np.ndarray = self._build_dct(self._d, kind=2)
        self._dct4: np.ndarray = self._build_dct(self._d, kind=4)

        # SRHT pad length (next power of 2) and deterministic sign masks
        self._srht_pad: int = 1 << (self._d - 1).bit_length()
        if self._srht_pad < self._d:
            self._srht_pad <<= 1
        self._srht_sign_A: np.ndarray = self._build_srht_signs(self._srht_pad, variant=0)
        self._srht_sign_B: np.ndarray = self._build_srht_signs(self._srht_pad, variant=1)

        # per-scale decays for stacks (decoupled s=8)
        self._beta_Z: Dict[int, float] = {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.20, 16: 0.15}
        self._beta_X: Dict[int, float] = {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.20, 16: 0.15}
        self._beta_Y: Dict[int, float] = {1: 0.4, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}

        # echo small-scale weights (used inside echoed pre-parity sandwiches)
        self._beta_echo: Dict[int, float] = {1: 1.0, 2: 0.9, 3: 0.2, 4: 0.7}
        self._echo_scale: float = 0.85

        # anti-aliasing blend for s in {8,16}
        self._rho_8: float = 0.3
        self._rho_16: float = 0.25

        # small constants
        self._eps: float = 1e-9
        self._inv_sqrt2: float = 1.0 / math.sqrt(2.0)
        self._inv_sqrt3: float = 1.0 / math.sqrt(3.0)

        # Latin O3 schedule params (coprime a,b recommended)
        self._latin_a: int = 2
        self._latin_b: int = 3
        self._latin_c: int = 1

        # Cross-family mixer schedule params per scale s
        self._mix_abcs: Dict[int, Tuple[int, int, int]] = {
            1: (1, 2, 1), 2: (1, 2, 2), 4: (1, 2, 3), 8: (1, 2, 4), 16: (1, 2, 5)
        }

        # coprimes for chords and permutations
        self._coprimes_n: List[int] = self._coprimes(self.n_qubits)
        if not self._coprimes_n:
            self._coprimes_n = [1]
        self._coprimes_d: List[int] = self._coprimes(self._d)
        if not self._coprimes_d:
            self._coprimes_d = [1]

        # cross-scale micro-fusion orthogonal row (only first row used)
        self._O_scale_row: np.ndarray = np.array([self._inv_sqrt3, self._inv_sqrt3, self._inv_sqrt3])

        # amplitude channel selection params
        self._amp_K: int = 4  # features per qubit
        self._amp_hop: int = self._coprimes_d[0]

    # ============== linear transforms ==============
    def _build_dct(self, n: int, kind: int = 2) -> np.ndarray:
        M = np.zeros((n, n), dtype=float)
        if kind == 2:
            # Orthonormal DCT-II
            for k in range(n):
                for i in range(n):
                    M[k, i] = math.cos(math.pi / n * (i + 0.5) * k)
            M[0, :] *= math.sqrt(1.0 / n)
            for k in range(1, n):
                M[k, :] *= math.sqrt(2.0 / n)
        else:
            # Orthonormal DCT-IV
            for k in range(n):
                for i in range(n):
                    M[k, i] = math.cos(math.pi / n * (i + 0.5) * (k + 0.5))
            M *= math.sqrt(2.0 / n)
        return M

    def _build_srht_signs(self, m: int, variant: int = 0) -> np.ndarray:
        idx = np.arange(m)
        if variant == 0:
            return np.where((idx % 2) == 0, 1.0, -1.0)
        return np.where(((idx * 3 + 7) % 5) < 3, 1.0, -1.0)

    def _fwht(self, a: np.ndarray) -> np.ndarray:
        # in-place FWHT (Walsh-Hadamard), returns normalized
        h = 1
        n = a.shape[0]
        out = a.copy()
        while h < n:
            for i in range(0, n, h * 2):
                for j in range(i, i + h):
                    x = out[j]
                    y = out[j + h]
                    out[j] = x + y
                    out[j + h] = x - y
            h *= 2
        out *= (1.0 / math.sqrt(n))
        return out

    def _srht(self, x: np.ndarray, variant: str = "A") -> np.ndarray:
        m = self._srht_pad
        v = np.zeros(m, dtype=float)
        v[: self._d] = x
        signs = self._srht_sign_A if variant == "A" else self._srht_sign_B
        v *= signs
        v = self._fwht(v)
        perm = (np.arange(m) * 7 + 13) % m if variant == "B" else np.arange(m)
        v = v[perm]
        return v[: self._d].copy()

    # ============== utility ==============
    def _safe_l2(self, v: np.ndarray) -> float:
        return float(np.sqrt(np.mean(v * v)) + self._eps)

    def _coprimes(self, n: int) -> List[int]:
        out: List[int] = []
        for k in range(1, n):
            if math.gcd(k, n) == 1:
                out.append(k)
        return out

    # ============== channel builders ==============
    def _permute_roll(self, v: np.ndarray, hop: int) -> np.ndarray:
        return np.roll(v, hop)

    def _family_value_DL(self, xD: np.ndarray, xL: np.ndarray, s: int, l: int) -> Tuple[np.ndarray, np.ndarray]:
        n = self.n_qubits
        d = self._d
        hopD = self._coprimes_d[(l + s) % len(self._coprimes_d)]
        hopL = self._coprimes_d[(l + 2 * s) % len(self._coprimes_d)]
        yD = self._permute_roll(xD, hopD)
        yL = self._permute_roll(xL, hopL)
        step = max(1, s)
        base_off = (l * (s + 1)) % d
        idx = (base_off + (np.arange(n) * step) + (3 * np.arange(n) + l) % step) % d
        if s in (8, 16):
            rho = self._rho_8 if s == 8 else self._rho_16
            idx2 = (idx + step // 2) % d
            yD_s = (yD[idx] + rho * yD[idx2])
            yL_s = (yL[idx] + rho * yL[idx2])
        else:
            yD_s = yD[idx]
            yL_s = yL[idx]
        cD = max(self._safe_l2(yD), self._eps)
        cL = max(self._safe_l2(yL), self._eps)
        return yD_s / cD, yL_s / cL

    def _g_chirplet(self, xG: np.ndarray, s: int, l: int) -> np.ndarray:
        n = self.n_qubits
        d = self._d
        out = np.zeros(n, dtype=float)
        L = max(4, min(24, 10 if s == 8 else int(12 / max(1, s))))
        hop = self._coprimes_d[(l + 3 * s) % len(self._coprimes_d)]
        base = (l * (s + 5)) % d
        t = np.arange(L)
        w = 0.5 * (1 - np.cos(2 * math.pi * (t + 0.5) / L))
        for q in range(n):
            start = (base + q * hop) % d
            seg = np.take(xG, (start + t) % d)
            segw = seg * w
            if s == 8:
                cosc = np.cos(2 * math.pi * (t + 0.5) / L)
                sinc = np.sin(2 * math.pi * (t + 0.5) / L)
                csum = float(np.dot(segw, cosc))
                ssum = float(np.dot(segw, sinc))
                fused = (csum - ssum) * self._inv_sqrt2
            else:
                cosc = np.cos(2 * math.pi * (t + 0.5) / (2 * L))
                csum = float(np.dot(segw, cosc))
                dc = float(np.sum(segw)) / math.sqrt(L)
                fused = 0.85 * csum + 0.15 * dc
            out[q] = fused
        cG = max(self._safe_l2(out), self._eps)
        return out / cG

    def _cross_family_fuse(self, yD: np.ndarray, yL: np.ndarray, s: int, l: int) -> Tuple[np.ndarray, np.ndarray]:
        a, b, c = self._mix_abcs.get(s, (1, 2, 1))
        k = (a * s + b * l + c) % 3
        if k == 0:
            z1 = (yD + yL) * self._inv_sqrt2
            z2 = (yL - yD) * self._inv_sqrt2
        elif k == 1:
            z1 = (yD - yL) * self._inv_sqrt2
            z2 = (yL + yD) * self._inv_sqrt2
        else:
            z1, z2 = yL, yD
        return z1, z2

    # ============== stacks + O3 + twirls ==============
    def _latin_o3_mix(self, v: np.ndarray, q: int, l: int) -> np.ndarray:
        k = (self._latin_a * q + self._latin_b * l + self._latin_c) % 3
        z, x, y = float(v[0]), float(v[1]), float(v[2])
        c = self._inv_sqrt2
        if k == 0:  # ZX plane
            z2 = c * (z + x)
            x2 = c * (x - z)
            y2 = y
        elif k == 1:  # ZY plane
            z2 = c * (z + y)
            y2 = c * (y - z)
            x2 = x
        else:  # XY plane
            x2 = c * (x + y)
            y2 = c * (y - x)
            z2 = z
        return np.array([z2, x2, y2])

    def _apply_basis_rot(self, angle: float, wire: int, basis: str) -> None:
        # Apply B RZ(angle) B^
        if basis == "H":
            qml.H(wires=wire)
            qml.RZ(phi=angle, wires=wire)
            qml.H(wires=wire)
        else:  # "HS"
            qml.H(wires=wire)
            qml.S(wires=wire)
            qml.RZ(phi=angle, wires=wire)
            qml.adjoint(qml.S)(wires=wire)
            qml.H(wires=wire)

    # ============== echoes and parity ==============
    def _long_range_sigma(self, l: int) -> int:
        return self._coprimes_n[l % len(self._coprimes_n)]

    def _cz_pairs(self, sigma: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        seen = set()
        pairs: List[Tuple[int, int]] = []
        for step in (1, 2, sigma % n):
            if step == 0:
                continue
            for q in range(n):
                a = q
                b = (q + step) % n
                if a == b:
                    continue
                t = (min(a, b), max(a, b))
                if t not in seen:
                    seen.add(t)
                    pairs.append(t)
        return pairs

    def _apply_E_pre(self, sector: str) -> None:
        if sector == "X":
            for w in range(self.n_qubits):
                if w % 2 == 1:
                    qml.H(wires=w)
        elif sector == "Y":
            for w in range(self.n_qubits):
                if w % 2 == 1:
                    qml.S(wires=w)
                    qml.H(wires=w)

    def _apply_E_post(self, sector: str) -> None:
        if sector == "X":
            for w in range(self.n_qubits):
                if w % 2 == 1:
                    qml.H(wires=w)
        elif sector == "Y":
            for w in range(self.n_qubits):
                if w % 2 == 1:
                    qml.H(wires=w)
                    qml.adjoint(qml.S)(wires=w)

    def _apply_EZ(self, sigma: int) -> None:
        for a, b in self._cz_pairs(sigma):
            qml.CZ(wires=(a, b))

    def _axis_rot(self, axis: str, angle: float, wire: int) -> None:
        if axis == "X":
            qml.RX(phi=angle, wires=wire)
        elif axis == "Y":
            qml.RY(phi=angle, wires=wire)
        else:
            qml.RZ(phi=angle, wires=wire)

    def _parity_axes(self, sector: str) -> Tuple[str, str]:
        if sector == "Z":
            return ("X", "Y")
        if sector == "X":
            return ("Y", "Z")
        return ("X", "Z")

    def _echo_axis(self, sector: str) -> str:
        # choose a single non-commuting axis for echoed trickle
        if sector == "Z":
            return "X"
        if sector == "X":
            return "Y"
        return "X"  # sector Y

    # ============== exact K=2 masks (3-layer cycle) ==============
    def _build_cycle_masks(self, sigma: int, start: int) -> List[List[int]]:
        n = self.n_qubits
        order = [(start + i * self._coprimes_n[0]) % n for i in range(n)]
        partner = {q: (q + sigma) % n for q in range(n)}
        cover = {q: 0 for q in range(n)}
        masks: List[List[int]] = [[], [], []]
        for t in range(3):
            used = set()
            for q in order:
                if cover[q] >= 2:
                    continue
                if partner[q] in used:
                    continue
                masks[t].append(q)
                used.add(q)
                cover[q] += 1
        for q in range(n):
            while cover[q] < 2:
                placed = False
                for t in range(3):
                    if q in masks[t]:
                        continue
                    if partner[q] in masks[t]:
                        continue
                    masks[t].append(q)
                    cover[q] += 1
                    placed = True
                    break
                if not placed:
                    break
        return masks

    def _split_AB(self, mask: List[int]) -> Tuple[List[int], List[int]]:
        A, B = [], []
        for i, q in enumerate(mask):
            (A if (i % 2 == 0) else B).append(q)
        return A, B

    # ============== permutation between layers ==============
    def _apply_permutation(self, l: int) -> None:
        n = self.n_qubits
        stride = self._coprimes_n[l % len(self._coprimes_n)]
        start = 0 if (l % 2 == 0) else 1
        for a in range(start, n, 2):
            b = (a + stride) % n
            if a != b:
                qml.SWAP(wires=(a, b))

    # ============== feature map core ==============
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self._d

        for l in range(self.depth):
            alpha_l = float(self.layer_decay ** l)

            # pre-transforms (alternating)
            xD = self._srht(x, variant=("A" if (l % 2 == 0) else "B"))
            xG = self._srht(x, variant=("B" if (l % 2 == 0) else "A"))
            xAmp = self._srht(x, variant=("A" if (l % 2 == 0) else "B"))
            xL = (self._dct2 @ x) if (l % 2 == 0) else (self._dct4 @ x)

            # amplitude upload A_l (L1-balanced subsets)
            L1 = float(np.mean(np.abs(xAmp)) + self._eps)
            for q in range(self.n_qubits):
                base = (3 * l + 5 * q) % self._d
                hop = self._amp_hop
                idxs = [(base + k * hop) % self._d for k in range(self._amp_K)]
                signs = np.array([1.0 if (k % 2 == 0) else -1.0 for k in range(self._amp_K)])
                angle = self.amp_scale * float(np.dot(signs, xAmp[idxs])) / (self._amp_K * L1)
                qml.RY(phi=angle, wires=q)

            n = self.n_qubits
            # stacks per sector (s in {1,2,4})
            phiZ_s = {1: np.zeros(n), 2: np.zeros(n), 4: np.zeros(n)}
            phiX_s = {1: np.zeros(n), 2: np.zeros(n), 4: np.zeros(n)}
            phiY_s = {1: np.zeros(n), 2: np.zeros(n), 4: np.zeros(n)}

            for s in (1, 2, 4):
                yD, yL = self._family_value_DL(xD, xL, s=s, l=l)
                z1, z2 = self._cross_family_fuse(yD, yL, s=s, l=l)
                phiZ_s[s] = alpha_l * self._beta_Z[s] * z1
                phiX_s[s] = alpha_l * self._beta_X[s] * z2
                g = self._g_chirplet(xG, s=s, l=l)
                phiY_s[s] = alpha_l * self._beta_Y[s] * g

            # s=8 (decoupled: reduced in Z/X stacks, normal in Y stack; parity uses full s=8)
            yD8, yL8 = self._family_value_DL(xD, xL, s=8, l=l)
            z1_8, z2_8 = self._cross_family_fuse(yD8, yL8, s=8, l=l)
            PhiZ8 = alpha_l * self._beta_Z[8] * z1_8
            PhiX8 = alpha_l * self._beta_X[8] * z2_8
            g8 = self._g_chirplet(xG, s=8, l=l)
            PhiY8 = alpha_l * self._beta_Y[8] * g8

            # optional s=16 on even layers (small decay)
            PhiZ16 = np.zeros(n)
            PhiX16 = np.zeros(n)
            PhiY16 = np.zeros(n)
            if (l % 2) == 0:
                yD16, yL16 = self._family_value_DL(xD, xL, s=16, l=l)
                z1_16, z2_16 = self._cross_family_fuse(yD16, yL16, s=16, l=l)
                PhiZ16 = alpha_l * self._beta_Z[16] * z1_16
                PhiX16 = alpha_l * self._beta_X[16] * z2_16
                g16 = self._g_chirplet(xG, s=16, l=l)
                PhiY16 = alpha_l * self._beta_Y[16] * g16

            # cross-scale micro-fusion over {1,2,4}
            PhiZ_small = (
                self._O_scale_row[0] * phiZ_s[1]
                + self._O_scale_row[1] * phiZ_s[2]
                + self._O_scale_row[2] * phiZ_s[4]
            )
            PhiX_small = (
                self._O_scale_row[0] * phiX_s[1]
                + self._O_scale_row[1] * phiX_s[2]
                + self._O_scale_row[2] * phiX_s[4]
            )
            PhiY_small = (
                self._O_scale_row[0] * phiY_s[1]
                + self._O_scale_row[1] * phiY_s[2]
                + self._O_scale_row[2] * phiY_s[4]
            )

            PhiZ = PhiZ_small + PhiZ8 + PhiZ16
            PhiX = PhiX_small + PhiX8 + PhiX16
            PhiY = PhiY_small + PhiY8 + PhiY16

            # Latin O3(q,l) mixing + basis twirls: S_l
            for q in range(n):
                v = np.array([PhiZ[q], PhiX[q], PhiY[q]], dtype=float)
                vm = self._latin_o3_mix(v, q=q, l=l)
                for i in range(3):
                    angle = float(vm[i])
                    basis = "H" if (((q + l + i) % 2) == 0) else "HS"
                    self._apply_basis_rot(angle=angle, wire=q, basis=basis)

            # Pre-parity echoed trickle using s in {1,2,3,4}
            # compute family-based echo angles
            # build s=3 channels on demand
            yD3, yL3 = self._family_value_DL(xD, xL, s=3, l=l)
            g3 = self._g_chirplet(xG, s=3, l=l)
            yD1, yL1 = self._family_value_DL(xD, xL, s=1, l=l)
            yD2, yL2 = self._family_value_DL(xD, xL, s=2, l=l)
            yD4, yL4 = self._family_value_DL(xD, xL, s=4, l=l)

            chiZ = alpha_l * (
                self._beta_echo[1] * yD1 + self._beta_echo[2] * yD2 + self._beta_echo[3] * yD3 + self._beta_echo[4] * yD4
            )
            chiX = alpha_l * (
                self._beta_echo[1] * yL1 + self._beta_echo[2] * yL2 + self._beta_echo[3] * yL3 + self._beta_echo[4] * yL4
            )
            chiY = alpha_l * (
                self._beta_echo[1] * self._g_chirplet(xG, s=1, l=l)
                + self._beta_echo[2] * self._g_chirplet(xG, s=2, l=l)
                + self._beta_echo[3] * g3
                + self._beta_echo[4] * self._g_chirplet(xG, s=4, l=l)
            )

            sigma = self._long_range_sigma(l)
            for sector, chi in (("Z", chiZ), ("X", chiX), ("Y", chiY)):
                ax_echo = self._echo_axis(sector)
                self._apply_E_pre(sector)
                self._apply_EZ(sigma)
                for q in range(n):
                    self._axis_rot(axis=ax_echo, angle=self._echo_scale * float(chi[q]), wire=q)
                self._apply_EZ(sigma)
                self._apply_E_post(sector)

            # Strict s=8 parity angles per sector
            nuZ = z1_8.copy()
            nuX = z2_8.copy()
            nuY = g8.copy()

            # exact K=2 masks across 3-layer cycle per sector, chord-aware
            cycle_start = (3 * l + 7) % n
            masks = self._build_cycle_masks(sigma=sigma, start=cycle_start)
            t = l % 3
            maskZ = masks[t]
            maskX = masks[(t + 1) % 3]
            maskY = masks[(t + 2) % 3]
            AZ, BZ = self._split_AB(maskZ)
            AX, BX = self._split_AB(maskX)
            AY, BY = self._split_AB(maskY)

            # Parity echo sandwiches per sector in order Z, X, Y
            for sector, (Aset, Bset), nu in (
                ("Z", (AZ, BZ), nuZ),
                ("X", (AX, BX), nuX),
                ("Y", (AY, BY), nuY),
            ):
                ax1, ax2 = self._parity_axes(sector)
                self._apply_E_pre(sector)
                self._apply_EZ(sigma)
                for q in Aset:
                    self._axis_rot(axis=ax1, angle=self.parity_scale * float(nu[q]), wire=q)
                for q in Bset:
                    self._axis_rot(axis=ax2, angle=self.parity_scale * float(nu[q]), wire=q)
                self._apply_EZ(sigma)
                self._apply_E_post(sector)

            # lightweight permutation between layers
            self._apply_permutation(l)
