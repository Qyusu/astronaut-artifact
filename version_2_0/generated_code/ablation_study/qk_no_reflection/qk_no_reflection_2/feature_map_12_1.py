import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, List, Dict
import math


class LATO3MidHarmEchoSplitKQFM(BaseFeatureMap):
    """LAT-O3 MidHarm EchoSplit-K QFM feature map.

    Implements the LAT-O3 MidHarm EchoSplit-K QFM idea with dynamic qubit support.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of feature-map layers (3-layer cycle recommended). Defaults to 3.
        gamma_stack (float, optional): strength for axis-twirled single-qubit uploads. Defaults to 1.0.
        gamma_echo (float, optional): strength for small-scale echo angles (s in {1,2,3,4}). Defaults to 0.6.
        gamma_par (float, optional): strength for s=8 echo-split parity angles. Defaults to 0.8.
        lambda_A (float, optional): amplitude upload strength for initial RY per layer. Defaults to 0.9.
        seed (Optional[int], optional): RNG seed for deterministic orthogonal transforms. Defaults to 1337.
        use_parity_trickle (bool, optional): enable tiny s=3 parity trickle on disjoint C mask. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        gamma_stack: float = 1.0,
        gamma_echo: float = 0.6,
        gamma_par: float = 0.8,
        lambda_A: float = 0.9,
        seed: Optional[int] = 1337,
        use_parity_trickle: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.gamma_stack: float = float(gamma_stack)
        self.gamma_echo: float = float(gamma_echo)
        self.gamma_par: float = float(gamma_par)
        self.lambda_A: float = float(lambda_A)
        self.seed: Optional[int] = int(seed) if seed is not None else None
        self.use_parity_trickle: bool = bool(use_parity_trickle)

        # input dimension after PCA
        self.d_in: int = 80
        self._eps: float = 1e-9

        # anti-aliasing coefficients for s in {6,8,16}
        self.rho: Dict[int, float] = {6: 0.2, 8: 0.3, 16: 0.25}

        # per-scale decays (stacks-only tags handled in usage)
        self.beta: Dict[int, float] = {1: 0.4, 2: 0.7, 3: 0.3, 4: 0.5, 6: 0.25, 8: 0.35, 16: 0.15}

        # Latin O3 selector kappa(q,l) = (a*q + b*l + c) mod 3
        self.kappa_a: int = 2
        self.kappa_b: int = 1
        self.kappa_c: int = 1

        # R_s(l) selector for D/L cross-family mix: (a_s*s + b_s*l + c_s) mod 3
        self.rs_a: int = 1
        self.rs_b: int = 2
        self.rs_c: int = 1

        # fixed 2x2 rotations
        self.Rp: np.ndarray = self._rot2(np.pi / 4.0)   # R+
        self.Rm: np.ndarray = self._rot2(-np.pi / 4.0)  # R-
        self.SW: np.ndarray = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)  # swap

        # triad micro-fusions O_low, O_high in O(3), and R_tri in O(2)
        self.O_low: np.ndarray = self._random_orthogonal(3, (self.seed or 0) + 101)
        self.O_high: np.ndarray = self._random_orthogonal(3, (self.seed or 0) + 202)
        self.R_tri: np.ndarray = self._rot2(np.pi / 4.0)

        # precompute orthonormal transforms (deterministic)
        rs = (self.seed or 0)
        self.M_SRHT_A: np.ndarray = self._random_orthogonal(self.d_in, rs + 1)
        self.M_SRHT_B: np.ndarray = self._random_orthogonal(self.d_in, rs + 2)
        self.M_DCT2: np.ndarray = self._dct_matrix(self.d_in, kind=2)
        self.M_DCT4: np.ndarray = self._dct_matrix(self.d_in, kind=4)

    # --------------------------- math helpers --------------------------- #
    def _rot2(self, theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s], [s, c]], dtype=float)

    def _random_orthogonal(self, dim: int, seed: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        A = rng.randn(dim, dim)
        Q, R = np.linalg.qr(A)
        # enforce det = +1 without calling det (avoid numerical warnings)
        sign, _ = np.linalg.slogdet(Q)
        if sign < 0:
            Q[:, 0] *= -1.0
        return Q.astype(float)

    def _dct_matrix(self, N: int, kind: int = 2) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        if kind == 2:
            # Orthonormal DCT-II
            for k in range(N):
                alpha = math.sqrt(1.0 / 2.0) if k == 0 else 1.0
                for n in range(N):
                    M[k, n] = math.sqrt(2.0 / N) * alpha * math.cos(math.pi * (n + 0.5) * k / N)
        elif kind == 4:
            # Orthonormal DCT-IV
            for k in range(N):
                for n in range(N):
                    M[k, n] = math.sqrt(2.0 / N) * math.cos(math.pi * (n + 0.5) * (k + 0.5) / N)
        else:
            raise ValueError("Unsupported DCT kind.")
        return M

    def _pick_SRHT(self, l: int, family: str) -> np.ndarray:
        # Alternate A/B based on family and layer
        if family in ("D", "G", "amp"):
            return self.M_SRHT_A if (l % 2 == 0) else self.M_SRHT_B
        elif family == "L":
            return self.M_DCT2 if (l % 2 == 0) else self.M_DCT4
        else:
            return self.M_SRHT_A

    def _coprime_step(self, n: int, start: int = 3) -> int:
        if n <= 2:
            return 1
        s = max(1, start)
        while math.gcd(n, s) != 1:
            s += 1
        return s

    def _permute_stride(self, wire_map: List[int], step: int) -> List[int]:
        # permutation: q -> (q + step) mod n
        n = len(wire_map)
        new_map = [0] * n
        for q in range(n):
            new_map[q] = wire_map[(q - step) % n]
        return new_map

    def _axis_rot(self, axis: str, angle: float, wire: int) -> None:
        if axis == "X":
            qml.RX(phi=angle, wires=wire)
        elif axis == "Y":
            qml.RY(phi=angle, wires=wire)
        else:
            qml.RZ(phi=angle, wires=wire)

    def _E_Z(self, wire_map: List[int], chord: int) -> None:
        n = len(wire_map)
        pairs = set()
        for q in range(n):
            a = q
            for delta in (1, 2, chord % n if n > 0 else 0):
                b = (q + delta) % n
                if a == b:
                    continue
                p = tuple(sorted((wire_map[a], wire_map[b])))
                pairs.add(p)
        for (w0, w1) in sorted(pairs):
            if w0 != w1:
                qml.CZ(wires=[w0, w1])

    def _E_X(self, wire_map: List[int], chord: int) -> None:
        # H on odd logical wires, CZ-uniform, then H again
        n = len(wire_map)
        odd = [wire_map[i] for i in range(n) if (i % 2 == 1)]
        for w in odd:
            qml.Hadamard(wires=w)
        self._E_Z(wire_map=wire_map, chord=chord)
        for w in odd:
            qml.Hadamard(wires=w)

    def _E_Y(self, wire_map: List[int], chord: int) -> None:
        # (S H) on odd, CZ-uniform, then (S H)^dagger on odd
        n = len(wire_map)
        odd = [wire_map[i] for i in range(n) if (i % 2 == 1)]
        for w in odd:
            qml.S(wires=w)
            qml.Hadamard(wires=w)
        self._E_Z(wire_map=wire_map, chord=chord)
        for w in odd:
            # (S H)^\dagger = H S^\dagger
            qml.Hadamard(wires=w)
            qml.adjoint(qml.S)(wires=w)

    def _E_alpha(self, sector: str, wire_map: List[int], chord: int) -> None:
        if sector == "Z":
            self._E_Z(wire_map=wire_map, chord=chord)
        elif sector == "X":
            self._E_X(wire_map=wire_map, chord=chord)
        else:
            self._E_Y(wire_map=wire_map, chord=chord)

    def _latin_O3(self, zxy: np.ndarray, q: int, l: int) -> np.ndarray:
        # zxy: shape (3,), returns mixed vector Psi (Z,X,Y)
        k = (self.kappa_a * q + self.kappa_b * l + self.kappa_c) % 3
        Z, X, Y = zxy[0], zxy[1], zxy[2]
        c = 1.0 / math.sqrt(2.0)
        if k == 0:
            # O_A: mix (Z, X)
            Zp = c * (Z + X)
            Xp = c * (X - Z)
            Yp = Y
        elif k == 1:
            # O_B: mix (Z, Y)
            Zp = c * (Z + Y)
            Yp = c * (Y - Z)
            Xp = X
        else:
            # O_C: mix (X, Y)
            Xp = c * (X + Y)
            Yp = c * (Y - X)
            Zp = Z
        return np.array([Zp, Xp, Yp], dtype=float)

    def _rs_matrix(self, s: int, l: int) -> np.ndarray:
        sel = (self.rs_a * s + self.rs_b * l + self.rs_c) % 3
        if sel == 0:
            return self.Rp
        if sel == 1:
            return self.Rm
        return self.SW

    # -------------------------- channel builders ------------------------ #
    def _family_inputs(self, x: np.ndarray, l: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # x_D, x_L, x_G, x_amp for layer l
        M_D = self._pick_SRHT(l, family="D")
        M_L = self._pick_SRHT(l, family="L")
        M_G = self._pick_SRHT(l, family="G")
        M_A = self._pick_SRHT(l, family="amp")
        x_D = M_D @ x
        x_L = M_L @ x
        x_G = M_G @ x
        x_A = M_A @ x
        return x_D, x_L, x_G, x_A

    def _scale_indices(self, q: int, s: int, l: int) -> int:
        # coprime hop over 80 features for wire q at scale s, layer l
        hop = (7 * s + 3 * l + 5) % self.d_in
        hop = hop if hop % 2 == 1 else (hop + 1)
        hop = hop if hop > 0 else 1
        idx = (q * hop + (l + 1) * s) % self.d_in
        return idx

    def _build_channels(self, x_D: np.ndarray, x_L: np.ndarray, x_G: np.ndarray, l: int) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        # returns per-family dict: s -> values per wire (length n_qubits)
        S_all = [1, 2, 3, 4, 6, 8, 16]
        n = self.n_qubits
        D: Dict[int, np.ndarray] = {}
        L: Dict[int, np.ndarray] = {}
        G: Dict[int, np.ndarray] = {}
        for s in S_all:
            vals_D = np.zeros(n, dtype=float)
            vals_L = np.zeros(n, dtype=float)
            vals_G = np.zeros(n, dtype=float)
            for q in range(n):
                idxD = self._scale_indices(q, s, l)
                idxL = self._scale_indices((q + 1) % n, s, l)  # slight offset to de-correlate
                idxG = self._scale_indices((q + 2) % n, s, l)
                vD = x_D[idxD]
                vL = x_L[idxL]
                vG = x_G[idxG]
                # anti-aliasing for s in {6,8,16}
                if s in self.rho:
                    rho = self.rho[s]
                    vD = vD + rho * x_D[(idxD + (s // 2 + 1)) % self.d_in]
                    vL = vL + rho * x_L[(idxL + (s // 2 + 1)) % self.d_in]
                    vG = vG + rho * x_G[(idxG + (s // 2 + 1)) % self.d_in]
                vals_D[q] = vD
                vals_L[q] = vL
                vals_G[q] = vG
            # energy balancing (L2)
            cD = np.linalg.norm(vals_D) + self._eps
            cL = np.linalg.norm(vals_L) + self._eps
            cG = np.linalg.norm(vals_G) + self._eps
            D[s] = vals_D / cD
            L[s] = vals_L / cL
            G[s] = vals_G / cG
        return D, L, G

    def _micro_fusion_sector(
        self,
        sector: str,
        zeta1: Dict[int, np.ndarray],  # for Z-sector low/high from D/L fused first component
        zeta2: Dict[int, np.ndarray],  # for X-sector from D/L fused second component
        G: Dict[int, np.ndarray],      # for Y-sector from G family
        l: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # returns barPhi arrays per sector (Z, X, Y), each length n_qubits
        n = self.n_qubits
        # decays and stacks-only conditions
        def beta_s(s: int) -> float:
            b = self.beta.get(s, 0.0)
            if s == 6:
                # stacks-only: use but already small
                return b
            if s == 16:
                # stacks-only on even layers
                return b if (l % 2 == 0) else 0.0
            return b

        # build per-sector per-scale contributions
        PhiZ: Dict[int, np.ndarray] = {}
        PhiX: Dict[int, np.ndarray] = {}
        PhiY: Dict[int, np.ndarray] = {}
        for s in [1, 2, 3, 4, 6, 8, 16]:
            if s in zeta1:
                PhiZ[s] = (beta_s(s)) * zeta1[s]
            if s in zeta2:
                PhiX[s] = (beta_s(s)) * zeta2[s]
            if s in G:
                PhiY[s] = (beta_s(s)) * G[s]

        def triad_fuse(Phi: Dict[int, np.ndarray]) -> np.ndarray:
            # low triad: s in [1,2,3]; high triad: s in [4,6,8]
            s_low = [1, 2, 3]
            s_high = [4, 6, 8]
            # assemble Nx3 matrices (columns per scale) with zeros if missing
            Lmat = np.stack([Phi.get(s, np.zeros(n)) for s in s_low], axis=1)
            Hmat = np.stack([Phi.get(s, np.zeros(n)) for s in s_high], axis=1)
            # micro-fusions
            z_low = Lmat @ self.O_low.T  # (n x 3)
            z_high = Hmat @ self.O_high.T
            # combine first components via R_tri and take first output
            combined = np.zeros(n, dtype=float)
            for q in range(n):
                v2 = np.array([z_low[q, 0], z_high[q, 0]], dtype=float)
                combined[q] = (self.R_tri @ v2)[0]
            return combined

        barZ = triad_fuse(PhiZ)
        barX = triad_fuse(PhiX)
        barY = triad_fuse(PhiY)
        return barZ, barX, barY

    def _DL_fused(self, D: Dict[int, np.ndarray], L: Dict[int, np.ndarray], l: int) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        # Cross-family fusion per scale via R_s(l)
        z1: Dict[int, np.ndarray] = {}
        z2: Dict[int, np.ndarray] = {}
        for s in D.keys():
            if s not in L:
                continue
            R = self._rs_matrix(s, l)
            DL = np.stack([D[s], L[s]], axis=1)  # (n,2)
            fused = DL @ R.T
            z1[s] = fused[:, 0]
            z2[s] = fused[:, 1]
        return z1, z2

    def _amplitude_upload(self, x_A: np.ndarray, l: int) -> np.ndarray:
        # L1-balanced, coprime hops per wire
        n = self.n_qubits
        mabs = np.mean(np.abs(x_A)) + self._eps
        hop = ((5 + 2 * l) % self.d_in) or 7
        if hop % 2 == 0:
            hop += 1
        Mtap = 3  # small tap-set
        amps = np.zeros(n, dtype=float)
        for q in range(n):
            base = (q * hop + (l + 1) * 11) % self.d_in
            s = 0.0
            for t in range(Mtap):
                s += x_A[(base + t * hop) % self.d_in]
            amps[q] = (s / Mtap) / mabs
        return amps

    def _build_masks(self, n: int, L: int, l: int, shift: int) -> Tuple[List[int], List[int], List[int]]:
        # exact K=2 over L=3: select wires active except one layer determined by (q+shift) % L
        active = [q for q in range(n) if ((q + shift) % L) != l]
        # split into A and B (equal size as close as possible)
        A = active[::2]
        B = active[1::2]
        # tiny C for trickle (disjoint)
        rem = [q for q in range(n) if q not in A and q not in B]
        dens = max(1, int(round(n / 10.0)))
        C = rem[:dens]
        return A, B, C

    # ------------------------------ circuit ----------------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure correct shape
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.d_in, f"Expected input of shape ({self.d_in},), got {x.shape}"

        n = self.n_qubits
        # logical->physical wire mapping (permutation between layers)
        wire_map: List[int] = list(range(n))

        for l in range(self.layers):
            # family-specific classical pre-transforms
            x_D, x_L, x_G, x_A = self._family_inputs(x, l)
            # per-scale channels (energy-balanced, with anti-aliasing where specified)
            Dch, Lch, Gch = self._build_channels(x_D=x_D, x_L=x_L, x_G=x_G, l=l)
            # cross-family fusion for D/L
            z1, z2 = self._DL_fused(D=Dch, L=Lch, l=l)
            # micro-fusion per sector
            barZ, barX, barY = self._micro_fusion_sector(sector="All", zeta1=z1, zeta2=z2, G=Gch, l=l)

            # per-wire Latin O3 mixing and stack-angle preparation
            PsiZ = np.zeros(n, dtype=float)
            PsiX = np.zeros(n, dtype=float)
            PsiY = np.zeros(n, dtype=float)
            for q in range(n):
                vec = np.array([barZ[q], barX[q], barY[q]], dtype=float)
                psi = self._latin_O3(vec, q=q, l=l)
                PsiZ[q], PsiX[q], PsiY[q] = psi[0], psi[1], psi[2]

            # amplitude upload A_l
            amps = self._amplitude_upload(x_A=x_A, l=l)
            for q in range(n):
                w = wire_map[q]
                qml.RY(phi=self.lambda_A * amps[q], wires=w)

            # axis-twirled stack S_l (apply as native RX/RY/RZ with Psi)
            for q in range(n):
                w = wire_map[q]
                if abs(PsiZ[q]) > 0:
                    qml.RZ(phi=self.gamma_stack * PsiZ[q], wires=w)
                if abs(PsiX[q]) > 0:
                    qml.RX(phi=self.gamma_stack * PsiX[q], wires=w)
                if abs(PsiY[q]) > 0:
                    qml.RY(phi=self.gamma_stack * PsiY[q], wires=w)

            # Prepare echo angles per sector (small scales s in {1,2,3,4})
            small_scales = [1, 2, 3, 4]
            smallZ = np.zeros(n, dtype=float)
            smallX = np.zeros(n, dtype=float)
            smallY = np.zeros(n, dtype=float)
            for s in small_scales:
                b = self.beta.get(s, 0.0)
                if s in z1:
                    smallZ += b * z1[s]
                if s in z2:
                    smallX += b * z2[s]
                if s in Gch:
                    smallY += b * Gch[s]

            # parity angles for s=8 (use fused, energy-balanced linear channels; no extra decays)
            parZ = z1.get(8, np.zeros(n))  # D->Z uses zeta1
            parX = z2.get(8, np.zeros(n))  # L->X uses zeta2
            parY = Gch.get(8, np.zeros(n)) # G->Y

            # tiny s=3 trickle (if enabled)
            trickZ = z1.get(3, np.zeros(n)) if self.use_parity_trickle else np.zeros(n)
            trickX = z2.get(3, np.zeros(n)) if self.use_parity_trickle else np.zeros(n)
            trickY = Gch.get(3, np.zeros(n)) if self.use_parity_trickle else np.zeros(n)

            # chord (coprime) for echoes
            chord = self._coprime_step(n, start=2 * l + 3)

            # Build exact-cover K=2 masks over the 3-layer cycle (l in [0,L-1])
            shiftZ = 1
            shiftX = 2
            shiftY = 3
            AZ, BZ, CZ = self._build_masks(n=n, L=self.layers, l=l, shift=shiftZ)
            AX, BX, CX = self._build_masks(n=n, L=self.layers, l=l, shift=shiftX)
            AY, BY, CY = self._build_masks(n=n, L=self.layers, l=l, shift=shiftY)

            # sector echo-sandwich blocks with echo-split parity (A,B) and optional trickle C
            # sector Z
            self._E_alpha(sector="Z", wire_map=wire_map, chord=chord)
            for q in range(n):
                w = wire_map[q]
                if abs(smallZ[q]) > 0:
                    self._axis_rot(axis="Z", angle=self.gamma_echo * smallZ[q], wire=w)
            # split parity: Z-sector uses X on A, Y on B
            for q in AZ:
                w = wire_map[q]
                self._axis_rot(axis="X", angle=self.gamma_par * parZ[q], wire=w)
            for q in BZ:
                w = wire_map[q]
                self._axis_rot(axis="Y", angle=self.gamma_par * parZ[q], wire=w)
            if self.use_parity_trickle:
                for q in CZ:
                    w = wire_map[q]
                    self._axis_rot(axis="Z", angle=0.25 * self.gamma_par * trickZ[q], wire=w)
            self._E_alpha(sector="Z", wire_map=wire_map, chord=chord)

            # sector X
            self._E_alpha(sector="X", wire_map=wire_map, chord=chord)
            for q in range(n):
                w = wire_map[q]
                if abs(smallX[q]) > 0:
                    self._axis_rot(axis="X", angle=self.gamma_echo * smallX[q], wire=w)
            # split parity: X-sector uses Z on A, Y on B
            for q in AX:
                w = wire_map[q]
                self._axis_rot(axis="Z", angle=self.gamma_par * parX[q], wire=w)
            for q in BX:
                w = wire_map[q]
                self._axis_rot(axis="Y", angle=self.gamma_par * parX[q], wire=w)
            if self.use_parity_trickle:
                for q in CX:
                    w = wire_map[q]
                    self._axis_rot(axis="X", angle=0.25 * self.gamma_par * trickX[q], wire=w)
            self._E_alpha(sector="X", wire_map=wire_map, chord=chord)

            # sector Y
            self._E_alpha(sector="Y", wire_map=wire_map, chord=chord)
            for q in range(n):
                w = wire_map[q]
                if abs(smallY[q]) > 0:
                    self._axis_rot(axis="Y", angle=self.gamma_echo * smallY[q], wire=w)
            # split parity: Y-sector uses X on A, Z on B
            for q in AY:
                w = wire_map[q]
                self._axis_rot(axis="X", angle=self.gamma_par * parY[q], wire=w)
            for q in BY:
                w = wire_map[q]
                self._axis_rot(axis="Z", angle=self.gamma_par * parY[q], wire=w)
            if self.use_parity_trickle:
                for q in CY:
                    w = wire_map[q]
                    self._axis_rot(axis="Y", angle=0.25 * self.gamma_par * trickY[q], wire=w)
            self._E_alpha(sector="Y", wire_map=wire_map, chord=chord)

            # wire permutation Π_l between layers: stride ν_l (coprime to n), sign alternates with l
            nu = self._coprime_step(n, start=3)
            step = nu if (l % 2 == 0) else (n - nu)  # alternating sign
            wire_map = self._permute_stride(wire_map=wire_map, step=step)

        # end of feature map
