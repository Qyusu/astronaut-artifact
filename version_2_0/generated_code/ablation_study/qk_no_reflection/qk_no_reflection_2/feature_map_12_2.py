import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, List, Dict
import math


class HYBO3GivMidHarmKCoverPPQFM(BaseFeatureMap):
    """HYB-O3/Giv MidHarm KCover++ QFM feature map.

    Hybrid sector mixer (Latin O3 and Givens sweeps), mid-harmonic D/L stacks with
    dual-triad micro-fusion, split-axis exact-cover parity at s=8 (optional s=3 microblock),
    and layer-wise coprime stride permutation. Dynamic in n_qubits.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of layers (3-layer cycle recommended). Defaults to 3.
        gamma_stack (float, optional): strength for per-wire axis stack rotations. Defaults to 1.0.
        gamma_echo (float, optional): strength for echo angles from small scales s∈{1,2,3,4}. Defaults to 0.6.
        gamma_par (float, optional): strength for s=8 split-axis parity angles. Defaults to 0.8.
        lambda_A (float, optional): amplitude upload strength (layer RY). Defaults to 0.9.
        seed (Optional[int], optional): RNG seed for deterministic orthogonal transforms. Defaults to 1337.
        use_parity_trickle (bool, optional): enable tiny s=3 parity microblock when Y parity is inactive. Defaults to True.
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

        # per-scale decays (stacks-only tags used in code)
        self.beta: Dict[int, float] = {1: 0.4, 2: 0.7, 3: 0.3, 4: 0.5, 6: 0.25, 8: 0.35, 16: 0.15}

        # Latin O3 selector kappa(q,l) = (a*q + b*l + c) mod 3
        self.kappa_a: int = 2
        self.kappa_b: int = 1
        self.kappa_c: int = 1

        # Givens selector parameters (indices into angle set of size 4)
        self.g_a1: int = 3
        self.g_b1: int = 1
        self.g_c1: int = 2
        self.g_a2: int = 2
        self.g_b2: int = 3
        self.g_c2: int = 1

        # D/L cross-family mixer R_s(l) selection: (a_s*s + b_s*l + c_s) mod 3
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

        # precompute orthonormal transforms (deterministic proxies for SRHT^A/B and DCT-II/IV)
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
        Q, _ = np.linalg.qr(A)
        # enforce det = +1 using numerically stable sign check
        sign, _ = np.linalg.slogdet(Q)
        if sign < 0:
            Q[:, 0] *= -1.0
        return Q.astype(float)

    def _dct_matrix(self, N: int, kind: int = 2) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        if kind == 2:
            for k in range(N):
                alpha = math.sqrt(0.5) if k == 0 else 1.0
                for n in range(N):
                    M[k, n] = math.sqrt(2.0 / N) * alpha * math.cos(math.pi * (n + 0.5) * k / N)
        elif kind == 4:
            for k in range(N):
                for n in range(N):
                    M[k, n] = math.sqrt(2.0 / N) * math.cos(math.pi * (n + 0.5) * (k + 0.5) / N)
        else:
            raise ValueError("Unsupported DCT kind.")
        return M

    def _pick_transform(self, l: int, family: str) -> np.ndarray:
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
        n = len(wire_map)
        odd = [wire_map[i] for i in range(n) if (i % 2 == 1)]
        for w in odd:
            qml.Hadamard(wires=w)
        self._E_Z(wire_map=wire_map, chord=chord)
        for w in odd:
            qml.Hadamard(wires=w)

    def _E_Y(self, wire_map: List[int], chord: int) -> None:
        n = len(wire_map)
        odd = [wire_map[i] for i in range(n) if (i % 2 == 1)]
        for w in odd:
            qml.S(wires=w)
            qml.Hadamard(wires=w)
        self._E_Z(wire_map=wire_map, chord=chord)
        for w in odd:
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
        # zxy: (Z,X,Y)
        k = (self.kappa_a * q + self.kappa_b * l + self.kappa_c) % 3
        Z, X, Y = zxy[0], zxy[1], zxy[2]
        c = 1.0 / math.sqrt(2.0)
        if k == 0:
            Zp = c * (Z + X)
            Xp = c * (X - Z)
            Yp = Y
        elif k == 1:
            Zp = c * (Z + Y)
            Yp = c * (Y - Z)
            Xp = X
        else:
            Xp = c * (X + Y)
            Yp = c * (Y - X)
            Zp = Z
        return np.array([Zp, Xp, Yp], dtype=float)

    def _givens_mixer(self, zxy: np.ndarray, q: int, l: int) -> np.ndarray:
        # Sequential Givens: G_YZ(theta1) then G_XZ(theta2) on vector (Z,X,Y)
        angles = [math.pi / 4.0, -math.pi / 4.0, math.atan(1.0 / math.sqrt(2.0)), -math.atan(1.0 / math.sqrt(2.0))]
        t1 = angles[(self.g_a1 * q + self.g_b1 * l + self.g_c1) % 4]
        t2 = angles[(self.g_a2 * q + self.g_b2 * l + self.g_c2) % 4]
        Z, X, Y = zxy[0], zxy[1], zxy[2]
        # rotate YZ-plane by t1
        c1, s1 = math.cos(t1), math.sin(t1)
        Z, Y = c1 * Z - s1 * Y, s1 * Z + c1 * Y
        # rotate XZ-plane by t2
        c2, s2 = math.cos(t2), math.sin(t2)
        Z, X = c2 * Z - s2 * X, s2 * Z + c2 * X
        return np.array([Z, X, Y], dtype=float)

    def _rs_matrix(self, s: int, l: int) -> np.ndarray:
        sel = (self.rs_a * s + self.rs_b * l + self.rs_c) % 3
        if sel == 0:
            return self.Rp
        if sel == 1:
            return self.Rm
        return self.SW

    # -------------------------- channel builders ------------------------ #
    def _family_inputs(self, x: np.ndarray, l: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        M_D = self._pick_transform(l, family="D")
        M_L = self._pick_transform(l, family="L")
        M_G = self._pick_transform(l, family="G")
        M_A = self._pick_transform(l, family="amp")
        x_D = M_D @ x
        x_L = M_L @ x
        x_G = M_G @ x
        x_A = M_A @ x
        return x_D, x_L, x_G, x_A

    def _scale_index(self, q: int, s: int, l: int, offset: int = 0) -> int:
        hop = (7 * s + 3 * l + 5 + 2 * offset) % self.d_in
        if hop % 2 == 0:
            hop += 1
        if hop <= 0:
            hop = 1
        return (q * hop + (l + 1) * (11 + offset)) % self.d_in

    def _build_channels(self, x_D: np.ndarray, x_L: np.ndarray, x_G: np.ndarray, l: int) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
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
                idxD = self._scale_index(q, s, l, offset=0)
                idxL = self._scale_index((q + 1) % n, s, l, offset=1)
                idxG = self._scale_index((q + 2) % n, s, l, offset=2)
                vD = x_D[idxD]
                vL = x_L[idxL]
                # localized, DC-preserving chirplet-like dual-tile fusion for s=8 (cas-like mix)
                if s == 8:
                    idxG2 = (idxG + (self.d_in // 8)) % self.d_in
                    c0 = math.cos(math.pi / 4.0)
                    s0 = math.sin(math.pi / 4.0)
                    if ((q + l) % 2) == 0:
                        vG = c0 * x_G[idxG] + s0 * x_G[idxG2]
                    else:
                        vG = s0 * x_G[idxG] + c0 * x_G[idxG2]
                else:
                    vG = x_G[idxG]
                if s in self.rho:
                    rho = self.rho[s]
                    vD = vD + rho * x_D[(idxD + (s // 2 + 1)) % self.d_in]
                    vL = vL + rho * x_L[(idxL + (s // 2 + 1)) % self.d_in]
                    vG = vG + rho * x_G[(idxG + (s // 2 + 1)) % self.d_in]
                vals_D[q] = vD
                vals_L[q] = vL
                vals_G[q] = vG
            # energy balancing (L2 norm)
            cD = np.linalg.norm(vals_D) + self._eps
            cL = np.linalg.norm(vals_L) + self._eps
            cG = np.linalg.norm(vals_G) + self._eps
            D[s] = vals_D / cD
            L[s] = vals_L / cL
            G[s] = vals_G / cG
        return D, L, G

    def _DL_fused(self, D: Dict[int, np.ndarray], L: Dict[int, np.ndarray], l: int) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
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

    def _micro_fusion_sector(
        self,
        z1: Dict[int, np.ndarray],  # for Z-sector from fused comp-1
        z2: Dict[int, np.ndarray],  # for X-sector from fused comp-2
        G: Dict[int, np.ndarray],   # for Y-sector from G family
        l: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.n_qubits
        def beta_s(s: int) -> float:
            b = self.beta.get(s, 0.0)
            if s == 16:
                return b if (l % 2 == 0) else 0.0
            return b
        PhiZ: Dict[int, np.ndarray] = {}
        PhiX: Dict[int, np.ndarray] = {}
        PhiY: Dict[int, np.ndarray] = {}
        for s in [1, 2, 3, 4, 6, 8, 16]:
            if s in z1:
                PhiZ[s] = beta_s(s) * z1[s]
            if s in z2:
                PhiX[s] = beta_s(s) * z2[s]
            if s in G:
                PhiY[s] = beta_s(s) * G[s]
        def triad_fuse(Phi: Dict[int, np.ndarray]) -> np.ndarray:
            s_low = [1, 2, 3]
            s_high = [4, 6, 8]
            Lmat = np.stack([Phi.get(s, np.zeros(n)) for s in s_low], axis=1)
            Hmat = np.stack([Phi.get(s, np.zeros(n)) for s in s_high], axis=1)
            z_low = Lmat @ self.O_low.T
            z_high = Hmat @ self.O_high.T
            out = np.zeros(n, dtype=float)
            for q in range(n):
                v2 = np.array([z_low[q, 0], z_high[q, 0]], dtype=float)
                out[q] = (self.R_tri @ v2)[0]
            return out
        barZ = triad_fuse(PhiZ)
        barX = triad_fuse(PhiX)
        barY = triad_fuse(PhiY)
        return barZ, barX, barY

    def _amplitude_upload(self, x_A: np.ndarray, l: int) -> np.ndarray:
        n = self.n_qubits
        mabs = np.mean(np.abs(x_A)) + self._eps
        hop = ((5 + 2 * l) % self.d_in) or 7
        if hop % 2 == 0:
            hop += 1
        Mtap = 3
        amps = np.zeros(n, dtype=float)
        for q in range(n):
            base = (q * hop + (l + 1) * 11) % self.d_in
            s = 0.0
            for t in range(Mtap):
                s += x_A[(base + t * hop) % self.d_in]
            amps[q] = (s / Mtap) / mabs
        return amps

    def _build_masks(self, n: int, L: int, l: int, shift: int) -> Tuple[List[int], List[int], List[int]]:
        # exact cover K=2 over L=3: active all wires except one layer excluded per wire
        active = [q for q in range(n) if ((q + shift) % L) != l]
        A = active[::2]
        B = active[1::2]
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
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.d_in, f"Expected input of shape ({self.d_in},), got {x.shape}"

        n = self.n_qubits
        wire_map: List[int] = list(range(n))

        for l in range(self.layers):
            # family pre-transforms
            x_D, x_L, x_G, x_A = self._family_inputs(x, l)
            # per-scale channels (balanced, anti-aliased where specified)
            Dch, Lch, Gch = self._build_channels(x_D=x_D, x_L=x_L, x_G=x_G, l=l)
            # D/L cross-family fusion
            z1, z2 = self._DL_fused(D=Dch, L=Lch, l=l)
            # sector micro-fusion
            barZ, barX, barY = self._micro_fusion_sector(z1=z1, z2=z2, G=Gch, l=l)

            # hybrid per-wire sector mixer (even l: Givens; odd l: Latin O3)
            PsiZ = np.zeros(n, dtype=float)
            PsiX = np.zeros(n, dtype=float)
            PsiY = np.zeros(n, dtype=float)
            for q in range(n):
                vec = np.array([barZ[q], barX[q], barY[q]], dtype=float)
                if (l % 2) == 0:
                    psi = self._givens_mixer(vec, q=q, l=l)
                else:
                    psi = self._latin_O3(vec, q=q, l=l)
                PsiZ[q], PsiX[q], PsiY[q] = psi[0], psi[1], psi[2]

            # amplitude upload A_l
            amps = self._amplitude_upload(x_A=x_A, l=l)
            for q in range(n):
                w = wire_map[q]
                qml.RY(phi=self.lambda_A * amps[q], wires=w)

            # axis-twirled stack S_l via native axes
            for q in range(n):
                w = wire_map[q]
                if abs(PsiZ[q]) > 0:
                    qml.RZ(phi=self.gamma_stack * PsiZ[q], wires=w)
                if abs(PsiX[q]) > 0:
                    qml.RX(phi=self.gamma_stack * PsiX[q], wires=w)
                if abs(PsiY[q]) > 0:
                    qml.RY(phi=self.gamma_stack * PsiY[q], wires=w)

            # small-scale echo angles s in {1,2,3,4}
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

            # s=8 parity channels (fused linear)
            parZ = z1.get(8, np.zeros(n))
            parX = z2.get(8, np.zeros(n))
            parY = Gch.get(8, np.zeros(n))

            # s=3 trickle channels for parity microblock
            trickZ = z1.get(3, np.zeros(n))
            trickX = z2.get(3, np.zeros(n))
            trickY = Gch.get(3, np.zeros(n))

            # chord for echoes
            chord = self._coprime_step(n, start=2 * l + 3)

            # exact-cover masks (K=2 over L=3) with sector-specific shifts
            AZ, BZ, CZ = self._build_masks(n=n, L=self.layers, l=l, shift=1)
            AX, BX, CX = self._build_masks(n=n, L=self.layers, l=l, shift=2)
            AY, BY, CY = self._build_masks(n=n, L=self.layers, l=l, shift=3)

            # sector Z: echo sandwich + split-axis parity (X on A, Y on B)
            self._E_alpha(sector="Z", wire_map=wire_map, chord=chord)
            for q in range(n):
                w = wire_map[q]
                if abs(smallZ[q]) > 0:
                    self._axis_rot(axis="Z", angle=self.gamma_echo * smallZ[q], wire=w)
            for q in AZ:
                self._axis_rot(axis="X", angle=self.gamma_par * parZ[q], wire=wire_map[q])
            for q in BZ:
                self._axis_rot(axis="Y", angle=self.gamma_par * parZ[q], wire=wire_map[q])
            self._E_alpha(sector="Z", wire_map=wire_map, chord=chord)

            # sector X: echo sandwich + split-axis parity (Z on A, Y on B)
            self._E_alpha(sector="X", wire_map=wire_map, chord=chord)
            for q in range(n):
                w = wire_map[q]
                if abs(smallX[q]) > 0:
                    self._axis_rot(axis="X", angle=self.gamma_echo * smallX[q], wire=w)
            for q in AX:
                self._axis_rot(axis="Z", angle=self.gamma_par * parX[q], wire=wire_map[q])
            for q in BX:
                self._axis_rot(axis="Y", angle=self.gamma_par * parX[q], wire=wire_map[q])
            self._E_alpha(sector="X", wire_map=wire_map, chord=chord)

            # sector Y: echo sandwich + split-axis parity (X on A, Z on B)
            Y_parity_active = (l % 3) != 1  # rotate inactivity; l%3==1 => Y parity inactive
            self._E_alpha(sector="Y", wire_map=wire_map, chord=chord)
            for q in range(n):
                w = wire_map[q]
                if abs(smallY[q]) > 0:
                    self._axis_rot(axis="Y", angle=self.gamma_echo * smallY[q], wire=w)
            if Y_parity_active:
                for q in AY:
                    self._axis_rot(axis="X", angle=self.gamma_par * parY[q], wire=wire_map[q])
                for q in BY:
                    self._axis_rot(axis="Z", angle=self.gamma_par * parY[q], wire=wire_map[q])
            else:
                # inject tiny s=3 parity microblock when Y parity inactive
                if self.use_parity_trickle:
                    scale = 0.25 * self.gamma_par
                    for q in CY:
                        # use Y-axis for microblock on Y-sector
                        self._axis_rot(axis="Y", angle=scale * trickY[q], wire=wire_map[q])
            self._E_alpha(sector="Y", wire_map=wire_map, chord=chord)

            # optional tiny trickle on Z/X sectors as stability tap (kept minimal)
            if self.use_parity_trickle:
                smini = 0.2 * self.gamma_par
                for q in CZ:
                    self._axis_rot(axis="Z", angle=smini * trickZ[q], wire=wire_map[q])
                for q in CX:
                    self._axis_rot(axis="X", angle=smini * trickX[q], wire=wire_map[q])

            # wire permutation Π_l between layers: stride ν_l (coprime), alternating direction
            nu = self._coprime_step(n, start=3)
            step = nu if (l % 2 == 0) else (n - nu)
            wire_map = self._permute_stride(wire_map=wire_map, step=step)

        # end feature map
