import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Tuple, Optional
import pennylane as qml


class O3Z8MGK2PCSDQFM(BaseFeatureMap):
    """O3-45 Twirl + Decoupled-s8 + MultiGraph-K2 + Plane-Coupled Scale Dither feature map.

    Dynamic w.r.t. qubit count. Defaults tuned for 10-qubit noiseless simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 9,
        gamma_stack: float = 1.10,
        gamma_par_z: float = 1.20,
        gamma_par_x: float = 1.05,
        gamma_par_y: float = 0.95,
        lambda_amp: float = 0.75,
        seed: int = 1337,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            depth (int): number of layers (multiple of 3 recommended)
            gamma_stack (float): strength for stack rotations after O3 mix
            gamma_par_z (float): parity strength in Z sector
            gamma_par_x (float): parity strength in X sector
            gamma_par_y (float): parity strength in Y sector
            lambda_amp (float): amplitude upload strength for RY
            seed (int): seed for deterministic orthonormal pre-transforms
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.gamma_stack: float = float(gamma_stack)
        self.gamma_par: Dict[str, float] = {
            "Z": float(gamma_par_z),
            "X": float(gamma_par_x),
            "Y": float(gamma_par_y),
        }
        self.lambda_amp: float = float(lambda_amp)
        self.seed: int = int(seed)

        # Latin O3 selector κ(q,l)=(a q + b l + c) mod 3
        self._o3_a: int = 2
        self._o3_b: int = 3
        self._o3_c: int = 1
        # Plane-coupled scale dither κ_scale(q,l)=(a' q + b' l + c') mod 3
        self._sr_a: int = 1
        self._sr_b: int = 2
        self._sr_c: int = 0

        # Fixed β coefficients for stacks
        self._beta_stack_default: Dict[int, float] = {1: 0.40, 2: 0.70, 4: 0.50, 16: 0.15}
        self._beta_stack_Y8: float = 0.35  # keep s=8 only for Y stack
        self._rho_alias: Dict[int, float] = {8: 0.30, 16: 0.25}  # half-stride anti-aliasing

        # Orthonormal triad for scale micro-fusion over s in {1,2,4}
        self._triad_rows: List[np.ndarray] = [
            np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
            np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0),
            np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0),
        ]

        # Internal caches (built lazily by input length N)
        self._N: Optional[int] = None
        self._cache_transforms: Dict[str, np.ndarray] = {}
        self._masks: Dict[str, List[Dict[str, List[int]]]] = {}
        self._entangler_pairs: Dict[str, List[List[Tuple[int, int]]]] = {}
        self._sigma_hop: Dict[str, List[int]] = {}
        self._coprimes: List[int] = self._compute_coprimes(self.n_qubits)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n: int = self.n_qubits
        N: int = int(x.shape[0])
        if self._N != N:
            self._build_linear_transforms(N)
            self._build_graph_and_masks()
            self._N = N

        for l in range(self.depth):
            # Pre-transforms per family
            x_D = self._pretransform(x=x, layer=l, family="D")
            x_L = self._pretransform(x=x, layer=l, family="L")
            x_G = self._pretransform(x=x, layer=l, family="G")
            x_A = self._pretransform(x=x, layer=l, family="amp")

            # Stacks with plane-coupled scale dither (PCSD)
            use_s16 = (l % 2 == 0)
            for q in range(n):
                # ZX/ZY/XY plane index via Latin rule
                kappa_o3 = (self._o3_a * q + self._o3_b * l + self._o3_c) % 3
                plane = ["ZX", "ZY", "XY"][kappa_o3]
                kappa_sr = (self._sr_a * q + self._sr_b * l + self._sr_c) % 3

                # Low scales s in {1,2,4}
                low_scales = [1, 2, 4]
                vZ = []
                vX = []
                vY = []
                for s in low_scales:
                    yD = self._scale_pool(x_f=x_D, layer=l, scale=s, q=q, family="D")
                    yL = self._scale_pool(x_f=x_L, layer=l, scale=s, q=q, family="L")
                    z1, z2 = self._fuse_DL(yD=yD, yL=yL, layer=l, scale=s)
                    beta_s = self._beta_stack_default[s]
                    vZ.append(beta_s * z1)
                    vX.append(beta_s * z2)
                    yG = self._scale_pool(x_f=x_G, layer=l, scale=s, q=q, family="G")
                    vY.append(beta_s * yG)

                # s=8: only Y stack contributes
                phiY_s8 = self._beta_stack_Y8 * self._chirplet_s8(x_g=x_G, layer=l, q=q)

                # s=16 stacks for Z/X on even layers only
                if use_s16:
                    yD16 = self._scale_pool(x_f=x_D, layer=l, scale=16, q=q, family="D", alias=True)
                    yL16 = self._scale_pool(x_f=x_L, layer=l, scale=16, q=q, family="L", alias=True)
                    z1_16, z2_16 = self._fuse_DL(yD=yD16, yL=yL16, layer=l, scale=16)
                    phiZ_16 = self._beta_stack_default[16] * z1_16
                    phiX_16 = self._beta_stack_default[16] * z2_16
                else:
                    phiZ_16 = 0.0
                    phiX_16 = 0.0

                # Plane-coupled row selection per sector
                rowZ = self._pcsd_row(plane=plane, sector="Z", kappa_sr=kappa_sr)
                rowX = self._pcsd_row(plane=plane, sector="X", kappa_sr=kappa_sr)
                rowY = self._pcsd_row(plane=plane, sector="Y", kappa_sr=kappa_sr)

                barZ = float(rowZ @ np.array(vZ)) + 0.0
                barX = float(rowX @ np.array(vX)) + 0.0
                barY = float(rowY @ np.array(vY)) + float(phiY_s8)

                # O3 45-degree rotation on (Z,X,Y)
                psi = self._o3_mix(vec=np.array([barZ, barX, barY]), kappa=kappa_o3)

                # Basis-twirled stacks: three RZ with deterministic {H, SH} wraps
                sign_l = -1.0 if (l % 2 == 1) else 1.0  # alternating sign Π_l
                for i in range(3):
                    angle = self._clip_angle(sign_l * self.gamma_stack * float(psi[i]))
                    tag = self._basis_twirled_tag(q=q, l=l, i=i)
                    self._basis_enter(tag=tag, wire=q)
                    qml.RZ(phi=angle, wires=q)
                    self._basis_exit(tag=tag, wire=q)

                # Light s=16 contribution through extra small RZ in Hadamard frame
                if use_s16:
                    a_z = self._clip_angle(0.5 * self.gamma_stack * float(phiZ_16))
                    a_x = self._clip_angle(0.5 * self.gamma_stack * float(phiX_16))
                    qml.Hadamard(wires=q)
                    qml.RZ(phi=a_x, wires=q)
                    qml.Hadamard(wires=q)
                    qml.RZ(phi=a_z, wires=q)

            # Strict s=8 parity sources
            nuZ = np.zeros(n, dtype=float)
            nuX = np.zeros(n, dtype=float)
            nuY = np.zeros(n, dtype=float)
            for q in range(n):
                yD8 = self._scale_pool(x_f=x_D, layer=l, scale=8, q=q, family="D", alias=True)
                yL8 = self._scale_pool(x_f=x_L, layer=l, scale=8, q=q, family="L", alias=True)
                z1_8, z2_8 = self._fuse_DL(yD=yD8, yL=yL8, layer=l, scale=8)
                nuZ[q] = float(z1_8)
                nuX[q] = float(z2_8)
                nuY[q] = float(self._chirplet_s8(x_g=x_G, layer=l, q=q))

            # Parity sectors: E_α [split-axis rotations] E_α applied in order M_Y, M_X, M_Z
            self._apply_parity_sector(alpha="Y", layer=l, nu=nuY)
            self._apply_parity_sector(alpha="X", layer=l, nu=nuX)
            self._apply_parity_sector(alpha="Z", layer=l, nu=nuZ)

            # Amplitude upload
            for q in range(n):
                angA = self._amplitude_angle(x_amp=x_A, layer=l, q=q)
                if abs(angA) > 1e-12:
                    qml.RY(phi=angA, wires=q)

    # ------------------------- classical helpers -------------------------
    def _build_linear_transforms(self, N: int) -> None:
        rng = np.random.default_rng(self.seed + 31 * N)
        A = rng.choice([-1.0, 1.0], size=(N, N))
        B = rng.choice([-1.0, 1.0], size=(N, N))
        Qa, _ = np.linalg.qr(A)
        Qb, _ = np.linalg.qr(B)
        self._cache_transforms["SRHTA"] = Qa
        self._cache_transforms["SRHTB"] = Qb
        self._cache_transforms["DCT2"] = self._dct_matrix(N=N, kind=2)
        self._cache_transforms["DCT4"] = self._dct_matrix(N=N, kind=4)

    def _pretransform(self, x: np.ndarray, layer: int, family: str) -> np.ndarray:
        if family in ("D", "G", "amp"):
            M = self._cache_transforms["SRHTA"] if (layer % 2 == 0) else self._cache_transforms["SRHTB"]
        elif family == "L":
            M = self._cache_transforms["DCT2"] if (layer % 2 == 0) else self._cache_transforms["DCT4"]
        else:
            M = np.eye(x.shape[0])
        return M @ x

    def _dct_matrix(self, N: int, kind: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        if kind == 2:
            for k in range(N):
                ck = math.sqrt(1.0 / (4.0 * N)) if k == 0 else math.sqrt(1.0 / (2.0 * N))
                for n in range(N):
                    M[k, n] = math.sqrt(2.0) * ck * math.cos(math.pi * (n + 0.5) * k / N)
        else:
            s = math.sqrt(2.0 / N)
            for k in range(N):
                for n in range(N):
                    M[k, n] = s * math.cos(math.pi * (n + 0.5) * (k + 0.5) / N)
        return M

    def _family_hop(self, family: str, layer: int) -> int:
        n = self.n_qubits
        base = {"D": 3, "L": 5, "G": 7, "amp": 9}.get(family, 3) + (layer % 3)
        for h in range(base, base + 2 * n):
            if math.gcd(h, n) == 1:
                return h
        return 1

    def _scale_pool(self, x_f: np.ndarray, layer: int, scale: int, q: int, family: str, alias: bool = False) -> float:
        N = x_f.shape[0]
        n = self.n_qubits
        w = max(1, int(math.ceil(N / float(n * scale))))
        hop = self._family_hop(family=family, layer=layer)
        base = (q * hop + 7 * layer) % N
        acc0 = 0.0
        for t in range(w):
            acc0 += float(x_f[(base + t) % N])
        acc0 /= math.sqrt(float(w))
        if alias and scale in self._rho_alias:
            shift = max(1, w // 2)
            acc1 = 0.0
            for t in range(w):
                acc1 += float(x_f[(base + shift + t) % N])
            acc1 /= math.sqrt(float(w))
            acc0 = (acc0 + self._rho_alias[scale] * acc1)
        return acc0

    def _fuse_DL(self, yD: float, yL: float, layer: int, scale: int) -> Tuple[float, float]:
        c = s = 1.0 / math.sqrt(2.0)
        mode = (layer + scale) % 3
        if mode == 0:  # R+
            z1 = c * (yD + yL)
            z2 = c * (yD - yL)
        elif mode == 1:  # R-
            z1 = c * (yD - yL)
            z2 = c * (yD + yL)
        else:  # swap
            z1, z2 = (yL, yD)
        return float(z1), float(z2)

    def _chirplet_s8(self, x_g: np.ndarray, layer: int, q: int) -> float:
        N = x_g.shape[0]
        n = self.n_qubits
        center = (q * self._family_hop("G", layer) + 11 * layer) % N
        Lw = max(4, int(math.ceil(N / float(8 * n))) * 4)
        wsum = 0.0
        csum = 0.0
        ssum = 0.0
        f = (N / 16.0)
        for t in range(-Lw // 2, Lw // 2):
            j = (center + t) % N
            win = math.exp(-0.5 * (t / max(1.0, Lw / 6.0)) ** 2)
            phase = 2.0 * math.pi * (t / max(1.0, N)) * f
            csum += float(x_g[j]) * math.cos(phase) * win
            ssum += float(x_g[j]) * math.sin(phase) * win
            wsum += win
        if wsum > 0.0:
            csum /= math.sqrt(wsum)
            ssum /= math.sqrt(wsum)
        return float((csum + ssum) / math.sqrt(2.0))

    def _o3_mix(self, vec: np.ndarray, kappa: int) -> np.ndarray:
        c = s = 1.0 / math.sqrt(2.0)
        Z, X, Y = float(vec[0]), float(vec[1]), float(vec[2])
        if kappa == 0:  # ZX plane
            Zp = c * Z + s * X
            Xp = -s * Z + c * X
            Yp = Y
        elif kappa == 1:  # ZY plane
            Zp = c * Z + s * Y
            Yp = -s * Z + c * Y
            Xp = X
        else:  # XY plane
            Xp = c * X + s * Y
            Yp = -s * X + c * Y
            Zp = Z
        return np.array([Zp, Xp, Yp], dtype=float)

    def _pcsd_row(self, plane: str, sector: str, kappa_sr: int) -> np.ndarray:
        # Base mapping: emphasize s in {1,2} for plane axes, {2,4} for the off-plane sector.
        if plane == "ZX":
            base_idx = 2 if sector in ("Z", "X") else 1  # r3 for {1,2} vs 4; r2 for 2 over 1
            sign = 1.0 if sector in ("Z", "X") else -1.0  # flip r2 to favor s2 over s1
        elif plane == "ZY":
            base_idx = 2 if sector in ("Z", "Y") else 1
            sign = 1.0 if sector in ("Z", "Y") else -1.0
        else:  # XY
            base_idx = 2 if sector in ("X", "Y") else 1
            sign = 1.0 if sector in ("X", "Y") else -1.0
        idx = (base_idx + kappa_sr) % 3
        row = self._triad_rows[idx]
        if idx == 1:
            row = sign * row
        return row

    def _basis_twirled_tag(self, q: int, l: int, i: int) -> str:
        return "H" if ((q + 2 * l + i) % 2 == 0) else "SH"

    def _basis_enter(self, tag: str, wire: int) -> None:
        if tag == "H":
            qml.Hadamard(wires=wire)
        else:
            qml.S(wires=wire)
            qml.Hadamard(wires=wire)

    def _basis_exit(self, tag: str, wire: int) -> None:
        if tag == "H":
            qml.Hadamard(wires=wire)
        else:
            qml.Hadamard(wires=wire)
            qml.adjoint(qml.S)(wires=wire)

    def _clip_angle(self, a: float) -> float:
        return float(max(-np.pi, min(np.pi, a)))

    # ------------------------- graph + masks -------------------------
    def _build_graph_and_masks(self) -> None:
        n = self.n_qubits
        L = self.depth
        cop = self._coprimes if self._coprimes else [1]
        for alpha in ("Z", "X", "Y"):
            self._sigma_hop[alpha] = [cop[(l + (0 if alpha == "Z" else (1 if alpha == "X" else 2))) % len(cop)] for l in range(L)]

        self._entangler_pairs = {"Z": [], "X": [], "Y": []}
        for alpha in ("Z", "X", "Y"):
            for l in range(L):
                sigma = self._sigma_hop[alpha][l]
                pairs_set = set()
                for q in range(n):
                    for d in (1, 2, sigma):
                        a = q
                        b = (q + d) % n
                        if a != b:
                            pairs_set.add((min(a, b), max(a, b)))
                pairs = sorted(list(pairs_set))
                self._entangler_pairs[alpha].append(pairs)

        # Build K=2 masks with constraints per 3-layer cycle
        self._masks = {"Z": [], "X": [], "Y": []}
        for alpha in ("Z", "X", "Y"):
            coverage = [0] * n
            for l in range(L):
                if l % 3 == 0:
                    coverage = [0] * n
                masks_layer: Dict[str, List[int]] = {"A": [], "B": [], "A2": [], "B2": []}
                sigma = self._sigma_hop[alpha][l]
                hop = self._scan_hop(alpha=alpha, layer=l)
                starts = [((3 * l + 5) % n), ((7 * l + 3) % n)]
                for mk in range(2):
                    sel: List[int] = []
                    used = set()
                    q = starts[mk]
                    target = math.ceil(n / 2)
                    it = 0
                    while len(sel) < target and it < 5 * n:
                        ok = (coverage[q] < 2)
                        if ok:
                            neis = {(q - 1) % n, (q - 2) % n, (q + 1) % n, (q + 2) % n, (q + sigma) % n}
                            ok = all((v not in used) for v in neis) and (q not in used)
                        if ok:
                            sel.append(q)
                            used.add(q)
                            coverage[q] += 1
                        q = (q + hop) % n
                        it += 1
                    Aset = [w for w in sel if (w % 2 == 0)]
                    Bset = [w for w in sel if (w % 2 == 1)]
                    if mk == 0:
                        masks_layer["A"], masks_layer["B"] = Aset, Bset
                    else:
                        masks_layer["A2"], masks_layer["B2"] = Aset, Bset
                self._masks[alpha].append(masks_layer)

    def _scan_hop(self, alpha: str, layer: int) -> int:
        n = self.n_qubits
        base = {"Z": 3, "X": 4, "Y": 5}[alpha] + (layer % 3)
        for h in range(base, base + 2 * n):
            if math.gcd(h, n) == 1:
                return h
        return 1

    def _compute_coprimes(self, n: int) -> List[int]:
        return [k for k in range(3, max(3, n)) if math.gcd(k, n) == 1]

    # ------------------------- parity sectors and echoes -------------------------
    def _apply_parity_sector(self, alpha: str, layer: int, nu: np.ndarray) -> None:
        masks = self._masks[alpha][layer]
        for keyA, keyB in (("A", "B"), ("A2", "B2")):
            A = masks[keyA]
            B = masks[keyB]
            if not A and not B:
                continue
            self._echo_enter(alpha=alpha, layer=layer)
            for q in A:
                self._axis_rotate(alpha=alpha, subset="A", angle=self._clip_angle(self.gamma_par[alpha] * float(nu[q])), wire=q)
            for q in B:
                self._axis_rotate(alpha=alpha, subset="B", angle=self._clip_angle(self.gamma_par[alpha] * float(nu[q])), wire=q)
            self._echo_exit(alpha=alpha, layer=layer)

    def _axis_rotate(self, alpha: str, subset: str, angle: float, wire: int) -> None:
        if alpha == "Z":
            if subset == "A":
                qml.RX(phi=angle, wires=wire)
            else:
                qml.RY(phi=angle, wires=wire)
        elif alpha == "X":
            if subset == "A":
                qml.RZ(phi=angle, wires=wire)
            else:
                qml.RY(phi=angle, wires=wire)
        else:  # Y
            if subset == "A":
                qml.RZ(phi=angle, wires=wire)
            else:
                qml.RX(phi=angle, wires=wire)

    def _echo_enter(self, alpha: str, layer: int) -> None:
        if alpha == "X":
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
        elif alpha == "Y":
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.S(wires=q)
                    qml.Hadamard(wires=q)
        for (a, b) in self._entangler_pairs[alpha][layer]:
            qml.CZ(wires=(a, b))

    def _echo_exit(self, alpha: str, layer: int) -> None:
        for (a, b) in self._entangler_pairs[alpha][layer]:
            qml.CZ(wires=(a, b))
        if alpha == "X":
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
        elif alpha == "Y":
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
                    qml.adjoint(qml.S)(wires=q)

    # ------------------------- amplitude upload -------------------------
    def _amplitude_angle(self, x_amp: np.ndarray, layer: int, q: int) -> float:
        N = x_amp.shape[0]
        n = self.n_qubits
        hop = self._family_hop(family="amp", layer=layer)
        base = (q * hop + 13 * layer) % N
        step = max(1, N // max(1, n))
        idxs = [(base + k * step) % N for k in range(3)]
        w = np.array([0.50, 0.30, 0.20], dtype=float)
        vals = x_amp[idxs]
        s = float(w @ (vals - 0.5))  # L1-balanced around zero
        return self._clip_angle(self.lambda_amp * s)
