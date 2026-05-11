import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Tuple, Optional
import pennylane as qml


class O3Z8MGK2SRMFQFM(BaseFeatureMap):
    """O3-45 Twirl + ZeroS8 MG-K2 with Scale-Rotor Micro-Fusion feature map.

    Dynamic with respect to number of qubits; defaults tuned for 10-qubit simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 6,
        gamma_stack: float = 1.15,
        gamma_par_z: float = 1.20,
        gamma_par_x: float = 1.10,
        gamma_par_y: float = 0.90,
        lambda_amp: float = 0.75,
        seed: int = 1337,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            depth (int): number of layers (multiple of 3 recommended)
            gamma_stack (float): strength for stack rotations
            gamma_par_z (float): parity strength in Z sector
            gamma_par_x (float): parity strength in X sector
            gamma_par_y (float): parity strength in Y sector
            lambda_amp (float): amplitude upload strength for RY
            seed (int): random seed for deterministic orthonormal transforms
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

        # O3 selection parameters κ(q,l)=(a q + b l + c) mod 3
        self._o3_a: int = 2
        self._o3_b: int = 3
        self._o3_c: int = 1
        # Scale-rotor row index parameters κ_scale(q,l)=(a' q + b' l + c') mod 3
        self._sr_a: int = 1
        self._sr_b: int = 2
        self._sr_c: int = 0

        # Fixed β coefficients for stack scales
        self._beta_stack_default: Dict[int, float] = {1: 0.40, 2: 0.70, 4: 0.50, 16: 0.15}
        self._beta_stack_Y8: float = 0.35  # β^{stk}_{Y,8}
        self._rho_alias: Dict[int, float] = {8: 0.30, 16: 0.25}

        # Echo small-scale weights (s in {1,2,3,4}) if used inside masks
        self._beta_echo: Dict[int, float] = {1: 0.45, 2: 0.35, 3: 0.08, 4: 0.25}

        # Orthonormal triad rows for scale-rotor micro-fusion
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

    # ------------------------- core API -------------------------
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

        # Layer loop
        for l in range(self.depth):
            # 1) Pre-transforms per family
            x_D = self._pretransform(x=x, layer=l, family="D")
            x_L = self._pretransform(x=x, layer=l, family="L")
            x_G = self._pretransform(x=x, layer=l, family="G")
            x_A = self._pretransform(x=x, layer=l, family="amp")

            # 2) Build per-wire scale stacks and micro-fusion
            # Low scales s in {1,2,4}; s=8 (Z/X zero), Y gets 0.35; optional s=16 on even l
            low_scales = [1, 2, 4]
            use_s16 = (l % 2 == 0)

            # Prepare containers
            phiZ_low = np.zeros((n, 3), dtype=float)
            phiX_low = np.zeros((n, 3), dtype=float)
            phiY_low = np.zeros((n, 3), dtype=float)
            phiY_s8 = np.zeros(n, dtype=float)

            for q in range(n):
                # Cross-family fusions for low scales
                low_vals_Z = []
                low_vals_X = []
                low_vals_Y = []
                for idx_s, s in enumerate(low_scales):
                    yD = self._scale_pool(x_f=x_D, layer=l, scale=s, q=q, family="D")
                    yL = self._scale_pool(x_f=x_L, layer=l, scale=s, q=q, family="L")
                    zeta1, zeta2 = self._fuse_DL(yD=yD, yL=yL, layer=l, scale=s)
                    beta_s = self._beta_stack_default[s]
                    low_vals_Z.append(beta_s * zeta1)
                    low_vals_X.append(beta_s * zeta2)
                    # Y uses G channel at low scales
                    yG = self._scale_pool(x_f=x_G, layer=l, scale=s, q=q, family="G")
                    low_vals_Y.append(beta_s * yG)

                # s=8: Z/X zero; Y from chirplet cas fusion
                phiY_s8[q] = self._beta_stack_Y8 * self._chirplet_s8(x_g=x_G, layer=l, q=q)

                # s=16 stacks on even layers for Z/X
                if use_s16:
                    yD16 = self._scale_pool(x_f=x_D, layer=l, scale=16, q=q, family="D")
                    yL16 = self._scale_pool(x_f=x_L, layer=l, scale=16, q=q, family="L")
                    z1_16, z2_16 = self._fuse_DL(yD=yD16, yL=yL16, layer=l, scale=16)
                    phiZ_16 = self._beta_stack_default[16] * z1_16
                    phiX_16 = self._beta_stack_default[16] * z2_16
                else:
                    phiZ_16 = 0.0
                    phiX_16 = 0.0

                # Scale-rotor micro-fusion (row selected by κ_scale coordinated with O3 plane)
                kappa_o3 = (self._o3_a * q + self._o3_b * l + self._o3_c) % 3
                kappa_sr = (self._sr_a * q + self._sr_b * l + self._sr_c) % 3
                row = self._select_triad_row(kappa_o3=kappa_o3, kappa_sr=kappa_sr)

                vZ = np.array(low_vals_Z)
                vX = np.array(low_vals_X)
                vY = np.array(low_vals_Y)
                barZ = float(row @ vZ) + 0.0  # no s=8 in Z
                barX = float(row @ vX) + 0.0  # no s=8 in X
                barY = float(row @ vY) + float(phiY_s8[q])

                # O3 45-degree plane rotation on (Z,X,Y)
                psi = self._o3_mix(np.array([barZ, barX, barY]), kappa=kappa_o3)
                phiZ_low[q, :] = np.array(low_vals_Z)
                phiX_low[q, :] = np.array(low_vals_X)
                phiY_low[q, :] = np.array(low_vals_Y)

                # Stacks S_l: basis-twirled RZ after O3 mix (3 components)
                for i in range(3):
                    angle = self._clip_angle(self.gamma_stack * float(psi[i]))
                    B_tag = self._basis_twirled_tag(q=q, l=l, i=i)
                    self._basis_enter(tag=B_tag, wire=q)
                    qml.RZ(phi=angle, wires=q)
                    self._basis_exit(tag=B_tag, wire=q)

                # Optional: add small s=16 effect directly into stacks for Z/X
                if use_s16:
                    # distribute as a light Z-then-X composite via basis twirl
                    angle_z = self._clip_angle(0.5 * self.gamma_stack * float(phiZ_16))
                    angle_x = self._clip_angle(0.5 * self.gamma_stack * float(phiX_16))
                    qml.Hadamard(wires=q)
                    qml.RZ(phi=angle_x, wires=q)
                    qml.Hadamard(wires=q)
                    qml.RZ(phi=angle_z, wires=q)

            # 3) Parity masks with echo sandwiches per sector (strict s=8 for ν)
            # Precompute ν^α at s=8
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

            # Apply sectors Z, X, Y (order chosen to match spec M_Y M_X M_Z around stacks)
            self._apply_parity_sector(alpha="Z", layer=l, nu=nuZ)
            self._apply_parity_sector(alpha="X", layer=l, nu=nuX)
            self._apply_parity_sector(alpha="Y", layer=l, nu=nuY)

            # 4) Amplitude upload A_l (balanced RY)
            for q in range(n):
                angA = self._amplitude_angle(x_amp=x_A, layer=l, q=q)
                if abs(angA) > 1e-12:
                    qml.RY(phi=angA, wires=q)

    # ------------------------- helpers: classical processing -------------------------
    def _build_linear_transforms(self, N: int) -> None:
        rng = np.random.default_rng(self.seed + 17 * N)
        # Orthonormal SRHT-like (via QR of random ±1 matrix for determinism)
        A = rng.choice([-1.0, 1.0], size=(N, N))
        B = rng.choice([-1.0, 1.0], size=(N, N))
        Qa, _ = np.linalg.qr(A)
        Qb, _ = np.linalg.qr(B)
        self._cache_transforms["SRHTA"] = Qa
        self._cache_transforms["SRHTB"] = Qb
        # DCT-II and DCT-IV orthonormal matrices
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
            # Orthonormal DCT-II
            for k in range(N):
                ck = math.sqrt(1.0 / (4.0 * N)) if k == 0 else math.sqrt(1.0 / (2.0 * N))
                for n in range(N):
                    M[k, n] = math.sqrt(2.0) * ck * math.cos(math.pi * (n + 0.5) * k / N)
        else:
            # Orthonormal DCT-IV
            s = math.sqrt(2.0 / N)
            for k in range(N):
                for n in range(N):
                    M[k, n] = s * math.cos(math.pi * (n + 0.5) * (k + 0.5) / N)
        return M

    def _scale_pool(self, x_f: np.ndarray, layer: int, scale: int, q: int, family: str, alias: bool = False) -> float:
        # Window size inversely proportional to scale and qubit count, min 1
        N = x_f.shape[0]
        n = self.n_qubits
        w = max(1, int(math.ceil(N / float(n * scale))))
        hop = self._family_hop(family=family, layer=layer)
        base = (q * hop + 7 * layer) % N
        val0 = 0.0
        for t in range(w):
            val0 += float(x_f[(base + t) % N])
        val0 /= math.sqrt(float(w))
        if alias and scale in self._rho_alias:
            shift = max(1, w // 2)
            val1 = 0.0
            for t in range(w):
                val1 += float(x_f[(base + shift + t) % N])
            val1 /= math.sqrt(float(w))
            val0 = (val0 + self._rho_alias[scale] * val1)
        return val0

    def _family_hop(self, family: str, layer: int) -> int:
        # coprime hops for deterministic coverage
        base = {"D": 3, "L": 5, "G": 7, "amp": 9}
        n = self.n_qubits
        step = base.get(family, 3) + 2 * (layer % 3)
        # ensure coprime to n
        for h in range(step, step + 2 * n):
            if math.gcd(h, n) == 1:
                return h
        return 1

    def _fuse_DL(self, yD: float, yL: float, layer: int, scale: int) -> Tuple[float, float]:
        # 2x2 orthonormal mixers: R+, R-, swap, chosen per (layer+scale)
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
        # Local cas-chirplet dual tile fusion around index tied to q
        N = x_g.shape[0]
        n = self.n_qubits
        center = (q * self._family_hop("G", layer) + 11 * layer) % N
        # window length tied to s=8
        Lw = max(4, int(math.ceil(N / float(8 * n))) * 4)
        wsum = 0.0
        csum = 0.0
        ssum = 0.0
        f = (N / 16.0)  # frequency ~ N/(2*s)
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
        # orthogonal tile mix (45°)
        return float((csum + ssum) / math.sqrt(2.0))

    def _select_triad_row(self, kappa_o3: int, kappa_sr: int) -> np.ndarray:
        # Coordinate row with O3 plane
        if kappa_o3 == 0:  # ZX
            idx = 1  # emphasize s=1,2 discrimination
        elif kappa_o3 == 1:  # ZY
            idx = 0
        else:  # XY
            idx = 2
        # small deterministic dither by kappa_sr
        idx = (idx + kappa_sr) % 3
        return self._triad_rows[idx]

    def _o3_mix(self, vec: np.ndarray, kappa: int) -> np.ndarray:
        # 3x3 rotation: 45° in ZX, ZY, or XY plane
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

    def _basis_twirled_tag(self, q: int, l: int, i: int) -> str:
        # Deterministic schedule in {H, SH}
        return "H" if ((q + 2 * l + i) % 2 == 0) else "SH"

    def _basis_enter(self, tag: str, wire: int) -> None:
        if tag == "H":
            qml.Hadamard(wires=wire)
        else:  # SH
            qml.S(wires=wire)
            qml.Hadamard(wires=wire)

    def _basis_exit(self, tag: str, wire: int) -> None:
        if tag == "H":
            qml.Hadamard(wires=wire)
        else:  # (SH)† = H S†
            qml.Hadamard(wires=wire)
            qml.adjoint(qml.S)(wires=wire)

    def _clip_angle(self, a: float) -> float:
        # Keep angles in a moderate range
        return float(max(-np.pi, min(np.pi, a)))

    # ------------------------- helpers: graph + masks -------------------------
    def _build_graph_and_masks(self) -> None:
        n = self.n_qubits
        L = self.depth
        # chord hop schedule per sector (coprime hops cycling)
        cop = self._coprimes
        if not cop:
            cop = [1]
        for alpha in ("Z", "X", "Y"):
            self._sigma_hop[alpha] = [cop[(l + (0 if alpha == "Z" else (1 if alpha == "X" else 2))) % len(cop)] for l in range(L)]

        # entangler pairs per layer per sector
        self._entangler_pairs = {"Z": [], "X": [], "Y": []}
        for alpha in ("Z", "X", "Y"):
            for l in range(L):
                sigma = self._sigma_hop[alpha][l]
                pairs_set = set()
                for q in range(n):
                    a = q
                    for d in (1, 2, sigma):
                        b = (q + d) % n
                        if a != b:
                            p = (min(a, b), max(a, b))
                            pairs_set.add(p)
                pairs = sorted(list(pairs_set))
                self._entangler_pairs[alpha].append(pairs)

        # K=2 masks per layer per sector using additive coprime-hop scans with constraints
        self._masks = {"Z": [], "X": [], "Y": []}
        for alpha in ("Z", "X", "Y"):
            cov = [0] * n  # coverage per 3-layer cycle
            for l in range(L):
                if l % 3 == 0:
                    cov = [0] * n
                masks_layer: Dict[str, List[int]] = {"A": [], "B": [], "A2": [], "B2": []}
                sigma = self._sigma_hop[alpha][l]
                hop = self._scan_hop(alpha=alpha, layer=l)
                starts = [((3 * l + 5) % n), ((7 * l + 3) % n)]
                # Build two masks sequentially
                for mk in range(2):
                    sel: List[int] = []
                    used = set()
                    q0 = starts[mk]
                    q = q0
                    target = math.ceil(n / 2)
                    it = 0
                    while len(sel) < target and it < 5 * n:
                        ok = (cov[q] < 2)
                        if ok:
                            neis = { (q - 1) % n, (q - 2) % n, (q + 1) % n, (q + 2) % n, (q + sigma) % n }
                            ok = all((v not in used) for v in neis) and (q not in used)
                        if ok:
                            sel.append(q)
                            used.add(q)
                            cov[q] += 1
                        q = (q + hop) % n
                        it += 1
                    # split into A/B by parity for orthogonal axes
                    Aset = [w for w in sel if (w % 2 == 0)]
                    Bset = [w for w in sel if (w % 2 == 1)]
                    if mk == 0:
                        masks_layer["A"] = Aset
                        masks_layer["B"] = Bset
                    else:
                        masks_layer["A2"] = Aset
                        masks_layer["B2"] = Bset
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

    # ------------------------- helpers: parity + echoes -------------------------
    def _apply_parity_sector(self, alpha: str, layer: int, nu: np.ndarray) -> None:
        # Two active masks per layer
        masks = self._masks[alpha][layer]
        for keyA, keyB in (("A", "B"), ("A2", "B2")):
            A = masks[keyA]
            B = masks[keyB]
            if not A and not B:
                continue
            # Echo sandwich E_α [rotations] E_α
            self._echo_enter(alpha=alpha, layer=layer)
            for q in A:
                self._axis_rotate(alpha=alpha, subset="A", angle=self._clip_angle(self.gamma_par[alpha] * float(nu[q])), wire=q)
            for q in B:
                self._axis_rotate(alpha=alpha, subset="B", angle=self._clip_angle(self.gamma_par[alpha] * float(nu[q])), wire=q)
            self._echo_exit(alpha=alpha, layer=layer)

    def _axis_rotate(self, alpha: str, subset: str, angle: float, wire: int) -> None:
        # Split axes inside one echo: Z-sector: X on A, Y on B; X-sector: Z on A, Y on B; Y-sector: Z on A, X on B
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
        # Basis pre-rotation on odd wires for X and Y sectors
        if alpha == "X":
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
        elif alpha == "Y":
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.S(wires=q)
                    qml.Hadamard(wires=q)
        # Entanglers
        for (a, b) in self._entangler_pairs[alpha][layer]:
            qml.CZ(wires=(a, b))

    def _echo_exit(self, alpha: str, layer: int) -> None:
        # Entanglers again
        for (a, b) in self._entangler_pairs[alpha][layer]:
            qml.CZ(wires=(a, b))
        # Undo basis on odd wires
        if alpha == "X":
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
        elif alpha == "Y":
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.Hadamard(wires=q)
                    qml.adjoint(qml.S)(wires=q)

    # ------------------------- helpers: amplitude upload -------------------------
    def _amplitude_angle(self, x_amp: np.ndarray, layer: int, q: int) -> float:
        N = x_amp.shape[0]
        n = self.n_qubits
        hop = self._family_hop(family="amp", layer=layer)
        base = (q * hop + 13 * layer) % N
        step = max(1, N // max(1, n))
        idxs = [(base + k * step) % N for k in range(3)]
        w = np.array([0.50, 0.30, 0.20], dtype=float)
        vals = x_amp[idxs]
        # center around ~0 via subtracting 0.5 mean, L1 balance by absolute weights
        s = float(w @ (vals - 0.5))
        return self._clip_angle(self.lambda_amp * s)
