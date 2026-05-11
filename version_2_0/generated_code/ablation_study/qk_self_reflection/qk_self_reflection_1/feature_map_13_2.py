import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt, pi
from typing import Optional, List, Tuple, Dict, Set


class DualPrimeHybridGreedyTriMixEarly2CHFeatureMap(BaseFeatureMap):
    """Dual-Prime Hybrid-Greedy TriMix-Early2CH feature map.

    Logical, device-agnostic TriMix(A/B/C) with dual-prime hybrid offsets, greedy
    max-min edge selection, linear spectral embeddings, per-layer phase budget,
    and sparse YY spice on odd layers. All encodings are linear in prefiltered inputs.
    """

    def __init__(
        self,
        n_qubits: int,
        w_log: Optional[int] = 16,
        stride: Optional[int] = None,
        k_offsets: int = 3,
        lambda_decay: float = 0.92,
        theta0: float = np.pi / 9.0,
        gamma0: float = np.pi / 8.0,
        phi_max_z: float = 0.60,
        chi0: float = 0.18,
        env_eta: float = 0.10,
        use_dct: bool = True,
        cX: float = 1.5,
        cY: float = 1.7,
        deg_A: int = 2,
        yy_spice_scale: float = 0.6,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of physical qubits
            w_log (Optional[int], optional): logical register width W. Defaults to 16.
            stride (Optional[int], optional): window stride r (≤ W). Defaults to W//2.
            k_offsets (int, optional): max offsets per layer (degree cap). Defaults to 3.
            lambda_decay (float, optional): geometric decay for budgets/brickwork. Defaults to 0.92.
            theta0 (float, optional): base XY brickwork angle. Defaults to pi/9.
            gamma0 (float, optional): base ZZ/XX/YY budget scale. Defaults to pi/8.
            phi_max_z (float, optional): clamp for ZZ phases. Defaults to 0.60.
            chi0 (float, optional): RX wrapper magnitude coefficient. Defaults to 0.18.
            env_eta (float, optional): prefilter envelope strength. Defaults to 0.10.
            use_dct (bool, optional): use DCT-II prefilter (else Walsh/Hadamard-like). Defaults to True.
            cX (float, optional): safe prime factor for X-pass. Defaults to 1.5.
            cY (float, optional): safe prime factor for Y-pass. Defaults to 1.7.
            deg_A (int, optional): degree cap (offset count) for A-block CZ expanders. Defaults to 2.
            yy_spice_scale (float, optional): fraction of φ_X used for YY spice on odd layers. Defaults to 0.6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # core hyperparameters
        self.w_log: int = int(w_log) if w_log is not None and w_log > 0 else 16
        self.stride: int = int(stride) if stride is not None and stride > 0 else max(1, self.w_log // 2)
        self.k_offsets: int = int(max(1, k_offsets))
        self.lambda_decay: float = float(lambda_decay)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.phi_max_z: float = float(phi_max_z)
        self.chi0: float = float(chi0)
        self.env_eta: float = float(env_eta)
        self.use_dct: bool = bool(use_dct)
        self.cX: float = float(max(1.3, cX))
        self.cY: float = float(max(1.3, cY))
        self.deg_A: int = int(max(1, deg_A))
        self.yy_spice_scale: float = float(yy_spice_scale)

        # derived constants
        self._phi_golden: float = (1.0 + sqrt(5.0)) / 2.0
        self._phi_max_x: float = self.phi_max_z / self._phi_golden
        self._phi_max_y: float = self._phi_max_x

        # caches
        self._dct_cache: Dict[int, np.ndarray] = {}
        self._perm_cache: Dict[int, List[np.ndarray]] = {}
        self._safe_prime_cache: Dict[Tuple[int, str], Tuple[int, int]] = {}  # (W, pass) -> (p0, primitive)
        self._arith_delta_cache: Dict[Tuple[int, str], List[int]] = {}
        self._qr_nqr_cache: Dict[int, Tuple[List[int], List[int]]] = {}

    # ---------------- utilities ----------------
    def _phys(self, j: int) -> int:
        return j % self.n_qubits

    @staticmethod
    def _frac(x: np.ndarray) -> np.ndarray:
        return x - np.floor(x)

    def _dct2(self, N: int) -> np.ndarray:
        if N in self._dct_cache:
            return self._dct_cache[N]
        n = np.arange(N)
        k = n[:, None]
        mat = np.cos(np.pi / N * (n + 0.5) * k)
        mat *= np.sqrt(2.0 / N)
        mat[0, :] /= np.sqrt(2.0)
        self._dct_cache[N] = mat
        return mat

    def _walsh_like(self, N: int) -> np.ndarray:
        # Use Walsh-Hadamard for powers of two; otherwise fall back to DCT
        if N & (N - 1) == 0:
            # recursive construction
            H = np.array([[1.0]])
            m = 1
            while m < N:
                H = np.block([[H, H], [H, -H]])
                m *= 2
            H = H / np.sqrt(N)
            return H
        return self._dct2(N)

    @staticmethod
    def _prime_factors(n: int) -> List[int]:
        i = 2
        factors = []
        x = n
        while i * i <= x:
            if x % i == 0:
                factors.append(i)
                while x % i == 0:
                    x //= i
            i += 1
        if x > 1:
            factors.append(x)
        return factors

    @staticmethod
    def _is_prime(p: int) -> bool:
        if p <= 1:
            return False
        if p <= 3:
            return True
        if p % 2 == 0 or p % 3 == 0:
            return False
        i = 5
        while i * i <= p:
            if p % i == 0 or p % (i + 2) == 0:
                return False
            i += 6
        return True

    def _primitive_root_mod_prime(self, p: int) -> int:
        phi = p - 1
        PF = self._prime_factors(phi)
        for g in range(2, p):
            ok = True
            for q in PF:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    def _safe_prime(self, W: int, P: str) -> Tuple[int, int]:
        key = (W, P)
        if key in self._safe_prime_cache:
            return self._safe_prime_cache[key]
        c = self.cX if P == "X" else self.cY
        p = int(np.ceil(c * W))
        if p % 2 == 0:
            p += 1
        while True:
            if self._is_prime(p) and (p % 4 == 1) and gcd(p, W) == 1:
                break
            p += 2
        g = self._primitive_root_mod_prime(p)
        self._safe_prime_cache[key] = (p, g)
        return p, g

    def _qr_nqr(self, p: int) -> Tuple[List[int], List[int]]:
        if p in self._qr_nqr_cache:
            return self._qr_nqr_cache[p]
        residues = set()
        for a in range(1, p):
            residues.add((a * a) % p)
        residues.discard(0)
        qr = sorted(list(residues))
        allset = set(range(1, p))
        nqr = sorted(list(allset - residues))
        self._qr_nqr_cache[p] = (qr, nqr)
        return qr, nqr

    def _arith_deltas(self, W: int, P: str) -> List[int]:
        key = (W, P)
        if key in self._arith_delta_cache:
            return self._arith_delta_cache[key]
        deltas = [d for d in range(1, W) if gcd(d, W) == 1]
        if not deltas:
            deltas = [1]
        cap = min(len(deltas), max(3, min(7, W - 1)))
        deltas = deltas[:cap]
        self._arith_delta_cache[key] = deltas
        return deltas

    def _permutation_generators(self, W: int) -> List[np.ndarray]:
        if W in self._perm_cache:
            return self._perm_cache[W]
        idx = np.arange(W)
        perms: List[np.ndarray] = [idx.copy()]  # identity
        # rotation by r
        r = (W // 3) + 1
        perms.append((idx + r) % W)
        # reflection
        perms.append(idx[::-1].copy())
        # affine j -> a*j + b mod W with a invertible
        a = W - 1 if gcd(W - 1, W) == 1 else (W - 3 if gcd(W - 3, W) == 1 else 1)
        b = 1 % W
        perms.append((a * idx + b) % W)
        self._perm_cache[W] = perms
        return perms

    def _pack_and_intra(self, W: int, pass_idx: int, layer: int) -> Tuple[np.ndarray, np.ndarray]:
        perms = self._permutation_generators(W)
        pack = perms[(pass_idx + layer - 1) % len(perms)]
        intra = perms[(2 * pass_idx + 3 * layer - 2) % len(perms)]
        return pack, intra

    def _select_offsets(self, W: int, P: str, layer: int) -> List[int]:
        # dual-prime hybrid candidate pool + greedy max-min selection
        p0, root = self._safe_prime(W, P)
        deltas = self._arith_deltas(W, P)
        delta = deltas[(layer - 1) % len(deltas)]
        qr, nqr = self._qr_nqr(p0)
        # evenly spaced seeds
        def pick_seeds(pool: List[int], m: int) -> List[int]:
            if not pool:
                return []
            step = max(1, len(pool) // m)
            out = pool[::step][:m]
            return out if out else pool[:m]
        A0 = pick_seeds(qr, 3)
        C0 = pick_seeds(nqr, 3)

        cand: Set[int] = set()
        rL = pow(root, layer, p0)
        rLm = pow(root, (p0 - 1 - (layer % (p0 - 1))) % (p0 - 1), p0)
        shift = (layer * delta) % p0

        for a in A0:
            for sign_r in (rL, rLm):
                z = (sign_r * a) % p0
                cand.add(z % W)
                cand.add((z + shift) % p0 % W)
                cand.add((z - shift) % p0 % W)
        for c in C0:
            for sign_r in (rL, rLm):
                z = (sign_r * c) % p0
                cand.add(z % W)
        cand.discard(0)
        cand_list = sorted(list(cand))

        def h_func(s: int, l: int) -> float:
            return 2.0 * (self._frac(np.array([s * sqrt(2.0) + l * sqrt(3.0)]))[0]) - 1.0
        def weight(s: int) -> float:
            base = 1.0 if gcd(s, W) == 1 else 1.0 / sqrt(2.0)
            return base * (1.0 + 0.10 * h_func(s, layer))

        if not cand_list:
            return []
        chosen: List[int] = []
        cand_sorted = sorted(cand_list, key=lambda s: (-weight(s), s))
        chosen.append(cand_sorted[0])

        def circ_dist(a: int, b: int) -> int:
            d = abs(a - b)
            return min(d, W - d)

        while len(chosen) < min(self.k_offsets, len(cand_list)):
            best_s = None
            best_key = None
            for s in cand_list:
                if s in chosen:
                    continue
                mind = min(circ_dist(s, t) for t in chosen)
                key = (mind, weight(s), -s)
                if best_key is None or key > best_key:
                    best_key = key
                    best_s = s
            if best_s is None:
                break
            chosen.append(best_s)
        return chosen

    def _apply_global_H(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    # ---------------- main feature map ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        F = int(x.shape[0])
        W = int(self.w_log)
        r = int(self.stride)
        # number of windows (overlapping)
        T = int(np.ceil(max(1, F - W) / max(1, r)) + 1)
        passes = ["X", "Y"]

        # prefilter matrix
        U_pf = self._dct2(W) if self.use_dct else self._walsh_like(W)

        # deterministic permutations
        _ = self._permutation_generators(W)

        # fixed embedding constants (linear, non-trainable)
        alpha0_X = np.pi / 2.0
        beta0_X = np.pi
        alpha0_Y = np.pi / sqrt(2.0)
        beta0_Y = np.pi / sqrt(3.0)

        for p_idx, P in enumerate(passes):
            L_P = T
            L_tap = int(np.ceil(0.25 * L_P))

            for layer in range(1, L_P + 1):
                start = (layer - 1) * r
                # slice and pad to W
                x_slice = np.zeros(W, dtype=float)
                if start < F:
                    end = min(F, start + W)
                    n_active = end - start
                    x_slice[:n_active] = x[start:end]
                else:
                    n_active = 0

                # linear prefilter y = U_pf * D_env * x_slice
                k_idx = np.arange(W)
                gk = np.cos(2.0 * np.pi * (k_idx + 0.5) / max(1, W))
                y = (1.0 + self.env_eta * gk) * x_slice
                y = U_pf @ y

                # packing and intra-window permutation
                pack_perm, intra_perm = self._pack_and_intra(W=W, pass_idx=p_idx, layer=layer)
                y_perm = y[intra_perm]

                # Embedding (strictly linear angles in y)
                for j in range(W):
                    if j >= n_active:
                        continue
                    phys_w = self._phys(int(pack_perm[j]))
                    yj = float(y_perm[j])
                    if P == "X":
                        qml.RZ(phi=float(beta0_X * yj), wires=phys_w)
                        qml.RX(phi=float(alpha0_X * yj), wires=phys_w)
                    else:
                        qml.RZ(phi=float(beta0_Y * yj), wires=phys_w)
                        qml.RY(phi=float(alpha0_Y * yj), wires=phys_w)

                # Early auxiliary channel (single designated logical wire)
                if layer <= L_tap:
                    aux_amp_base_X = np.pi / (4.0 * sqrt(6.0))
                    aux_amp_base_Y = np.pi / (4.0 * sqrt(5.0))
                    taper = (1.0 - (layer - 1) / max(1.0, L_tap))
                    j_aux = 0  # designated auxiliary logical wire
                    y_aux = float(y_perm[j_aux]) if j_aux < len(y_perm) else 0.0
                    phys_aux = self._phys(int(pack_perm[j_aux]))
                    if P == "X":
                        qml.RY(phi=float(aux_amp_base_X * taper * y_aux), wires=phys_aux)
                    else:
                        qml.RX(phi=float(aux_amp_base_Y * taper * y_aux), wires=phys_aux)

                # Offset selection (dual-prime hybrid + greedy)
                S_off = self._select_offsets(W=W, P=P, layer=layer)
                k_sel = max(1, len(S_off))

                # A-block: CZ expanders with degree cap deg_A
                used_pairs: Set[Tuple[int, int]] = set()
                S_A = S_off[: min(len(S_off), self.deg_A)]
                for s in S_A:
                    for j in range(W):
                        a = self._phys(int(pack_perm[j]))
                        b = self._phys(int(pack_perm[(j + s) % W]))
                        if a == b:
                            continue
                        pair = (min(a, b), max(a, b))
                        if pair in used_pairs:
                            continue
                        used_pairs.add(pair)
                        qml.CZ(wires=[a, b])

                # H layer
                self._apply_global_H()

                # B-block: XY brickwork (even/odd)
                used_pairs.clear()
                thetaB = float(self.theta0 * (self.lambda_decay ** (layer - 1)) * np.sqrt(k_sel / max(1, W)))
                start_parity = (layer + p_idx) % 2
                for jj in range(start_parity, W - 1, 2):
                    a = self._phys(int(pack_perm[jj]))
                    b = self._phys(int(pack_perm[jj + 1]))
                    if a == b:
                        continue
                    pair = (min(a, b), max(a, b))
                    if pair in used_pairs:
                        continue
                    used_pairs.add(pair)
                    if thetaB != 0.0:
                        qml.IsingXX(phi=thetaB, wires=[a, b])
                        qml.IsingYY(phi=thetaB, wires=[a, b])

                # H layer
                self._apply_global_H()

                # C-block: per-layer budget allocation and axis schedule
                phi_budget = float(2.0 * self.gamma0 * (self.lambda_decay ** (layer - 1)) * np.sqrt(k_sel / max(1, W)))
                # weights for allocation (deterministic, data-agnostic)
                ws = []
                for s in S_off:
                    base = 1.0 if gcd(s, W) == 1 else 1.0 / sqrt(2.0)
                    h = 2.0 * (self._frac(np.array([s * sqrt(2.0) + layer * sqrt(3.0)]))[0]) - 1.0
                    ws.append(base * (1.0 + 0.10 * h))
                wsum = float(np.sum(ws)) if ws else 1.0
                phiZ = []
                phiX = []
                phiY = []
                for w_s in ws:
                    share = float(w_s / wsum) * phi_budget
                    phiZ.append(float(min(share, self.phi_max_z)))
                    capX = self._phi_max_x
                    capY = self._phi_max_y
                    phiX.append(float(min(share, capX)))
                    phiY.append(float(min(self.yy_spice_scale * share, capY)))

                # RX wrappers U_chi
                chi = self.chi0 * 2.0 * np.pi * self._frac(np.arange(W, dtype=float) / self._phi_golden)
                for j in range(W):
                    a = self._phys(int(pack_perm[j]))
                    if chi[j] != 0.0:
                        qml.RX(phi=float(chi[j]), wires=a)

                used_pairs.clear()
                if (layer % 2) == 0:
                    # even layers -> ZZ axis
                    for s_idx, s in enumerate(S_off):
                        ang = phiZ[s_idx] if s_idx < len(phiZ) else 0.0
                        if ang == 0.0:
                            continue
                        for j in range(W):
                            a = self._phys(int(pack_perm[j]))
                            b = self._phys(int(pack_perm[(j + s) % W]))
                            if a == b:
                                continue
                            pair = (min(a, b), max(a, b))
                            if pair in used_pairs:
                                continue
                            used_pairs.add(pair)
                            qml.IsingZZ(phi=float(ang), wires=[a, b])
                else:
                    # odd layers -> XX base + sparse YY spice
                    for s_idx, s in enumerate(S_off):
                        angX = phiX[s_idx] if s_idx < len(phiX) else 0.0
                        angY = phiY[s_idx] if s_idx < len(phiY) else 0.0
                        if angX == 0.0 and angY == 0.0:
                            continue
                        for j in range(W):
                            a = self._phys(int(pack_perm[j]))
                            b = self._phys(int(pack_perm[(j + s) % W]))
                            if a == b:
                                continue
                            pair = (min(a, b), max(a, b))
                            if pair in used_pairs:
                                continue
                            used_pairs.add(pair)
                            if angX != 0.0:
                                qml.IsingXX(phi=float(angX), wires=[a, b])
                            # YY spice every 4th layer (mod 4 == 1) for odd layers
                            if (layer % 4) == 1 and angY != 0.0:
                                qml.IsingYY(phi=float(angY), wires=[a, b])

                # U_chi dagger
                for j in range(W):
                    a = self._phys(int(pack_perm[j]))
                    if chi[j] != 0.0:
                        qml.RX(phi=float(-chi[j]), wires=a)

                # trailing H to close block
                self._apply_global_H()
