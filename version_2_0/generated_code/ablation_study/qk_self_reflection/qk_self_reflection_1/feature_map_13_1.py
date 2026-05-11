import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt, pi
from typing import Optional, List, Tuple, Dict, Set


class BudgetedPhaseHybridDriftTriMix2CHFeatureMap(BaseFeatureMap):
    """Budgeted-Phase Hybrid-Drift TriMix-2CH with tapered early auxiliary channel.

    Device-agnostic logical design with deterministic twirling, hybrid offsets,
    per-layer phase budgeting, and two-local mixers (A/B/C stack).
    """

    def __init__(
        self,
        n_qubits: int,
        w_log: Optional[int] = None,
        k_offsets: int = 3,
        lambda_decay: float = 0.92,
        theta0: float = np.pi / 9.0,
        gamma0: float = np.pi / 8.0,
        phi_max_z: float = 0.65,
        chi0: float = 0.19,
        eps: float = 0.10,
        epsp: float = 0.06,
        env_eta: float = 0.10,
        c_factor: float = 1.5,
        delta_c: float = 0.10,
        use_dct: bool = True,
    ) -> None:
        """Initialize the TriMix-2CH feature map.

        Args:
            n_qubits (int): number of qubits (physical)
            w_log (Optional[int], optional): logical register width W_log. Defaults to n_qubits.
            k_offsets (int, optional): max offsets per C/A expander layer. Defaults to 3.
            lambda_decay (float, optional): geometric decay for per-layer budgets. Defaults to 0.92.
            theta0 (float, optional): base XY brickwork angle. Defaults to pi/9.
            gamma0 (float, optional): base ZZ/XX budget scale. Defaults to pi/8.
            phi_max_z (float, optional): clamp for ZZ phases. Defaults to 0.65.
            chi0 (float, optional): RX wrapper magnitude coefficient. Defaults to 0.19.
            eps (float, optional): micro-dither for main encoders. Defaults to 0.10.
            epsp (float, optional): micro-dither for auxiliary encoders. Defaults to 0.06.
            env_eta (float, optional): prefilter envelope strength. Defaults to 0.10.
            c_factor (float, optional): safe-prime factor for p0 selection. Defaults to 1.5.
            delta_c (float, optional): correlation dither in phase allocation. Defaults to 0.10.
            use_dct (bool, optional): use DCT-II prefilter (else Hadamard-like). Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # core hyperparameters
        self.w_log: int = int(w_log) if w_log is not None and w_log > 0 else int(n_qubits)
        self.k_offsets: int = int(max(1, k_offsets))
        self.lambda_decay: float = float(lambda_decay)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.phi_max_z: float = float(phi_max_z)
        self.chi0: float = float(chi0)
        self.eps: float = float(eps)
        self.epsp: float = float(epsp)
        self.env_eta: float = float(env_eta)
        self.c_factor: float = float(max(1.3, c_factor))
        self.delta_c: float = float(delta_c)
        self.use_dct: bool = bool(use_dct)

        # fixed constants (not exposed)
        self._phi_golden: float = (1.0 + sqrt(5.0)) / 2.0
        self._phi_max_x: float = self.phi_max_z / self._phi_golden

        # caches for deterministic structures keyed by W_log
        self._dct_cache: Dict[int, np.ndarray] = {}
        self._perm_cache: Dict[int, List[np.ndarray]] = {}
        self._safe_prime_cache: Dict[int, Tuple[int, int, int]] = {}  # W_log -> (p0, primitive_root, nqr_base)
        self._arith_delta_cache: Dict[int, List[int]] = {}

    # ------------- helpers (deterministic primitives) -------------
    @staticmethod
    def _frac(x: np.ndarray) -> np.ndarray:
        return x - np.floor(x)

    def _phys(self, j: int) -> int:
        return j % self.n_qubits

    def _dct2(self, N: int) -> np.ndarray:
        if N not in self._dct_cache:
            n = np.arange(N)
            k = n[:, None]
            mat = np.cos(np.pi / N * (n + 0.5) * k)
            mat *= np.sqrt(2.0 / N)
            mat[0, :] /= np.sqrt(2.0)
            self._dct_cache[N] = mat
        return self._dct_cache[N]

    def _hadamard_like(self, N: int) -> np.ndarray:
        # Orthonormal, deterministic, works for any N (not exact Walsh for non-power-of-two)
        n = np.arange(N)
        k = n[:, None]
        mat = ((-1.0) ** ((k & n) if N & (N - 1) == 0 else ((k * n) % 2)))  # simple Kronecker-style pattern
        mat = mat.astype(float)
        # gram-schmidt-like scaling to unitary columns
        # normalize columns
        col_norms = np.linalg.norm(mat, axis=0, keepdims=True)
        col_norms[col_norms == 0] = 1.0
        mat = mat / col_norms
        return mat

    def _permutation_generators(self, W: int) -> List[np.ndarray]:
        if W in self._perm_cache:
            return self._perm_cache[W]
        idx = np.arange(W)
        # identity
        perms: List[np.ndarray] = [idx.copy()]
        # rotation by r
        r = (W // 3) + 1
        perms.append((idx + r) % W)
        # reflection
        perms.append(idx[::-1].copy())
        # affine j -> a*j + b (mod W), choose a invertible
        a = W - 1 if gcd(W - 1, W) == 1 else (W - 3 if gcd(W - 3, W) == 1 else 1)
        b = 1 % W
        perms.append((a * idx + b) % W)
        self._perm_cache[W] = perms
        return perms

    @staticmethod
    def _prime_factors(n: int) -> List[int]:
        i = 2
        factors = []
        x = n
        while i * i <= x:
            cnt = 0
            while x % i == 0:
                x //= i
                cnt += 1
            if cnt:
                factors.append(i)
            i += 1
        if x > 1:
            factors.append(x)
        return factors

    def _is_prime(self, p: int) -> bool:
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
        # find smallest g with order p-1 mod p
        phi = p - 1
        pf = self._prime_factors(phi)
        for g in range(2, p):
            ok = True
            for q in pf:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    def _safe_prime_data(self, W: int) -> Tuple[int, int, int]:
        # returns (p0, primitive_root, one NQR base)
        if W in self._safe_prime_cache:
            return self._safe_prime_cache[W]
        p = int(np.ceil(self.c_factor * W))
        if p % 2 == 0:
            p += 1
        while True:
            if self._is_prime(p) and (p % 4 == 1) and gcd(p, W) == 1:
                break
            p += 2
        g = self._primitive_root_mod_prime(p)
        # find a quadratic non-residue base (Euler's criterion)
        nqr = 2
        while pow(nqr, (p - 1) // 2, p) == 1:
            nqr += 1
        self._safe_prime_cache[W] = (p, g, nqr)
        return p, g, nqr

    def _arith_deltas(self, W: int) -> List[int]:
        if W in self._arith_delta_cache:
            return self._arith_delta_cache[W]
        deltas = [d for d in range(1, W) if gcd(d, W) == 1]
        if not deltas:
            deltas = [1]
        # deterministically cap for degree control
        cap = min(len(deltas), max(3, min(7, W - 1)))
        deltas = deltas[:cap]
        self._arith_delta_cache[W] = deltas
        return deltas

    def _select_offsets(self, W: int, layer: int) -> List[int]:
        # hybrid candidate pool and greedy max-min circular selection up to k_offsets
        p0, root, nqr_base = self._safe_prime_data(W)
        deltas = self._arith_deltas(W)
        cand: List[int] = []
        # arithmetic
        s_arith = deltas[(layer - 1) % len(deltas)] % W
        if s_arith != 0:
            cand.append(s_arith)
        # QR/NQR residues
        s_qr = pow(root, layer, p0) % W
        if s_qr != 0 and s_qr not in cand:
            cand.append(s_qr)
        s_nqr = (pow(root, layer, p0) * nqr_base) % p0
        s_nqr = s_nqr % W
        if s_nqr != 0 and s_nqr not in cand:
            cand.append(s_nqr)
        # ensure deterministic order
        cand = sorted(cand)

        def weight(s: int) -> float:
            base = 1.0 if gcd(s, W) == 1 else 1.0 / sqrt(2.0)
            h = 2.0 * (self._frac(np.array([s * sqrt(2.0) + layer * sqrt(3.0)]))[0]) - 1.0
            return base * (1.0 + self.delta_c * h)

        chosen: List[int] = []
        if not cand:
            return chosen
        # start with max weight (tie-break by smallest s)
        cand_sorted = sorted(cand, key=lambda s: (-weight(s), s))
        chosen.append(cand_sorted[0])
        # greedy max-min spacing
        def circ_dist(a: int, b: int) -> int:
            d = abs(a - b)
            return min(d, W - d)

        while len(chosen) < min(self.k_offsets, len(cand)):
            best_s = None
            best_key = None
            for s in cand:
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

    # ------------- core embedding utilities -------------
    def _alpha_beta_tables(self, F: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f = np.arange(1, F + 1, dtype=float)
        frac = lambda z: self._frac(z)
        alpha_X = (np.pi / 2.0) * (0.8 + 0.4 * frac(f * sqrt(2.0)))
        beta_X = np.pi * (0.8 + 0.4 * frac(f * sqrt(3.0)))
        alpha_Y = (np.pi / sqrt(2.0)) * (0.8 + 0.4 * frac(f * sqrt(5.0)))
        beta_Y = (np.pi / sqrt(3.0)) * (0.8 + 0.4 * frac(f * sqrt(7.0)))
        return alpha_X, beta_X, alpha_Y, beta_Y

    def _dither_signs(self, F: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = np.arange(F)
        sZ = np.sign(np.cos(2.0 * np.pi * idx * (sqrt(2.0) % 1.0)))
        sR = np.sign(np.sin(2.0 * np.pi * idx * (sqrt(3.0) % 1.0)))
        sA = np.sign(np.cos(2.0 * np.pi * idx * (sqrt(5.0) % 1.0)))
        sZ[sZ == 0] = 1
        sR[sR == 0] = -1
        sA[sA == 0] = 1
        return sZ.astype(float), sR.astype(float), sA.astype(float)

    def _aux_taper(self, L: int, layer: int, which: str) -> float:
        # which in {"X", "Y"}
        L_tap = int(np.ceil(0.25 * L))
        if layer > L_tap:
            return 0.0
        if which == "X":
            base = np.pi / (4.0 * sqrt(6.0))
        else:
            base = np.pi / (4.0 * sqrt(5.0))
        return float(base * (1.0 - (layer - 1) / max(1.0, L_tap)))

    def _pack_and_intra_perms(self, W: int, pass_idx: int, layer: int) -> Tuple[np.ndarray, np.ndarray]:
        perms = self._permutation_generators(W)
        pack = perms[(pass_idx + layer - 1) % len(perms)]
        intra = perms[(2 * pass_idx + layer - 1) % len(perms)]
        return pack, intra

    def _apply_ST_scrambler(self, wire: int, j: int, layer: int, pass_idx: int) -> None:
        # deterministic S/T only on uploaded wires
        if ((j + layer + pass_idx) % 2) == 0:
            qml.PhaseShift(phi=float(np.pi / 2.0), wires=wire)
        elif ((j + 2 * layer) % 3) == 0:
            qml.PhaseShift(phi=float(np.pi / 4.0), wires=wire)

    def _apply_global_H(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    # ------------- main feature map -------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriMix-2CH feature map.
        The input data is a sample with 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (F,), F defaults to 80.
        """
        F = int(x.shape[0])
        W = int(self.w_log)
        pass_list = ["X", "Y"]  # two passes

        # precompute tables
        alpha_X, beta_X, alpha_Y, beta_Y = self._alpha_beta_tables(F)
        sZ, sR, sA = self._dither_signs(F)

        # precompute prefilter bases
        if self.use_dct:
            U_pf = self._dct2(W)
        else:
            U_pf = self._hadamard_like(W)

        # offsets helpers
        p0, root, nqr_base = self._safe_prime_data(W)  # ensures caching
        deltas = self._arith_deltas(W)
        _ = (p0, root, nqr_base, deltas)  # silence linters

        # process passes
        for p_idx, P in enumerate(pass_list):
            L_P = int(np.ceil(F / W))
            L_tap = int(np.ceil(0.25 * L_P))

            for layer in range(1, L_P + 1):
                base = (layer - 1) * W
                n_active = int(min(W, max(0, F - base)))

                # slice and pad
                x_slice = np.zeros(W, dtype=float)
                if n_active > 0:
                    x_slice[:n_active] = x[base : base + n_active]

                # prefilter y = U * D_env * x_slice
                k_idx = np.arange(W)
                gk = np.cos(2.0 * np.pi * (k_idx + 0.5) / max(1, W))
                y_env = (1.0 + self.env_eta * gk) * x_slice
                y = U_pf @ y_env

                # pack and intra permutations
                pack_perm, intra_perm = self._pack_and_intra_perms(W=W, pass_idx=p_idx, layer=layer)
                # reorder y for intra-window permutation (skip-upload respects active count)
                y_perm = y.copy()
                y_perm = y_perm[intra_perm]

                # Embedding (skip-upload beyond active features)
                for j in range(W):
                    pos = int(intra_perm[j])
                    if pos >= n_active:
                        continue
                    fidx = base + pos
                    if fidx >= F:
                        continue
                    phys_w = self._phys(int(pack_perm[j]))
                    yj = float(y_perm[j])

                    if P == "X":
                        z_ang = float(beta_X[fidx - 1] * (1.0 + self.eps * sZ[fidx - 1]) * yj)
                        x_ang = float(alpha_X[fidx - 1] * (1.0 + self.eps * sR[fidx - 1]) * yj)
                        aux = self._aux_taper(L=L_P, layer=layer, which="X")
                        qml.RZ(phi=z_ang, wires=phys_w)
                        qml.RX(phi=x_ang, wires=phys_w)
                        if aux != 0.0:
                            a_ang = float(aux * (1.0 + self.epsp * sA[fidx - 1]) * yj)
                            qml.RY(phi=a_ang, wires=phys_w)
                    else:  # P == "Y"
                        z_ang = float(beta_Y[fidx - 1] * (1.0 + self.eps * sZ[fidx - 1]) * yj)
                        y_ang = float(alpha_Y[fidx - 1] * (1.0 + self.eps * sR[fidx - 1]) * yj)
                        aux = self._aux_taper(L=L_P, layer=layer, which="Y")
                        qml.RZ(phi=z_ang, wires=phys_w)
                        qml.RY(phi=y_ang, wires=phys_w)
                        if aux != 0.0:
                            a_ang = float(aux * (1.0 + self.epsp * sA[fidx - 1]) * yj)
                            qml.RX(phi=a_ang, wires=phys_w)

                    # deterministic S/T scrambler
                    self._apply_ST_scrambler(wire=phys_w, j=j, layer=layer, pass_idx=p_idx)

                # A-mixer (CZ expanders over selected offsets)
                S_off = self._select_offsets(W=W, layer=layer)
                k_sel = max(1, len(S_off))
                used_pairs: Set[Tuple[int, int]] = set()
                # cap degree for A to at most 2 offsets deterministically
                S_A = S_off[: min(len(S_off), min(2, self.k_offsets))]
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

                # B-mixer (XY brickwork, even/odd)
                used_pairs.clear()
                theta = float(self.theta0 * (self.lambda_decay ** (layer - 1)) * np.sqrt(k_sel / max(1, W)))
                start = (layer + p_idx) % 2
                for jj in range(start, W - 1, 2):
                    a = self._phys(int(pack_perm[jj]))
                    b = self._phys(int(pack_perm[jj + 1]))
                    if a == b:
                        continue
                    pair = (min(a, b), max(a, b))
                    if pair in used_pairs:
                        continue
                    used_pairs.add(pair)
                    if theta != 0.0:
                        qml.IsingXX(phi=theta, wires=[a, b])
                        qml.IsingYY(phi=theta, wires=[a, b])

                # H layer
                self._apply_global_H()

                # C-mixer with budget allocation and wrappers
                # per-layer phase budget
                phi_budget = float(2.0 * self.gamma0 * (self.lambda_decay ** (layer - 1)) * np.sqrt(k_sel / max(1, W)))
                # weights
                ws = []
                for s in S_off:
                    base = 1.0 if gcd(s, W) == 1 else 1.0 / sqrt(2.0)
                    h = 2.0 * (self._frac(np.array([s * sqrt(2.0) + layer * sqrt(3.0)]))[0]) - 1.0
                    ws.append(base * (1.0 + self.delta_c * h))
                wsum = float(np.sum(ws)) if ws else 1.0
                phiZ = []
                phiX = []
                for w_s in ws:
                    share = float(w_s / wsum) * phi_budget
                    phiZ.append(float(min(share, self.phi_max_z)))
                    phiX.append(float(min(share, self._phi_max_x)))

                # U_chi wrappers
                chi = self.chi0 * 2.0 * np.pi * self._frac(np.arange(W, dtype=float) / self._phi_golden)
                for j in range(W):
                    a = self._phys(int(pack_perm[j]))
                    if chi[j] != 0.0:
                        qml.RX(phi=float(chi[j]), wires=a)

                used_pairs.clear()
                if (layer % 2) == 0:
                    # even layers -> ZZ axis inside C
                    for s_idx, s in enumerate(S_off):
                        phi_s = phiZ[s_idx] if s_idx < len(phiZ) else 0.0
                        if phi_s == 0.0:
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
                            qml.IsingZZ(phi=float(phi_s), wires=[a, b])
                else:
                    # odd layers -> XX axis via global H conjugation
                    self._apply_global_H()
                    for s_idx, s in enumerate(S_off):
                        phi_s = phiX[s_idx] if s_idx < len(phiX) else 0.0
                        if phi_s == 0.0:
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
                            qml.IsingZZ(phi=float(phi_s), wires=[a, b])
                    self._apply_global_H()

                # U_chi dagger
                for j in range(W):
                    a = self._phys(int(pack_perm[j]))
                    if chi[j] != 0.0:
                        qml.RX(phi=float(-chi[j]), wires=a)

                # trailing H to close block
                self._apply_global_H()
