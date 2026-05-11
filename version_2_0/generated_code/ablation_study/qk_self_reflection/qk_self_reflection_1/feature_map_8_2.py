import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Dict, Tuple


class DRTriMixLitePPFeatureMap(BaseFeatureMap):
    """DR TriMix-Lite++ (ZZ-only, Bandwidth-Restored, Packed, Edge-Chirped) feature map.

    Two-pass upload (X then Y), deterministic, non-trainable, with packed active blocks.
    Mixers per block: A: circulant CZ (offsets via residue drift), H, B: XY brickwork, H,
    C: ZZ-only with edge-chirp and RX wraps, H. Angles attenuated with layer index, and
    scaled by s(k)=sqrt(k/Q).

    Args:
        n_qubits (int): number of qubits
        attenuation (float, optional): per-layer attenuation lambda in (0,1]. Default 0.93.
        gamma0 (float, optional): base scale for C-layer (ZZ) angles. Default pi/8.
        theta0 (float, optional): base scale for B-layer (XY) angles. Default pi/9.
        epsilon (float, optional): micro-dither amplitude for uploads. Default 0.10.
        chirp (float, optional): edge chirp amplitude for C-layer. Default 0.10.
        chi0 (float, optional): small RX conjugation amplitude for C-layer wraps. Default 0.19.
    """

    def __init__(
        self,
        n_qubits: int,
        attenuation: float = 0.93,
        gamma0: float = float(np.pi / 8.0),
        theta0: float = float(np.pi / 9.0),
        epsilon: float = 0.10,
        chirp: float = 0.10,
        chi0: float = 0.19,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.lam: float = float(attenuation)
        self.gamma0: float = float(gamma0)
        self.theta0: float = float(theta0)
        self.epsilon: float = float(epsilon)
        self.delta_c: float = float(chirp)
        self.chi0: float = float(chi0)

        # fixed constants
        self._phi_golden: float = float((1.0 + np.sqrt(5.0)) / 2.0)
        self._sqrt2: float = float(np.sqrt(2.0))
        self._sqrt3: float = float(np.sqrt(3.0))
        self._sqrt5: float = float(np.sqrt(5.0))
        self._sqrt7: float = float(np.sqrt(7.0))

        # caches for seeds and primes
        self._seed_cache: Dict[Tuple[int, int], Dict[str, object]] = {}
        self._legendre_prime_cache: Dict[int, int] = {}

    # --------------- number theory helpers ---------------
    def _is_prime(self, n: int) -> bool:
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        r = int(np.sqrt(n))
        for k in range(3, r + 1, 2):
            if n % k == 0:
                return False
        return True

    def _next_prime(self, m: int, mod4_eq1: bool = False) -> int:
        p = max(3, m)
        if p % 2 == 0:
            p += 1
        while True:
            cond = self._is_prime(p)
            if mod4_eq1:
                cond = cond and (p % 4 == 1)
            if cond:
                return p
            p += 2

    def _factorize_unique(self, n: int) -> List[int]:
        fac: List[int] = []
        x = n
        p = 2
        while p * p <= x:
            if x % p == 0:
                fac.append(p)
                while x % p == 0:
                    x //= p
            p = 3 if p == 2 else p + 2
        if x > 1:
            fac.append(x)
        return fac

    def _primitive_root(self, p: int) -> int:
        phi = p - 1
        fac = self._factorize_unique(phi)
        for g in range(2, p):
            ok = True
            for q in fac:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    def _quadratic_residues(self, p: int) -> List[int]:
        return sorted({(a * a) % p for a in range(1, p)})

    def _non_residues(self, p: int, residues: List[int]) -> List[int]:
        R = set(residues)
        return [a for a in range(2, p) if a not in R]

    def _prepare_seeds(self, F: int, W: int) -> Dict[str, object]:
        key = (F, W)
        if key in self._seed_cache:
            return self._seed_cache[key]
        p_min = max(5, max(F, self.n_qubits) + 21)
        p0 = self._next_prime(p_min, mod4_eq1=True)
        r = self._primitive_root(p0)
        residues = self._quadratic_residues(p0)
        nonres = self._non_residues(p0, residues)
        m = int(2 if W <= 4 else 3 if W <= 8 else 6)
        A0 = [a for a in residues if a > 1][:m]
        C0 = [c for c in nonres if c > 1][:m]
        if len(A0) < m:
            A0 = (A0 + residues)[:m]
        if len(C0) < m:
            C0 = (C0 + nonres)[:m]
        out = {"p0": p0, "r": r, "A0": A0, "C0": C0, "m": m}
        self._seed_cache[key] = out
        return out

    def _legendre_prime(self, n_min: int) -> int:
        if n_min in self._legendre_prime_cache:
            return self._legendre_prime_cache[n_min]
        p = self._next_prime(max(5, n_min))
        self._legendre_prime_cache[n_min] = p
        return p

    def _legendre_symbol_pm(self, a: int, p: int) -> int:
        if a % p == 0:
            return 1
        ls = pow(a % p, (p - 1) // 2, p)
        return 1 if ls == 1 else -1

    # --------------- utility ---------------
    def _frac(self, z: float) -> float:
        return float(z - np.floor(z))

    def _upload_scales(self, P: str, f: int) -> Tuple[float, float]:
        # returns (alpha_P(f), beta_P(f))
        if P == "X":
            alpha = (np.pi / 2.0) * (0.8 + 0.4 * self._frac(f * self._sqrt2))
            beta = np.pi * (0.8 + 0.4 * self._frac(f * self._sqrt3))
        else:
            alpha = (np.pi / self._sqrt2) * (0.8 + 0.4 * self._frac(f * self._sqrt5))
            beta = (np.pi / self._sqrt3) * (0.8 + 0.4 * self._frac(f * self._sqrt7))
        return float(alpha), float(beta)

    def _degree_cap(self, W: int) -> int:
        return 2 if W <= 8 else 3

    def _offset_set(self, seeds: Dict[str, object], W: int, layer_idx1: int, use_A: bool) -> List[int]:
        # layer_idx1 is 1-based
        p0: int = int(seeds["p0"])  # prime
        r: int = int(seeds["r"])    # primitive root
        m: int = int(seeds["m"])    # count
        seed_list: List[int] = list(seeds["A0"] if use_A else seeds["C0"])  # residues or non-residues
        inv_r = pow(r, p0 - 2, p0)
        r_pos = pow(r, layer_idx1, p0)
        r_neg = pow(inv_r, layer_idx1, p0)
        kcap = self._degree_cap(W)
        S: List[int] = []
        for s0 in seed_list:
            for rv in (r_pos, r_neg):
                s = (rv * s0) % p0
                s_mod = s % W
                if s_mod == 0:
                    continue
                if s_mod not in S:
                    S.append(s_mod)
                    if len(S) >= kcap:
                        return S
        # ensure at least one offset if seeds collide
        if not S and W > 1:
            S = [1]
        return S

    def _apply_adjacent_swap(self, a: int, b: int) -> None:
        # SWAP(a,b) via 3 CNOTs; assumes a and b are adjacent (|a-b|=1)
        qml.CNOT(wires=[a, b])
        qml.CNOT(wires=[b, a])
        qml.CNOT(wires=[a, b])

    def _pack_to_prefix_swaps(self, active: List[int], Q: int) -> List[Tuple[int, int]]:
        # Compute sequence of adjacent swaps to move wires in 'active' to positions 0..|active|-1 (in order)
        # Returns list of (i,i+1) swaps applied (on physical indices)
        swaps: List[Tuple[int, int]] = []
        cur = list(range(Q))
        pos = {w: i for i, w in enumerate(cur)}
        for t, w in enumerate(active):
            i = pos[w]
            while i > t:
                a, b = i - 1, i
                swaps.append((a, b))
                # perform swap in bookkeeping
                cur[a], cur[b] = cur[b], cur[a]
                pos[cur[a]] = a
                pos[cur[b]] = b
                i -= 1
        return swaps

    def _apply_swaps(self, swaps: List[Tuple[int, int]], reverse: bool = False) -> None:
        seq = reversed(swaps) if reverse else swaps
        for a, b in seq:
            self._apply_adjacent_swap(a, b)

    # --------------- mixers on packed block ---------------
    def _apply_A_mixer(self, W: int, offsets: List[int]) -> None:
        if W <= 1:
            return
        for s in offsets:
            for j in range(W):
                j2 = (j + s) % W
                if j2 > j:  # avoid double-apply on same pair
                    qml.CZ(wires=[j, j2])

    def _apply_B_mixer(self, W: int, theta_l: float) -> None:
        if W <= 1:
            return
        # even sublayer
        for j in range(0, W - 1, 2):
            qml.IsingXY(phi=-2.0 * theta_l, wires=[j, j + 1])
        # odd sublayer
        for j in range(1, W - 1, 2):
            qml.IsingXY(phi=-2.0 * theta_l, wires=[j, j + 1])

    def _apply_C_mixer(self, W: int, gamma_l: float, offsets: List[int], layer_idx1: int) -> None:
        if W <= 1:
            return
        # RX conjugation pre
        for j in range(W):
            chi_j = self.chi0 * 2.0 * np.pi * self._frac(j / self._phi_golden)
            qml.RX(phi=chi_j, wires=j)
        # ZZ with edge-chirp and Legendre classes
        P1 = self._next_prime(W + 7)
        for s in offsets:
            leg = self._legendre_symbol_pm(s, P1)
            b_class = 1.0 if leg == 1 else 1.0 / np.sqrt(2.0)
            h = 2.0 * self._frac(s * self._sqrt2 + layer_idx1 * self._sqrt3) - 1.0
            phi_s = 2.0 * gamma_l * b_class * (1.0 + self.delta_c * h)
            for j in range(W):
                j2 = (j + s) % W
                if j2 > j:
                    qml.IsingZZ(phi=phi_s, wires=[j, j2])
        # RX conjugation post (inverse)
        for j in range(W):
            chi_j = self.chi0 * 2.0 * np.pi * self._frac(j / self._phi_golden)
            qml.RX(phi=-chi_j, wires=j)

    # --------------- main circuit ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        F: int = int(x.shape[0])
        Q: int = self.n_qubits
        if F <= 0 or Q <= 0:
            return

        def upload_pass(P: str) -> None:
            L = int(np.ceil(F / Q))
            seeds_cache: Dict[int, Dict[str, object]] = {}
            for ell in range(L):
                layer_idx1 = ell + 1
                # active wires B for this layer (uploads present)
                B_wires: List[int] = [j for j in range(Q) if (ell * Q + j) < F]
                W = len(B_wires)
                if W == 0:
                    continue
                # schedule scales
                s_k = float(np.sqrt(W / Q))
                theta_l = float(self.theta0 * (self.lam ** ell) * s_k)
                gamma_l = float(self.gamma0 * (self.lam ** ell) * s_k)

                # per-feature Legendre primes for dithers
                Pz = self._legendre_prime(F + 17)
                Pr = self._legendre_prime(F + 29)

                # upload on original positions (pre-pack)
                for j in B_wires:
                    f = ell * Q + j
                    x_f = float(x[f])
                    alpha, beta = self._upload_scales(P=P, f=f)
                    sZ = self._legendre_symbol_pm(f + 1, Pz)
                    sR = self._legendre_symbol_pm(2 * (f + 1) + 1, Pr)
                    phi_rz = beta * (1.0 + self.epsilon * sZ) * x_f
                    phi_rp = alpha * (1.0 + self.epsilon * sR) * x_f
                    qml.RZ(phi=phi_rz, wires=j)
                    if P == "X":
                        qml.RX(phi=phi_rp, wires=j)
                    else:
                        qml.RY(phi=phi_rp, wires=j)

                # pack active set to prefix via M^† (as swaps to front)
                swaps = self._pack_to_prefix_swaps(active=B_wires, Q=Q)
                self._apply_swaps(swaps, reverse=False)

                # residue-driven offsets (cached per W)
                if W not in seeds_cache:
                    seeds_cache[W] = self._prepare_seeds(F=F, W=W)
                seeds = seeds_cache[W]
                S_A = self._offset_set(seeds=seeds, W=W, layer_idx1=layer_idx1, use_A=True)
                S_C = self._offset_set(seeds=seeds, W=W, layer_idx1=layer_idx1, use_A=False)

                # TriMix on packed block wires [0..W-1]
                # A mixer
                self._apply_A_mixer(W=W, offsets=S_A)
                for j in range(W):
                    qml.Hadamard(wires=j)
                # B mixer
                self._apply_B_mixer(W=W, theta_l=theta_l)
                for j in range(W):
                    qml.Hadamard(wires=j)
                # C mixer
                self._apply_C_mixer(W=W, gamma_l=gamma_l, offsets=S_C, layer_idx1=layer_idx1)
                for j in range(W):
                    qml.Hadamard(wires=j)

                # unpack via M (reverse swaps)
                self._apply_swaps(swaps, reverse=True)

        # Execute X-pass then Y-pass
        upload_pass("X")
        upload_pass("Y")
