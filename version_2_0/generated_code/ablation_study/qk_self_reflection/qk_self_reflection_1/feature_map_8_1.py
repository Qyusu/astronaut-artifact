import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple, List


class DualAxisDRTriMixFeatureMap(BaseFeatureMap):
    """DualAxis-DR TriMix (Bandwidth-Restored, Packed, Chirped) feature map.

    Core backbone per packed block: A: CZ expander -> H -> B: XY brickwork -> H ->
    C: alternating ZZ/XX with dual-axis RX conjugations -> H.

    Non-trainable, deterministic, depth-attenuated, residue-offset with micro-dither and chirp.
    Works with any number of qubits; defaults tuned for Q=10.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of TriMix macro-layers (repetitions). Defaults to 3.
        gamma0 (float, optional): base scale for X/Y uploads. Defaults to np.pi/8.
        theta0 (float, optional): base scale for Z uploads/Ising ZZ. Defaults to np.pi/9.
        attenuation (float, optional): per-depth attenuation lambda in (0,1]. Defaults to 0.93.
        epsilon (float, optional): Legendre micro-dither amplitude. Defaults to 0.10.
        chirp (float, optional): deterministic chirp amplitude. Defaults to 0.10.
        chi0 (float, optional): small RX conjugation in C-layer. Defaults to 0.19.
        active_frac (float, optional): fraction of wires that receive data uploads per block.
            Must be in (0,1]. Defaults to 0.7.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        gamma0: float = float(np.pi / 8.0),
        theta0: float = float(np.pi / 9.0),
        attenuation: float = 0.93,
        epsilon: float = 0.10,
        chirp: float = 0.10,
        chi0: float = 0.19,
        active_frac: float = 0.7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.gamma0: float = float(gamma0)
        self.theta0: float = float(theta0)
        self.lam_att: float = float(attenuation)
        self.epsilon: float = float(epsilon)
        self.delta_c: float = float(chirp)
        self.chi0: float = float(chi0)
        self.active_frac: float = float(np.clip(active_frac, 1e-6, 1.0))

        # fixed constants (non-essential, not exposed)
        self._phi_g: float = float((1.0 + np.sqrt(5.0)) / 2.0)  # irrational golden ratio
        self._sqrt2: float = float(np.sqrt(2.0))
        self._zeta0: float = 0.05  # small deterministic offset amplitude for RZ

        # block scaling default; can be overridden externally by setting self.lambda_block dict
        self.lambda_block_default: float = 1.0
        self.lambda_block: Dict[Tuple[int, int], List[float]] = {}  # key=(F,W_active) -> list per block

        # cache for prime/roots/seeds keyed by (F, W_active)
        self._seed_cache: Dict[Tuple[int, int], Dict[str, object]] = {}

    # ------------------ utilities ------------------
    def _legendre_P2(self, u: float) -> float:
        # P2(u) = (3u^2 - 1)/2, u in [-1,1]
        return 0.5 * (3.0 * u * u - 1.0)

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

    def _next_prime_cond(self, m: int) -> int:
        # smallest prime p such that p ≡ 1 (mod 4) and p >= m
        p = max(m, 5)
        while True:
            if p % 4 == 1 and self._is_prime(p):
                return p
            p += 1

    def _factorize(self, n: int) -> List[int]:
        # trial division factorization, returns prime factors (unique)
        fac = []
        x = n
        for p in [2] + list(range(3, int(np.sqrt(x)) + 1, 2)):
            if x % p == 0:
                fac.append(p)
                while x % p == 0:
                    x //= p
            if x == 1:
                break
        if x > 1:
            fac.append(x)
        return fac

    def _primitive_root(self, p: int) -> int:
        # primitive root modulo prime p
        phi = p - 1
        factors = self._factorize(phi)
        for g in range(2, p):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2  # fallback (shouldn't happen for small p)

    def _quadratic_residues(self, p: int) -> List[int]:
        S = sorted({(a * a) % p for a in range(1, p)})
        return S

    def _non_residues(self, p: int, residues: List[int]) -> List[int]:
        R = set(residues)
        return [a for a in range(2, p) if a not in R]

    def _prepare_seeds(self, F: int, W: int) -> Dict[str, object]:
        key = (F, W)
        if key in self._seed_cache:
            return self._seed_cache[key]

        p_min = 2 * max(F, self.n_qubits) + 7
        p0 = self._next_prime_cond(p_min)
        r = self._primitive_root(p0)
        residues = self._quadratic_residues(p0)
        nonres = self._non_residues(p0, residues)

        m = int(min(6, max(2, int(np.ceil(W / 4.0)))))
        # smallest m residues > 1, and m non-residues > 1
        A0 = [a for a in residues if a > 1][:m]
        C0 = [c for c in nonres if c > 1][:m]
        if len(A0) < m:  # pad deterministically if needed
            A0 = (A0 + residues)[:m]
        if len(C0) < m:
            C0 = (C0 + nonres)[:m]

        out = {"p0": p0, "r": r, "A0": A0, "C0": C0, "m": m}
        self._seed_cache[key] = out
        return out

    def _get_lambda_blocks(self, F: int, W: int) -> List[float]:
        key = (F, W)
        if key in self.lambda_block:
            lb = self.lambda_block[key]
            B = int(np.ceil(F / W))
            if len(lb) >= B:
                return lb[:B]
        # default all-ones
        B = int(np.ceil(F / W))
        return [self.lambda_block_default for _ in range(B)]

    # ------------------ circuit ------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # basic sizes
        F: int = int(x.shape[0])
        Q: int = self.n_qubits
        W_active: int = max(2, min(Q, int(np.floor(self.active_frac * Q + 1e-9)) or 1))
        # default overlap parameter o = min(1, floor(W/4))
        o: int = 1 if (W_active // 4) >= 1 else 0

        # deterministic seeds from number theory
        seeds = self._prepare_seeds(F=F, W=W_active)
        p0: int = int(seeds["p0"])  # prime
        r: int = int(seeds["r"])    # primitive root
        A0: List[int] = list(seeds["A0"])  # residues
        C0: List[int] = list(seeds["C0"])  # non-residues (not directly used but preserved)
        m: int = int(seeds["m"])  # count

        # block configuration over features
        B: int = int(np.ceil(F / W_active))
        lambda_blocks: List[float] = self._get_lambda_blocks(F=F, W=W_active)

        # precompute scalings
        s_k: float = float(np.sqrt(W_active / Q))  # s(k_l) = sqrt(k_l / Q)
        phi_g = self._phi_g
        sqrt2 = self._sqrt2

        # layer repetitions
        for d in range(self.depth):
            depth_att: float = float(self.lam_att ** d)
            # overlapping packing: prefix offset toggles by ±o across adjacent layers
            # map active wires to contiguous prefix starting at offset_wires
            offset_wires: int = 0 if (d % 2 == 0) else min(max(0, o), max(0, Q - W_active))

            for b in range(B):
                # block-local parameters
                lam_b: float = float(lambda_blocks[b])
                # non-overlapping contiguous window of features for block b
                f_start: int = b * W_active
                f_end: int = min((b + 1) * W_active, F)
                block_len: int = max(0, f_end - f_start)
                if block_len <= 0:
                    continue

                # residue-driven step and seed (S_A)
                step_A_mod = pow(r, d + 1, p0)
                step_A = 1 + (step_A_mod % W_active)  # ensure non-zero mod W_active
                a_seed = A0[(d + b) % m] % W_active

                # upload scaling (data-dependent) vs entangler scaling (data-independent)
                upload_scale: float = depth_att * s_k * lam_b
                ent_scale: float = depth_att * s_k

                # ---------------- A: Data upload on active packed wires ----------------
                for i_loc in range(block_len):
                    f_idx = f_start + i_loc
                    # wire index in packed prefix via residue-affine map
                    j_loc = (i_loc * step_A + a_seed) % W_active
                    w = offset_wires + j_loc

                    x_f = float(x[f_idx])  # x in [0,1]
                    u = 2.0 * x_f - 1.0
                    micro = self.epsilon * self._legendre_P2(u)
                    # deterministic offset for RZ based on residue arithmetic
                    rz_off = self._zeta0 * float(((a_seed + step_A * j_loc) % p0) / p0)

                    phi_rx = self.gamma0 * upload_scale * (x_f + micro)
                    phi_ry = (self.gamma0 / phi_g) * upload_scale * (phi_g * x_f + micro)
                    phi_rz = self.theta0 * upload_scale * (sqrt2 * x_f + micro) + rz_off

                    qml.RX(phi=phi_rx, wires=w)
                    qml.RY(phi=phi_ry, wires=w)
                    qml.RZ(phi=phi_rz, wires=w)

                # ---------------- A expander: CZ ring ----------------
                if Q >= 2:
                    for q in range(Q - 1):
                        qml.CZ(wires=[q, q + 1])
                    # close the ring
                    qml.CZ(wires=[Q - 1, 0])

                # H on all wires
                for q in range(Q):
                    qml.Hadamard(wires=q)

                # ---------------- B: XY brickwork ----------------
                if Q >= 2:
                    start_parity = (d + b) % 2
                    for q in range(start_parity, Q - 1, 2):
                        # chirp along the chain
                        chirp_q = 1.0 + self.delta_c * (float(q + 0.5) / float(Q) - 0.5)
                        phi_xy = 0.5 * self.gamma0 * ent_scale * chirp_q
                        qml.IsingXY(phi=phi_xy, wires=[q, q + 1])

                # H on all wires
                for q in range(Q):
                    qml.Hadamard(wires=q)

                # ---------------- C: alternating ZZ/XX with RX conjugations ----------------
                # pre-conjugation (small RX, chirped)
                for q in range(Q):
                    chirp_q = 1.0 + self.delta_c * (float(q + 0.5) / float(Q) - 0.5)
                    qml.RX(phi=self.chi0 * depth_att * chirp_q, wires=q)

                if Q >= 2:
                    # alternating Ising along ring
                    for q in range(Q - 1):
                        chirp_q = 1.0 + self.delta_c * (float(q + 0.5) / float(Q) - 0.5)
                        if q % 2 == 0:
                            phi_pair = self.theta0 * ent_scale * chirp_q
                            qml.IsingZZ(phi=phi_pair, wires=[q, q + 1])
                        else:
                            phi_pair = (self.gamma0 / phi_g) * ent_scale * chirp_q
                            qml.IsingXX(phi=phi_pair, wires=[q, q + 1])
                    # close ring with ZZ on last-first to maintain alternation count
                    phi_ring = self.theta0 * ent_scale * (1.0 + self.delta_c * (float(Q - 1 + 0.5) / float(Q) - 0.5))
                    qml.IsingZZ(phi=phi_ring, wires=[Q - 1, 0])

                # post-conjugation (inverse small RX)
                for q in range(Q):
                    chirp_q = 1.0 + self.delta_c * (float(q + 0.5) / float(Q) - 0.5)
                    qml.RX(phi=-self.chi0 * depth_att * chirp_q, wires=q)

                # H on all wires
                for q in range(Q):
                    qml.Hadamard(wires=q)
