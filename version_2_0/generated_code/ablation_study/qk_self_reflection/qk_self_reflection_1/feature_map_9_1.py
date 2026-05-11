import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class CompositeDriftDualAxisTriMix(BaseFeatureMap):
    """Composite-Drift Dual-Axis SlidingPack TriMix feature map.

    Deterministic, non-trainable quantum feature map implementing the
    Composite-Drift Dual-Axis SlidingPack TriMix design. Angles are
    strictly linear in input coordinates, transforms are fixed and
    non-adaptive during kernel evaluation.

    Args:
        n_qubits (int): number of qubits (Q)
        depth_att (float, optional): depth attenuation factor lambda in (0,1).
            Default 0.93.
        theta0 (float, optional): base XY brickwork angle (theta_0). Default pi/9.
        gamma0 (float, optional): base Ising angle (gamma_0). Default pi/8.
        epsilon (float, optional): small embedding modulation, in [0.06,0.12]. Default 0.09.
        delta_c (float, optional): C-layer small modulation, in [0.06,0.14]. Default 0.10.
        k_A (int, optional): max number of offsets for CZ expander per layer. Default 3.
        k_C (int, optional): max number of offsets for ZZ/XX per layer. Default 2.
        B_thresh (int, optional): SCU subspace size threshold. Default 32.
        pack_width (Optional[int], optional): sliding pack width W. Default None -> use n_qubits.
        transform (str, optional): preprocessing transform: {'dct','hadamard','random_orth'}. Default 'dct'.
        random_orth_seed (int, optional): RNG seed for 'random_orth' transform. Default 42.
        offset_seed (int, optional): seed to deterministically pick modular offset templates. Default 1337.
        apply_ST (bool, optional): apply fixed S/T phase gates in embedding. Default True.

    Notes:
        - Implementation is independent of number of qubits; will be evaluated with Q=10.
        - No mid-circuit measurements are used. All constants are fixed and deterministic.
    """

    # Fixed non-essential numeric constants
    _prime_mod: int = 101  # p0, odd prime
    _golden_phi: float = (1.0 + np.sqrt(5.0)) / 2.0
    _sqrt2: float = np.sqrt(2.0)
    _sqrt3: float = np.sqrt(3.0)

    def __init__(
        self,
        n_qubits: int,
        depth_att: float = 0.93,
        theta0: float = float(np.pi / 9.0),
        gamma0: float = float(np.pi / 8.0),
        epsilon: float = 0.09,
        delta_c: float = 0.10,
        k_A: int = 3,
        k_C: int = 2,
        B_thresh: int = 32,
        pack_width: Optional[int] = None,
        transform: str = "dct",
        random_orth_seed: int = 42,
        offset_seed: int = 1337,
        apply_ST: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth_att: float = float(depth_att)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.epsilon: float = float(epsilon)
        self.delta_c: float = float(delta_c)
        self.k_A: int = int(max(0, k_A))
        self.k_C: int = int(max(0, k_C))
        self.B_thresh: int = int(max(1, B_thresh))
        self.W: int = int(pack_width) if pack_width is not None else int(n_qubits)
        self.transform: str = str(transform).lower()
        if self.transform not in {"dct", "hadamard", "random_orth"}:
            self.transform = "dct"
        self.random_orth_seed: int = int(random_orth_seed)
        self.offset_seed: int = int(offset_seed)
        self.apply_ST: bool = bool(apply_ST)

        # Deterministic drift parameters (fixed, non-essential)
        self._o0: int = 1
        self._nu: int = 2
        self._Delta: int = 3  # will be adjusted to be coprime to W at runtime if needed

        # Precomputed structures caches (built lazily per feature dimension)
        self._T_cache: dict[int, np.ndarray] = {}
        self._r_cache: Optional[int] = None  # primitive root mod p0
        self._A0_cache: Optional[List[int]] = None
        self._C0_cache: Optional[List[int]] = None

    # ---------------------------- Utilities ----------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return float(x - np.floor(x))

    def _legendre(self, a: int, p: int) -> int:
        a = a % p
        if a == 0:
            return 0
        val = pow(a, (p - 1) // 2, p)
        return -1 if val == p - 1 else 1

    def _primitive_root_mod_prime(self, p: int) -> int:
        if self._r_cache is not None:
            return self._r_cache
        # try small bases deterministically
        phi = p - 1
        # factorize phi (p is small fixed prime here)
        factors = set()
        n = phi
        d = 2
        while d * d <= n:
            while n % d == 0:
                factors.add(d)
                n //= d
            d += 1
        if n > 1:
            factors.add(n)
        for g in range(2, p):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                self._r_cache = g
                return g
        # fallback (should never get here for prime)
        self._r_cache = 2
        return 2

    def _build_transform(self, F: int) -> np.ndarray:
        if F in self._T_cache:
            return self._T_cache[F]
        if self.transform == "hadamard":
            # only valid if F is power of two
            if F & (F - 1) != 0:
                # fallback to DCT for general F
                T = self._dct_matrix(F)
            else:
                T = self._hadamard_matrix(F)
        elif self.transform == "random_orth":
            rng = np.random.default_rng(self.random_orth_seed + F)
            A = rng.standard_normal((F, F))
            Q, R = np.linalg.qr(A)
            # make determinant +1 (proper rotation)
            if np.linalg.det(Q) < 0:
                Q[:, 0] = -Q[:, 0]
            T = Q
        else:
            T = self._dct_matrix(F)
        self._T_cache[F] = T.astype(float)
        return self._T_cache[F]

    def _hadamard_matrix(self, n: int) -> np.ndarray:
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H / np.sqrt(n)

    def _dct_matrix(self, n: int) -> np.ndarray:
        # Orthonormal DCT-II
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        T = np.cos(np.pi / n * (m + 0.5) * k)
        T[0, :] *= 1.0 / np.sqrt(n)
        T[1:, :] *= np.sqrt(2.0 / n)
        return T

    def _preprocess(self, x: np.ndarray) -> np.ndarray:
        F = int(x.size)
        T = self._build_transform(F)
        return T @ x

    def _alpha_beta(self, f: int, axis: str) -> tuple[float, float]:
        # Incommensurate deterministic coefficients
        if axis == "X":
            alpha = (np.pi / 2.0) * (0.8 + 0.4 * self._frac(f * self._sqrt2))
            beta = (np.pi / 2.0) * (0.7 + 0.3 * self._frac(f * np.sqrt(5.0)))
        else:  # axis == 'Y'
            alpha = (np.pi / 2.0) * (0.85 + 0.35 * self._frac(f * self._sqrt3))
            beta = (np.pi / 2.0) * (0.65 + 0.35 * self._frac(f * np.sqrt(7.0)))
        return float(alpha), float(beta)

    def _s_modulators(self, f: int) -> tuple[float, float]:
        # Small deterministic zero-mean modulators in [-1,1]
        sR = 2.0 * self._frac(f * self._golden_phi) - 1.0
        sZ = 2.0 * self._frac(f * np.sqrt(11.0)) - 1.0
        return float(sR), float(sZ)

    def _b_class(self, s: int) -> float:
        # Quadratic residue class scaling: 1 (residue), 1/sqrt(2) (non-residue)
        p = self._prime_mod
        l = self._legendre(s % p, p)
        return 1.0 if l == 1 else (1.0 / np.sqrt(2.0))

    def _h_mod(self, s: int, ell: int) -> float:
        return 2.0 * self._frac(s * self._sqrt2 + ell * self._sqrt3) - 1.0

    def _adjust_delta_coprime(self, W: int) -> int:
        # Ensure Delta coprime with W deterministically
        d = self._Delta
        while np.gcd(d, W) != 1:
            d += 1
        return d

    def _build_A0_C0(self) -> tuple[List[int], List[int]]:
        if self._A0_cache is not None and self._C0_cache is not None:
            return self._A0_cache, self._C0_cache
        p = self._prime_mod
        rng = np.random.default_rng(self.offset_seed)
        residues = [a for a in range(1, p) if self._legendre(a, p) == 1]
        nonres = [a for a in range(1, p) if self._legendre(a, p) == -1]
        rng.shuffle(residues)
        rng.shuffle(nonres)
        # take small deterministic subsets
        A0 = residues[:8]
        C0 = nonres[:8]
        self._A0_cache, self._C0_cache = A0, C0
        return A0, C0

    def _gen_offsets(self, W: int, ell: int, k_max: int, kind: str) -> List[int]:
        # Deterministically generate offsets S_A or S_C for layer ell
        p = self._prime_mod
        r = self._primitive_root_mod_prime(p)
        A0, C0 = self._build_A0_C0()
        base_set = A0 if kind == "A" else C0
        # r^{+ell} and r^{-ell}
        r_pos = pow(r, ell, p)
        r_neg = pow(r, (p - 1 - (ell % (p - 1))) % (p - 1), p)
        Delta = self._adjust_delta_coprime(W)
        candidates = []
        for a in base_set:
            v1 = (r_pos * a + ell * Delta) % p
            v2 = (r_pos * a - ell * Delta) % p
            v3 = (r_neg * a + ell * Delta) % p
            v4 = (r_neg * a - ell * Delta) % p
            for v in (v1, v2, v3, v4):
                s = int(v % W)
                if s != 0:
                    candidates.append(s)
        # Deduplicate preserving order
        offs: List[int] = []
        seen = set()
        for s in candidates:
            if s not in seen:
                seen.add(s)
                offs.append(s)
            if len(offs) >= max(0, min(k_max, W - 1)):
                break
        if not offs:  # fallback to a simple offset if empty
            if W > 1:
                offs = [1]
        return offs

    # ------------------------- Block operations -------------------------
    def _apply_U_A(self, block_wires: List[int], offsets: List[int]) -> None:
        W = len(block_wires)
        for s in offsets:
            for j in range(W):
                t = (j + s) % W
                qml.CZ(wires=[block_wires[j], block_wires[t]])

    def _apply_U_B(self, block_wires: List[int], theta_l: float) -> None:
        W = len(block_wires)
        phi = -2.0 * float(theta_l)  # sign choice per convention
        # even brick
        for j in range(0, W - 1, 2):
            qml.IsingXY(phi=phi, wires=[block_wires[j], block_wires[j + 1]])
        # odd brick
        for j in range(1, W - 1, 2):
            qml.IsingXY(phi=phi, wires=[block_wires[j], block_wires[j + 1]])

    def _try_SCU_ZZ(self, block_wires: List[int], s: int, phi: float) -> bool:
        # Placeholder for SCU path: not engaged by default in this lightweight implementation.
        # Always return False to use fallback explicit two-local exponentials.
        _ = (block_wires, s, phi)
        return False

    def _apply_U_C(self, block_wires: List[int], offsets: List[int], gamma_l: float, ell: int) -> None:
        W = len(block_wires)
        phi_scale = float(gamma_l)
        phi_xx_div = self._golden_phi
        for s in offsets:
            # compute layer- and offset-dependent angles
            b = self._b_class(s)
            h = self._h_mod(s, ell)
            phi = float(2.0 * phi_scale * b * (1.0 + self.delta_c * h))
            # Attempt SCU if eligible
            if W <= self.B_thresh and self._try_SCU_ZZ(block_wires, s, phi):
                pass  # SCU path would be executed inside _try_SCU_ZZ
            else:
                # Fallback: explicit commuting two-local ZZ exponentials
                for j in range(W):
                    t = (j + s) % W
                    qml.IsingZZ(phi=phi, wires=[block_wires[j], block_wires[t]])
            # XX counterpart with attenuated angle
            phi_xx = float(phi / phi_xx_div)
            for j in range(W):
                t = (j + s) % W
                qml.IsingXX(phi=phi_xx, wires=[block_wires[j], block_wires[t]])

    # ------------------------- Main feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = int(self.n_qubits)
        W = int(self.W)
        W = max(1, min(W, Q))
        # Ensure Delta coprime with W
        _ = self._adjust_delta_coprime(W)

        # Preprocess input deterministically
        x = np.asarray(x, dtype=float).reshape(-1)
        F = int(x.size)
        y = self._preprocess(x)

        # Number of layers per pass
        L = int(np.ceil(F / Q))

        # Dual passes: X then Y
        for pass_axis in ("X", "Y"):
            for ell in range(L):
                # active features in this layer
                start_f = ell * Q
                k_l = int(max(0, min(Q, F - start_f)))
                if k_l <= 0:
                    continue
                s_k = float(np.clip(np.sqrt(k_l / Q), np.sqrt(1.0 / Q), 1.0))
                theta_l = float(self.theta0 * (self.depth_att ** ell) * s_k)
                gamma_l = float(self.gamma0 * (self.depth_att ** ell) * s_k)

                # Sliding pack wires (no physical swaps; choose wire indices deterministically)
                o_l = (self._o0 + self._nu * (ell + 1)) % Q
                block_wires = [int((o_l + t) % Q) for t in range(W)]

                # Strict skip-upload embedding (linear in y_f)
                for j in range(Q):
                    f = start_f + j
                    if f >= F:
                        continue
                    alpha_f, beta_f = self._alpha_beta(f, pass_axis)
                    sR_f, sZ_f = self._s_modulators(f)
                    rz_angle = float(beta_f * (1.0 + self.epsilon * sZ_f) * y[f])
                    ra_angle = float(alpha_f * (1.0 + self.epsilon * sR_f) * y[f])

                    qml.RZ(phi=rz_angle, wires=j)
                    if pass_axis == "X":
                        qml.RX(phi=ra_angle, wires=j)
                    else:
                        qml.RY(phi=ra_angle, wires=j)
                    if self.apply_ST:
                        if (j + ell) % 2 == 0:
                            qml.S(wires=j)
                        else:
                            qml.T(wires=j)

                # Offsets for A and C layers
                S_A = self._gen_offsets(W=W, ell=ell + 1, k_max=self.k_A, kind="A")
                S_C = self._gen_offsets(W=W, ell=ell + 1, k_max=self.k_C, kind="C")

                # TriMix: U_A (CZ expander), U_B (XY brickwork), U_C (ZZ+XX composite)
                self._apply_U_A(block_wires=block_wires, offsets=S_A)
                self._apply_U_B(block_wires=block_wires, theta_l=theta_l)
                self._apply_U_C(block_wires=block_wires, offsets=S_C, gamma_l=gamma_l, ell=ell + 1)
