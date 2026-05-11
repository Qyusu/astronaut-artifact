import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Dict, List, Tuple, Optional


class RRAxMaskHISPRIMEGammaV12r2(BaseFeatureMap):
    """RR-AXMask-HIS-PRIME-γ v12r2 feature map.

    Lean HIS scaffold with prime-modulus offsets, deterministic sign/axis/micro-scale masks,
    role rotation, and cumulative-γ safeguard. Data-independent entanglers.

    Args:
        n_qubits (int): number of qubits Q.
        blocks (Optional[int]): if provided, fixes number of encoding blocks B; otherwise auto.
        coverage_C (float): target coverage factor C for analytic B selection (default 3.0).
        role_rotation_R (int): role-rotation period in blocks (default 3).
        use_sign_mask (bool): enable deterministic ±1 sign mask M^T (default True).
        use_axis_mask (bool): enable RX/RY axis mask M^A (default True).
        use_micro_scale_mask (bool): enable micro-scale mask M^S∈{1,1/√2} (default True).
        palette_extra (bool): include extra s_b palette values for diversification (default True).
        gamma_multiplier (float): extra global multiplier on γ (default 1.0).
        theta_safe (float): cumulative safe angle bound (default π/3).
        s_data_q (float): quantile for s_data scaling of |x| (default 0.99).
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: Optional[int] = None,
        coverage_C: float = 3.0,
        role_rotation_R: int = 3,
        use_sign_mask: bool = True,
        use_axis_mask: bool = True,
        use_micro_scale_mask: bool = True,
        palette_extra: bool = True,
        gamma_multiplier: float = 1.0,
        theta_safe: float = math.pi / 3.0,
        s_data_q: float = 0.99,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.blocks: Optional[int] = blocks
        self.coverage_C: float = float(coverage_C)
        self.role_rotation_R: int = int(role_rotation_R)
        self.use_sign_mask: bool = bool(use_sign_mask)
        self.use_axis_mask: bool = bool(use_axis_mask)
        self.use_micro_scale_mask: bool = bool(use_micro_scale_mask)
        self.palette_extra: bool = bool(palette_extra)
        self.gamma_multiplier: float = float(gamma_multiplier)
        self.theta_safe: float = float(theta_safe)
        self.s_data_q: float = float(s_data_q)

        # fixed constants
        self.kappa: float = math.pi / 2.0
        self.eps: float = 1e-8

        # cache per effective feature dimension
        self._cfg_cache: Dict[int, Dict] = {}

    # --------------------- number theory helpers ---------------------
    def _is_prime(self, n: int) -> bool:
        if n <= 3:
            return n >= 2
        if n % 2 == 0 or n % 3 == 0:
            return False
        i = 5
        w = 2
        while i * i <= n:
            if n % i == 0:
                return False
            i += w
            w = 6 - w
        return True

    def _next_prime_geq(self, n: int) -> int:
        p = max(2, n)
        while not self._is_prime(p):
            p += 1
        return p

    def _factorize(self, n: int) -> List[int]:
        factors: List[int] = []
        d = 2
        m = n
        while d * d <= m:
            if m % d == 0:
                factors.append(d)
                while m % d == 0:
                    m //= d
            d += 1 if d == 2 else 2
        if m > 1:
            factors.append(m)
        return factors

    def _primitive_root(self, p: int) -> int:
        if p == 2:
            return 1
        phi = p - 1
        factors = self._factorize(phi)
        for g in range(2, p):
            ok = True
            for f in factors:
                if pow(g, phi // f, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    # --------------------- brickwork/entanglers ---------------------
    def _UM_block(self, wires: List[int], start_parity: int = 0) -> None:
        n = len(wires)
        # layer 1
        for i in range(start_parity % 2, n - 1, 2):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
        # layer 2
        for i in range((1 - start_parity) % 2, n - 1, 2):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

    def _CZ_brick(self, wires: List[int], offset: int = 0) -> None:
        n = len(wires)
        for i in range(offset % 2, n - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])
        for i in range((1 - (offset % 2)) % 2, n - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])

    # --------------------- deterministic masks ---------------------
    def _xorshift32(self, v: int) -> int:
        v &= 0xFFFFFFFF
        v ^= (v << 13) & 0xFFFFFFFF
        v ^= (v >> 17) & 0xFFFFFFFF
        v ^= (v << 5) & 0xFFFFFFFF
        return v & 0xFFFFFFFF

    def _mask_bits(self, b: int, q: int, seed: int) -> Tuple[int, int, int]:
        # returns (sign_bit, axis_bit, micro_bit)
        h = seed ^ (b * 0x27D4EB2D) ^ (q * 0x165667B1)
        h = self._xorshift32(h)
        sign_bit = (h >> 0) & 1
        axis_bit = (h >> 1) & 1
        micro_bit = (h >> 2) & 1
        return int(sign_bit), int(axis_bit), int(micro_bit)

    # --------------------- configuration per feature dimension ---------------------
    def _prepare_cfg(self, D: int, Q: int) -> Dict:
        if D in self._cfg_cache:
            return self._cfg_cache[D]
        cfg: Dict = {}
        # prime modulus
        P = self._next_prime_geq(D)
        cfg["P"] = P
        # primitive roots and multiplicative seeds
        g = self._primitive_root(P)
        # choose two distinct primitive roots via g^k with gcd(k,P-1)=1
        k1 = 1
        k2 = 3 if math.gcd(3, P - 1) == 1 else 5
        g1 = pow(g, k1, P)
        g2 = pow(g, k2, P)
        cfg["g1"] = g1
        cfg["g2"] = g2
        cfg["d1_0"] = 1 % P
        cfg["d2_0"] = 2 % P if P > 2 else 1
        # additive offset o_b = o0 + b*o_step (full period if gcd(o_step,P)=1)
        o_step = Q + 1
        while self._gcd(o_step, P) != 1:
            o_step += 1
        cfg["o_step"] = o_step
        cfg["o0"] = (P // 3) % P
        # stride s (coprime to P, > Q)
        s_stride = Q + 1
        while self._gcd(s_stride, P) != 1:
            s_stride += 1
        cfg["s_stride"] = s_stride
        # mapping coefficients for residue->feature index
        # choose alpha coprime to D
        alpha = 1
        for a in range(2, max(3, D)):
            if math.gcd(a, D) == 1:
                alpha = a
                break
        cfg["alpha"] = alpha
        # blocks B
        if self.blocks is not None and self.blocks > 0:
            B = int(self.blocks)
        else:
            P_eff = max(1, P)
            B = int(math.ceil(self.coverage_C * P_eff / max(1, 3 * Q)))
            B = int(max(1, min(B, 1024)))
        cfg["B"] = B
        # mask seed
        cfg["mask_seed"] = (0x9E3779B9 ^ (P << 16) ^ (Q << 8) ^ 0x85EBCA6B) & 0xFFFFFFFF
        self._cfg_cache[D] = cfg
        return cfg

    # --------------------- padding ---------------------
    def _synthetic_padding(self, x: np.ndarray, Q: int) -> np.ndarray:
        D = int(x.shape[0])
        if D >= Q:
            return x
        # Sylvester-Hadamard padding to reach length Q
        p = 1
        while p < Q:
            p <<= 1
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < p:
            H = np.block([[H, H], [H, -H]])
        H = H / math.sqrt(H.shape[0])
        extra = Q - D
        proj = H[D : D + extra, :D]
        syn = proj @ x[:D]
        return np.concatenate([x[:D], syn.astype(float)], axis=0)

    # --------------------- role rotation ---------------------
    def _rotate_roles(self, s: int, t: int, u: int, b: int) -> Tuple[int, int, int]:
        # every R blocks rotate (σ,τ,τ2)->(τ,τ2,σ)
        if self.role_rotation_R <= 0:
            return s, t, u
        shift = (b // self.role_rotation_R) % 3
        if shift == 0:
            return s, t, u
        if shift == 1:
            return t, u, s
        return u, s, t

    # --------------------- main circuit ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the RR-AXMask-HIS-PRIME-γ v12r2 feature map.

        Args:
            x (np.ndarray): input data shape is (D,). Typical D=80 with values in [0,1].
        """
        Q = int(self.n_qubits)
        x = np.asarray(x, dtype=float).ravel()
        D_in = int(x.shape[0])
        # deterministic padding if needed
        x_eff = self._synthetic_padding(x, Q)
        D = int(x_eff.shape[0])

        # configuration for effective feature dimension
        cfg = self._prepare_cfg(D=D, Q=Q)
        P = int(cfg["P"])  # modulus
        g1 = int(cfg["g1"])  # primitive roots
        g2 = int(cfg["g2"])
        d1 = int(cfg["d1_0"])  # seeds
        d2 = int(cfg["d2_0"])  # seeds
        o0 = int(cfg["o0"])  # additive offset seed
        o_step = int(cfg["o_step"])  # additive step
        s_stride = int(cfg["s_stride"])  # stride
        alpha = int(cfg["alpha"])  # residue->index multiplier
        B = int(cfg["B"])  # blocks
        mask_seed = int(cfg["mask_seed"])  # seed for masks

        # s_b palette
        phi_const = (1.0 + math.sqrt(5.0)) / 2.0
        palette = [1.0, 1.0 / math.sqrt(2.0), 0.5, 1.0 / phi_const]
        if self.palette_extra:
            palette += [1.0 / math.sqrt(3.0)]
        s_b_max = max(palette)

        # scale input by s_data
        absx = np.abs(x_eff)
        s_data = float(max(1.0, np.quantile(absx, min(0.999, max(0.5, self.s_data_q)))))
        x_scaled = x_eff / (s_data + self.eps)

        # residue -> feature index mapping (with per-(b,q) beta)
        def map_residue_to_index(r: int, b: int, q: int) -> int:
            beta = (7 * b + 3 * q + 11) % D
            return int((alpha * r + beta) % D)

        # compute per-feature upload counts m_j across full schedule
        m_counts = np.zeros((D,), dtype=int)
        d1_curr = d1
        d2_curr = d2
        for b in range(B):
            o_b = (o0 + b * o_step) % P
            for q in range(Q):
                sig = (o_b + s_stride * q) % P
                tau = (sig + d1_curr) % P
                tau2 = (sig + d2_curr) % P
                # role rotation for actual usage
                r_sig, r_tau, r_tau2 = self._rotate_roles(sig, tau, tau2, b)
                i_sig = map_residue_to_index(r_sig, b, q)
                i_tau = map_residue_to_index(r_tau, b, q)
                i_tau2 = map_residue_to_index(r_tau2, b, q)
                m_counts[i_sig] += 1
                m_counts[i_tau] += 1
                m_counts[i_tau2] += 1
            # advance multiplicative offsets
            d1_curr = (g1 * d1_curr) % P
            d2_curr = (g2 * d2_curr) % P

        # cumulative-γ safeguard
        if self.use_sign_mask:
            m_eff = np.sqrt(np.maximum(1.0, m_counts.astype(float)))
        else:
            m_eff = m_counts.astype(float)
        max_m_eff = float(np.max(np.maximum(1.0, m_eff)))
        gamma_cum = (self.theta_safe / self.kappa) / (max_m_eff * s_b_max)
        gamma = float(min(gamma_cum, math.pi / 8.0)) * self.gamma_multiplier
        gamma = max(self.eps, gamma)

        wires = list(range(Q))

        # encoding blocks
        d1_curr = d1
        d2_curr = d2
        for b in range(B):
            s_b = float(palette[b % len(palette)])
            o_b = (o0 + b * o_step) % P

            # pre-block diffuser: H^{⊗Q} -> CZ brickwork (offset by block parity) -> H^{⊗Q}
            for w in wires:
                qml.Hadamard(wires=w)
            self._CZ_brick(wires=wires, offset=(b % 2))
            for w in wires:
                qml.Hadamard(wires=w)

            # single-qubit uploads (RZ for τ, then A_{b,q} for σ)
            for q in range(Q):
                # base residues
                sig = (o_b + s_stride * q) % P
                tau = (sig + d1_curr) % P
                tau2 = (sig + d2_curr) % P
                # role rotation
                r_sig, r_tau, r_tau2 = self._rotate_roles(sig, tau, tau2, b)
                # map to feature indices
                i_sig = map_residue_to_index(r_sig, b, q)
                i_tau = map_residue_to_index(r_tau, b, q)
                # masks
                sign_bit, axis_bit, micro_bit = self._mask_bits(b=b, q=q, seed=mask_seed)
                mT = -1.0 if (self.use_sign_mask and sign_bit == 1) else 1.0
                mS = (1.0 / math.sqrt(2.0)) if (self.use_micro_scale_mask and micro_bit == 1) else 1.0
                angle_tau = self.kappa * gamma * s_b * mS * mT * float(x_scaled[i_tau])
                angle_sig = self.kappa * gamma * s_b * mS * mT * float(x_scaled[i_sig])
                qml.RZ(phi=angle_tau, wires=wires[q])
                # axis mask decides RX/RY
                use_ry = (axis_bit ^ ((b + q) & 1)) if self.use_axis_mask else 0
                if use_ry:
                    qml.RY(phi=angle_sig, wires=wires[q])
                else:
                    qml.RX(phi=angle_sig, wires=wires[q])

            # parity compute-uncompute: U_M^{(b)†} (prod RZ for τ2) U_M^{(b)}
            qml.adjoint(self._UM_block)(wires=wires, start_parity=(b % 2))
            for q in range(Q):
                sig = (o_b + s_stride * q) % P
                tau2 = (sig + d2_curr) % P
                r_tau2 = self._rotate_roles(0, 0, tau2, b)[2]
                i_tau2 = map_residue_to_index(r_tau2, b, q)
                sign_bit, _, micro_bit = self._mask_bits(b=b, q=q, seed=mask_seed)
                mT = -1.0 if (self.use_sign_mask and sign_bit == 1) else 1.0
                mS = (1.0 / math.sqrt(2.0)) if (self.use_micro_scale_mask and micro_bit == 1) else 1.0
                angle_tau2 = self.kappa * gamma * s_b * mS * mT * float(x_scaled[i_tau2])
                qml.RZ(phi=angle_tau2, wires=wires[q])
            self._UM_block(wires=wires, start_parity=(b % 2))

            # advance multiplicative offsets
            d1_curr = (g1 * d1_curr) % P
            d2_curr = (g2 * d2_curr) % P
