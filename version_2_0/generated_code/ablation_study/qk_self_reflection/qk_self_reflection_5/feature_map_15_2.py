import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, Dict, List
import math


class TwoCzZcaTriStrideSkewRMK995FeatureMap(BaseFeatureMap):
    """2C-ZCA-TriStride-Skew-RMK99.5 feature map (refined).

    - Linear, non-trainable encoding with optional ZCA+percentile scaling provided via calibrate().
    - Two-color echoed CZ/CNOT shells over triad windows with strides in S={1,2,4}.
    - Co-prime modular index mapping from logical coordinates to triad rows, independent of n_qubits.
    - Large deterministic ±1 mask bank and deterministic assignment per gate class.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers. Default: 3
        theta_cap (float, optional): absolute rotation cap. Default: 0.95*pi
        stride_set (Tuple[int,...], optional): logical stride set. Default: (1,2,4)
        mask_bank_size (int, optional): number of masks in bank. Default: 256
        encode_strength (Optional[float], optional): global linear scale. If None, set to 0.55*theta_cap/sqrt(p) on first call. Default: None
        seed (int, optional): RNG seed for deterministic scheduling. Default: 23
        use_hadamard_preamble (bool, optional): apply H on all qubits before first layer. Default: True
        L_matrix (Optional[np.ndarray], optional): preprocessing matrix L (p x p). Default: None (identity)
        mu (Optional[np.ndarray], optional): mean vector (p,). Default: None (zeros)
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        theta_cap: float = 0.95 * np.pi,
        stride_set: Tuple[int, ...] = (1, 2, 4),
        mask_bank_size: int = 256,
        encode_strength: Optional[float] = None,
        seed: int = 23,
        use_hadamard_preamble: bool = True,
        L_matrix: Optional[np.ndarray] = None,
        mu: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.theta_cap: float = float(theta_cap)
        self.stride_set: Tuple[int, ...] = tuple(stride_set)
        self.mask_bank_size: int = int(mask_bank_size)
        self.encode_strength: Optional[float] = encode_strength
        self.seed: int = int(seed)
        self.use_hadamard_preamble: bool = bool(use_hadamard_preamble)

        # Optional offline calibration for linear preprocessing y = L @ (x - mu)
        self._L_user: Optional[np.ndarray] = None if L_matrix is None else np.array(L_matrix, dtype=float)
        self._mu_user: Optional[np.ndarray] = None if mu is None else np.array(mu, dtype=float)

        # Lazy per-dimension initialization
        self._dim_ready: Optional[int] = None
        self._L: Optional[np.ndarray] = None
        self._mu: Optional[np.ndarray] = None
        self._mask_bank: Optional[np.ndarray] = None  # (B, p)
        self._enc_strength: Optional[float] = None
        self._rng = np.random.RandomState(self.seed)

        # Scheduling constants
        self._gate_classes: Tuple[str, ...] = ("pre", "cz", "cn", "post")
        self._mask_sched_ready: bool = False
        self._mask_sched_consts: Dict[str, Tuple[int, int, int]] = {}
        # Per-layer logical triad affine (a_l,b_l,c_l) w.r.t. p, lazy
        self._triad_affine: Dict[int, Tuple[int, int, int]] = {}

    # ---------------- Public API ----------------
    def calibrate(self, L: Optional[np.ndarray] = None, mu: Optional[np.ndarray] = None) -> None:
        """Optionally set L and mu from offline ZCA+percentile calibration.
        Resets lazy state to bind new dimension on next call.
        """
        if L is not None:
            self._L_user = np.array(L, dtype=float)
        if mu is not None:
            self._mu_user = np.array(mu, dtype=float)
        self._dim_ready = None

    # ---------------- Internal helpers ----------------
    def _gcd(self, a: int, b: int) -> int:
        return math.gcd(a, b)

    def _choose_coprime(self, start: int, m: int) -> int:
        k = max(1, int(start))
        for _ in range(8 * m + 11):
            if self._gcd(k, m) == 1:
                return k
            k += 1
        return 1

    def _ensure_mask_sched_consts(self) -> None:
        if self._mask_sched_ready:
            return
        B = self.mask_bank_size
        bases_a = {"pre": 3, "cz": 5, "cn": 7, "post": 9}
        bases_b = {"pre": 11, "cz": 13, "cn": 17, "post": 19}
        bases_c = {"pre": 23, "cz": 29, "cn": 31, "post": 37}
        for g in self._gate_classes:
            a_g = self._choose_coprime(bases_a[g], B)
            b_g = self._choose_coprime(bases_b[g], B)
            c_g = bases_c[g] % B
            self._mask_sched_consts[g] = (a_g, b_g, c_g)
        self._mask_sched_ready = True

    def _build_mask_bank(self, p: int) -> np.ndarray:
        # Deterministic ±1 mask bank (rows in {-1,+1}^p)
        return self._rng.choice([-1.0, 1.0], size=(self.mask_bank_size, p))

    def _ensure_initialized(self, p: int) -> None:
        if self._dim_ready == p:
            return
        # Bind L and mu
        if self._L_user is not None:
            assert self._L_user.shape == (p, p), "L shape mismatch"
            self._L = self._L_user.copy()
        else:
            self._L = np.eye(p, dtype=float)
        if self._mu_user is not None:
            assert self._mu_user.shape == (p,), "mu shape mismatch"
            self._mu = self._mu_user.copy()
        else:
            self._mu = np.zeros((p,), dtype=float)
        # Encoding strength
        if self.encode_strength is None:
            self._enc_strength = 0.55 * self.theta_cap / (np.sqrt(float(p)) + 1e-12)
        else:
            self._enc_strength = float(self.encode_strength)
        # Mask bank and schedule
        self._mask_bank = self._build_mask_bank(p)
        self._ensure_mask_sched_consts()
        # Clear layer affine cache (dimension-dependent)
        self._triad_affine = {}
        self._dim_ready = p

    # Triad affine per layer (w.r.t. logical dimension p)
    def _triad_abcl(self, p: int, l: int) -> Tuple[int, int, int]:
        if l in self._triad_affine:
            return self._triad_affine[l]
        a_l = self._choose_coprime(2 * l + 1, p)
        b_l = self._choose_coprime(3 * l + 2, p)
        c_l = (5 * l + 7) % p
        self._triad_affine[l] = (a_l, b_l, c_l)
        return a_l, b_l, c_l

    # Axis skew per stride
    def _axis_list_for_stride(self, s: int) -> Tuple[str, ...]:
        if s == 1:
            return ("X", "X", "Z")  # X-heavy 2:1
        if s == 4:
            return ("Y", "Y", "Z")  # Y-heavy 2:1
        return ("X", "Y", "Z")  # balanced for s=2

    def _axis_cycle(self, s: int, l: int, q: int) -> str:
        axes = self._axis_list_for_stride(s)
        return axes[(l + 2 * q) % len(axes)]

    def _axis_op(self, axis: str):
        return {"X": qml.RX, "Y": qml.RY}.get(axis, qml.RZ)

    def _alpha_sign(self, g: str, l: int, q: int) -> float:
        base = {"pre": 0, "cz": 1, "cn": 2, "post": 3}[g]
        return 1.0 if ((l + q + base) % 2 == 0) else -1.0

    def _mask_index(self, g: str, l: int, q: int) -> int:
        a_g, b_g, c_g = self._mask_sched_consts[g]
        return (a_g * l + b_g * q + c_g) % self.mask_bank_size

    # Triad row builder (length p) using modular indices and selected shape
    def _triad_row(self, p: int, l: int, q: int, s: int) -> np.ndarray:
        a_l, b_l, c_l = self._triad_abcl(p=p, l=l)
        idxs = [int((a_l * q + b_l * t + c_l) % p) for t in range(3)]
        # Select triad shape deterministically
        shape_type = (l + 3 * q + s) % 3  # 0:D, 1:L, 2:G
        if shape_type == 0:
            coeffs = np.array([-1.0, 0.0, 1.0], dtype=float)  # D shape
        elif shape_type == 1:
            coeffs = np.array([-1.0, 0.5, 0.5], dtype=float)  # L shape
        else:
            coeffs = np.array([-0.5, -0.5, 1.0], dtype=float)  # G shape
        # Normalize
        coeffs = coeffs / (np.linalg.norm(coeffs) + 1e-12)
        r = np.zeros((p,), dtype=float)
        for t in range(3):
            r[idxs[t]] += coeffs[t]
        # Final normalize (precaution if collisions occurred)
        r = r / (np.linalg.norm(r) + 1e-12)
        return r

    def _angle_linear(self, y: np.ndarray, g: str, l: int, q: int, s: int) -> float:
        p = y.shape[0]
        r = self._triad_row(p=p, l=l, q=q, s=s)
        m = self._mask_bank[self._mask_index(g=g, l=l, q=q)]
        r_tilde = r * m  # preserve norm under ±1 mask
        g_mul = {"pre": 1.0, "cz": 1.0, "cn": 1.0, "post": 0.85}[g]
        alpha = self._alpha_sign(g=g, l=l, q=q)
        val = float(np.dot(r_tilde, y))
        theta = alpha * self._enc_strength * g_mul * val
        # Cap
        if theta > self.theta_cap:
            return self.theta_cap
        if theta < -self.theta_cap:
            return -self.theta_cap
        return theta

    # Build two-color edge partitions for a stride s on n wires using per-layer permutation
    def _edges_two_color(self, n: int, l: int, s: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Permutation for coloring
        u_l = self._choose_coprime(2 * l + 3, n)
        t_l = (l * l + 1) % n
        def pi(i: int) -> int:
            return (u_l * i + t_l) % n
        # Collect edges from stride triads
        edge_set = set()
        for k in range(0, n, max(1, s)):
            a = k % n
            b = (k + s) % n
            c = (k + 2 * s) % n
            e1 = (min(a, b), max(a, b))
            e2 = (min(b, c), max(b, c))
            edge_set.add(e1)
            edge_set.add(e2)
        C0: List[Tuple[int, int]] = []
        C1: List[Tuple[int, int]] = []
        for (i, j) in sorted(edge_set):
            pimin = min(pi(i), pi(j))
            if (pimin % 2) == 0:
                C0.append((i, j))
            else:
                C1.append((i, j))
        return C0, C1

    def _apply_echo_shell_cz(self, y: np.ndarray, l: int, s: int) -> None:
        n = self.n_qubits
        C0, C1 = self._edges_two_color(n=n, l=l, s=s)
        # For each color: E R E
        for color_edges in (C0, C1):
            # E^c: CZ over edges
            for (i, j) in color_edges:
                qml.CZ(wires=[i, j])
            # Upload rotations on involved wires
            involved = sorted({w for e in color_edges for w in e})
            if len(involved) == 0:
                involved = list(range(n))  # fallback if degenerate
            for q in involved:
                theta = self._angle_linear(y=y, g="cz", l=l, q=q, s=s)
                ax = self._axis_cycle(s=s, l=l, q=q)
                self._axis_op(ax)(phi=theta, wires=q)
            # Echo back
            for (i, j) in color_edges:
                qml.CZ(wires=[i, j])

    def _apply_echo_shell_cnot(self, y: np.ndarray, l: int, s: int) -> None:
        n = self.n_qubits
        C0, C1 = self._edges_two_color(n=n, l=l, s=s)
        # Define orientation via permutation order for deterministic direction
        u_l = self._choose_coprime(2 * l + 3, n)
        t_l = (l * l + 1) % n
        def pi(i: int) -> int:
            return (u_l * i + t_l) % n
        for color_edges in (C0, C1):
            # E^c: directed CNOTs
            for (i, j) in color_edges:
                # control -> target by increasing permuted index
                if pi(i) <= pi(j):
                    qml.CNOT(wires=[i, j])
                else:
                    qml.CNOT(wires=[j, i])
            involved = sorted({w for e in color_edges for w in e})
            if len(involved) == 0:
                involved = list(range(n))
            for q in involved:
                theta = self._angle_linear(y=y, g="cn", l=l, q=q, s=s)
                ax = self._axis_cycle(s=s, l=l, q=q)
                self._axis_op(ax)(phi=theta, wires=q)
            # Echo back with reversed orientation
            for (i, j) in color_edges:
                if pi(i) <= pi(j):
                    qml.CNOT(wires=[i, j])
                else:
                    qml.CNOT(wires=[j, i])

    def _stride_order(self, l: int) -> List[Tuple[str, int]]:
        # Odd/even alternating ordering
        if (l % 2) == 0:
            return [("CNOT", 2), ("CZ", 4), ("CNOT", 1)]
        else:
            return [("CZ", 1), ("CNOT", 4), ("CZ", 2)]

    # ---------------- Quantum circuit ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        p = int(x.shape[0])
        self._ensure_initialized(p=p)
        # Preprocess (linear and fixed): y = L @ (x - mu)
        y = self._L.dot(x - self._mu)

        n = self.n_qubits

        # Optional Hadamard fan-out
        if self.use_hadamard_preamble:
            for q in range(n):
                qml.H(wires=q)

        # Layers
        for l in range(self.depth):
            # Pre uploads
            for q in range(n):
                s_q = self.stride_set[q % len(self.stride_set)]
                theta_pre = self._angle_linear(y=y, g="pre", l=l, q=q, s=s_q)
                ax = self._axis_cycle(s=s_q, l=l, q=q)
                self._axis_op(ax)(phi=theta_pre, wires=q)

            # Entangling shells by alternating order
            for kind, s in self._stride_order(l=l):
                if kind == "CZ":
                    self._apply_echo_shell_cz(y=y, l=l, s=s)
                else:
                    self._apply_echo_shell_cnot(y=y, l=l, s=s)

            # Post uploads
            for q in range(n):
                s_q = self.stride_set[q % len(self.stride_set)]
                theta_post = self._angle_linear(y=y, g="post", l=l, q=q, s=s_q)
                # Slightly different axis bias for post by offsetting q
                ax = self._axis_cycle(s=s_q, l=l + 1, q=q + 1)
                self._axis_op(ax)(phi=theta_post, wires=q)
