import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple


class TriAxisEPEv132FeatureMap(BaseFeatureMap):
    """TriAxis‑EPE v13.2 feature map with deterministic logical→physical mapping,
    tri-axial singles, and echoed-palindromic ZZ entanglers.

    The implementation follows the idea at runtime with deterministic, device-agnostic
    constructions and frozen defaults suitable for Q=10.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of encoding repetitions (depth). Defaults to 3.
        degree (int, optional): expander graph degree (even). Defaults to 4.
        lambda_c (float, optional): axis gain for C-axis singles. Defaults to 1.0.
        lambda_u (float, optional): axis gain for U-axis singles. Defaults to 0.9.
        lambda_v (float, optional): axis gain for V-axis singles. Defaults to 0.9.
        beta_c (float, optional): exponent for C-axis robust scaling. Defaults to 0.9.
        beta_u (float, optional): exponent for U-axis robust scaling. Defaults to 0.9.
        beta_v (float, optional): exponent for V-axis robust scaling. Defaults to 0.9.
        single_scale (float, optional): global singles scaling. Defaults to 0.85.
        zz_scale (float, optional): global ZZ scaling. Defaults to 0.6.
        use_quantized_alpha (bool, optional): quantize alpha_t to {0.25,0.5,0.75}. Defaults to True.
        seed (int, optional): deterministic seed for internal constructions. Defaults to 777.
    """

    # canonical input dimensionality after PCA
    D_CANON: int = 80
    # angle cap for robustness
    PHI_MAX: float = np.pi / 4.0

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        degree: int = 4,
        lambda_c: float = 1.0,
        lambda_u: float = 0.9,
        lambda_v: float = 0.9,
        beta_c: float = 0.9,
        beta_u: float = 0.9,
        beta_v: float = 0.9,
        single_scale: float = 0.85,
        zz_scale: float = 0.6,
        use_quantized_alpha: bool = True,
        seed: int = 777,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        self.degree: int = int(max(2, degree + (degree % 2 == 1)))  # ensure even degree

        # singles hyperparameters
        self.lambda_c: float = float(lambda_c)
        self.lambda_u: float = float(lambda_u)
        self.lambda_v: float = float(lambda_v)
        self.beta_c: float = float(beta_c)
        self.beta_u: float = float(beta_u)
        self.beta_v: float = float(beta_v)
        self.single_scale: float = float(single_scale)

        # ZZ scaling
        self.zz_scale: float = float(zz_scale)

        # misc
        self.use_quantized_alpha: bool = bool(use_quantized_alpha)
        self.seed: int = int(seed)

        # precompute block transforms B^{(s)} for s in {16,8} and axes {C,U,V}
        self._B: Dict[Tuple[str, int], np.ndarray] = {}
        self._build_block_transforms()

        # deterministic orthonormal projection P (80 x Q)
        self._P: np.ndarray = self._build_projection_matrix()

        # deterministic circulant expander rounds (coverage-before-reuse)
        self._rounds: List[List[Tuple[int, int]]] = self._build_circulant_rounds(
            Q=self.n_qubits, degree=self.degree
        )

        # alpha schedule per layer (deterministic)
        self._alpha: np.ndarray = self._build_alpha_schedule(self.n_layers)

        # fixed robust scale proxies for multi-resolution blocks (simple floor proxies)
        # s=16 -> scale ~ sqrt(16)/2, s=8 -> sqrt(8)/2
        self._scale_proxy: Dict[int, float] = {16: np.sqrt(16) / 2.0, 8: np.sqrt(8) / 2.0}

    # ------------------------
    # internal deterministic builders
    # ------------------------
    def _hadamard(self, n: int) -> np.ndarray:
        """Sylvester-type Hadamard (n must be power of 2), normalized to be orthonormal."""
        if n == 1:
            return np.array([[1.0]], dtype=float)
        assert (n & (n - 1)) == 0, "Hadamard size must be power of 2"
        H1 = self._hadamard(n // 2)
        top = np.concatenate([H1, H1], axis=1)
        bottom = np.concatenate([H1, -H1], axis=1)
        H = np.concatenate([top, bottom], axis=0)
        return H / np.sqrt(n)

    def _dct_matrix(self, n: int) -> np.ndarray:
        """Orthonormal DCT-II matrix of size n x n (real)."""
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        M = np.cos(np.pi * (m + 0.5) * k / n)
        M[0, :] *= 1.0 / np.sqrt(2.0)
        M *= np.sqrt(2.0 / n)
        return M

    def _random_ortho(self, n: int, seed: int) -> np.ndarray:
        """Deterministic Haar-like orthonormal block via QR with fixed seed."""
        rng = np.random.RandomState(seed)
        A = rng.normal(size=(n, n))
        Q, R = np.linalg.qr(A)
        # fix sign to make deterministic
        signs = np.sign(np.diag(R))
        signs[signs == 0.0] = 1.0
        Q = Q * signs
        return Q

    def _block_diag_repeat(self, B: np.ndarray, repeats: int) -> np.ndarray:
        """Block-diagonal matrix with B repeated along the diagonal 'repeats' times."""
        return np.kron(np.eye(repeats), B)

    def _build_block_transforms(self) -> None:
        D = self.D_CANON
        assert D % 16 == 0 and D % 8 == 0
        # axis C: Hadamard blocks
        H16 = self._hadamard(16)
        H8 = self._hadamard(8)
        self._B[("C", 16)] = self._block_diag_repeat(H16, D // 16)
        self._B[("C", 8)] = self._block_diag_repeat(H8, D // 8)
        # axis U: DCT blocks
        C16 = self._dct_matrix(16)
        C8 = self._dct_matrix(8)
        self._B[("U", 16)] = self._block_diag_repeat(C16, D // 16)
        self._B[("U", 8)] = self._block_diag_repeat(C8, D // 8)
        # axis V: random orthonormal blocks (frozen seeds)
        V16 = self._random_ortho(16, seed=self.seed + 131)
        V8 = self._random_ortho(8, seed=self.seed + 271)
        self._B[("V", 16)] = self._block_diag_repeat(V16, D // 16)
        self._B[("V", 8)] = self._block_diag_repeat(V8, D // 8)

    def _build_projection_matrix(self) -> np.ndarray:
        """Deterministic orthonormal projection P in R^{80xQ} using canonical
        block-Hadamard basis; choose the first Q columns (orthonormal columns)."""
        D = self.D_CANON
        Q = self.n_qubits
        # base orthonormal 80x80 from 16-block Hadamards
        H16 = self._hadamard(16)
        B = self._block_diag_repeat(H16, D // 16)  # 80x80 orthonormal
        if Q <= D:
            P = B[:, :Q].copy()
        else:
            # pad with zeros columns for Q > 80 (extra qubits get zero angles)
            pad = np.zeros((D, Q - D), dtype=float)
            P = np.concatenate([B, pad], axis=1)
        # columns are orthonormal when Q<=D
        return P

    def _generators(self, Q: int, degree: int) -> List[int]:
        gens: List[int] = []
        half = degree // 2
        for j in range(1, half + 1):
            g = int(np.round(j * Q / degree)) % Q
            if g == 0:
                g = 1
            if g not in gens and (Q - g) not in gens:
                gens.append(g)
        return gens

    def _build_circulant_rounds(self, Q: int, degree: int) -> List[List[Tuple[int, int]]]:
        """Build expander edge schedule grouped by generators to ensure coverage-before-reuse.
        Each sublist contains disjoint edges for parallel-friendly application.
        """
        if Q < 2:
            return []
        gens = self._generators(Q, degree)
        rounds: List[List[Tuple[int, int]]] = []
        for g in gens:
            seen = set()
            edges: List[Tuple[int, int]] = []
            for u in range(Q):
                v = (u + g) % Q
                a, b = (u, v) if u < v else (v, u)
                if a == b:
                    continue
                key = (a, b)
                if key in seen:
                    continue
                seen.add(key)
                edges.append(key)
            rounds.append(edges)
        return rounds

    def _build_alpha_schedule(self, L: int) -> np.ndarray:
        # mapping: alpha_t = clip(a0 + a1*tanh(kappa*c_t), alpha_min, alpha_max)
        a0, a1, kappa = 0.15, 0.8, 3.0
        alpha_min, alpha_max = 0.2, 0.8
        if L == 1:
            c = np.array([0.5])
        else:
            c = np.linspace(0.1, 1.0, L)
        alpha = a0 + a1 * np.tanh(kappa * c)
        alpha = np.clip(alpha, alpha_min, alpha_max)
        if self.use_quantized_alpha:
            levels = np.array([0.25, 0.5, 0.75])
            alpha = levels[np.argmin(np.abs(alpha[:, None] - levels[None, :]), axis=1)]
        return alpha.astype(float)

    # ------------------------
    # helpers
    # ------------------------
    def _std_coords(self, B_key: Tuple[str, int], x: np.ndarray) -> np.ndarray:
        """Compute standardized coordinates s^{B,s}(x) with frozen scale proxy."""
        B = self._B[B_key]  # (80 x 80)
        s = B @ x  # linear orthonormal transform
        s /= (self._scale_proxy[B_key[1]] + 1e-9)
        return s

    def _axis_mix(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute axis-wise mixed coordinates (combine s=16 and s=8) with exponents and gains."""
        y: Dict[str, np.ndarray] = {}
        # C axis
        sC16 = self._std_coords(("C", 16), x)
        sC8 = self._std_coords(("C", 8), x)
        vC = np.sign(sC16) * np.abs(sC16) ** self.beta_c
        vC += np.sign(sC8) * np.abs(sC8) ** self.beta_c
        vC *= (self.lambda_c / np.sqrt(2.0))
        y["C"] = vC
        # U axis
        sU16 = self._std_coords(("U", 16), x)
        sU8 = self._std_coords(("U", 8), x)
        vU = np.sign(sU16) * np.abs(sU16) ** self.beta_u
        vU += np.sign(sU8) * np.abs(sU8) ** self.beta_u
        vU *= (self.lambda_u / np.sqrt(2.0))
        y["U"] = vU
        # V axis
        sV16 = self._std_coords(("V", 16), x)
        sV8 = self._std_coords(("V", 8), x)
        vV = np.sign(sV16) * np.abs(sV16) ** self.beta_v
        vV += np.sign(sV8) * np.abs(sV8) ** self.beta_v
        vV *= (self.lambda_v / np.sqrt(2.0))
        y["V"] = vV
        return y

    def _clip_angle(self, phi: float) -> float:
        return float(np.clip(phi, -self.PHI_MAX, self.PHI_MAX))

    # ------------------------
    # public API
    # ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriAxis‑EPE v13.2 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D array of length 80 (pad/truncate deterministically if needed)
        D = self.D_CANON
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < D:
            # pad with zeros if shorter
            x = np.pad(x, (0, D - x.size))
        elif x.size > D:
            x = x[:D]

        Q = self.n_qubits
        if Q == 0:
            return

        # precompute axis mixes and projection
        axis_vecs = self._axis_mix(x)  # dict with keys 'C','U','V' -> R^{80}
        P = self._P  # (80 x Q)

        # project logical features into physical coordinates
        vC_phys = (P.T @ axis_vecs["C"]) if Q > 0 else np.zeros(0)
        vU_phys = (P.T @ axis_vecs["U"]) if Q > 0 else np.zeros(0)
        vV_phys = (P.T @ axis_vecs["V"]) if Q > 0 else np.zeros(0)
        v_phys_total = (vC_phys + vU_phys + vV_phys) / np.sqrt(3.0)

        # main layered construction
        for t in range(self.n_layers):
            alpha_t = self._alpha[t]

            # Tri-axial singles (coverage-before-reuse: each qubit receives C->U->V before next reuse)
            theta_z = alpha_t * self.single_scale * vC_phys
            theta_x = alpha_t * self.single_scale * vU_phys
            theta_y = alpha_t * self.single_scale * vV_phys

            for q in range(Q):
                # clip angles for robustness
                zq = self._clip_angle(theta_z[q])
                xq = self._clip_angle(theta_x[q])
                yq = self._clip_angle(theta_y[q])
                qml.RZ(phi=zq, wires=q)
                qml.RX(phi=xq, wires=q)
                qml.RY(phi=yq, wires=q)

            # Build canonical physical ZZ couplings via projected rank-1 objective
            # G_hat = alpha_t * zz_scale * (v_phys_total v_phys_total^T)
            G_scale = alpha_t * self.zz_scale

            # Echoed-palindromic ZZ over circulant rounds (coverage-before-reuse)
            for edges in self._rounds:
                if not edges:
                    continue
                # forward half
                for (u, v) in edges:
                    ang = G_scale * v_phys_total[u] * v_phys_total[v]
                    ang = self._clip_angle(0.5 * ang)
                    qml.IsingZZ(phi=ang, wires=[u, v])
                # global echo pulse (spin-echo style)
                for q in range(Q):
                    qml.PauliX(wires=q)
                # reverse half (palindrome)
                for (u, v) in reversed(edges):
                    ang = G_scale * v_phys_total[u] * v_phys_total[v]
                    ang = self._clip_angle(0.5 * ang)
                    qml.IsingZZ(phi=ang, wires=[u, v])
