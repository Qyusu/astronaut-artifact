import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional


class TriAxisEPEv13QuantEqBandNorm(BaseFeatureMap):
    """TriAxis‑EPE v13‑QuantEq‑BandNorm (Device‑Robust v3 — Linear‑Guaranteed).

    - Linear angles: no runtime clamping; all scales are precomputed to satisfy |theta|<=theta_max
      for any x in [0,1]^80.
    - Tri-axial singles (RZ/RX/RY) using two band resolutions (16, 8) per axis.
    - Echoed-palindromic ZZ with deterministic circulant expander edges.
    - Logical (80-D) to physical (Q) mapping via orthonormal projection P (80xQ).

    Args:
        n_qubits (int): number of qubits
        n_layers (Optional[int], optional): number of encoding layers. If None, set to
            max(2, ceil(80/n_qubits)). Defaults to None.
        degree (int, optional): expander graph degree (even). Defaults to 4.
        theta_max (float, optional): analytical per-gate angle cap. Defaults to pi/4.
        gamma_safety (float, optional): safety factor applied to analytical bounds. Defaults to 0.9.
        single_scale (float, optional): global singles scaling. Defaults to 0.9.
        zz_scale (float, optional): global ZZ scaling. Defaults to 0.7.
        use_quantized_alpha (bool, optional): quantize alpha_t to {0.25,0.5,0.75}. Defaults to True.
        seed (int, optional): deterministic seed for random orthonormal blocks. Defaults to 1234.
    """

    # canonical input dimension
    D_CANON: int = 80

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        degree: int = 4,
        theta_max: float = float(np.pi / 4.0),
        gamma_safety: float = 0.9,
        single_scale: float = 0.9,
        zz_scale: float = 0.7,
        use_quantized_alpha: bool = True,
        seed: int = 1234,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.degree: int = int(max(2, degree + (degree % 2)))  # ensure even degree
        self.theta_max: float = float(theta_max)
        self.gamma_safety: float = float(gamma_safety)
        self.single_scale: float = float(single_scale)
        self.zz_scale: float = float(zz_scale)
        self.use_quantized_alpha: bool = bool(use_quantized_alpha)
        self.seed: int = int(seed)

        # layers
        if n_layers is None:
            # coverage-friendly default
            self.n_layers: int = int(max(2, int(np.ceil(self.D_CANON / max(1, n_qubits)))))
        else:
            self.n_layers: int = int(max(1, n_layers))

        # Build canonical orthonormal block transforms for axes {C,U,V} and bands {16,8}
        self._B: Dict[Tuple[str, int], np.ndarray] = {}
        self._build_block_transforms()

        # Deterministic logical->physical projection P in R^{80xQ}
        self._P: np.ndarray = self._build_projection_matrix()

        # Deterministic circulant expander grouped into disjoint edge rounds
        self._rounds: List[List[Tuple[int, int]]] = self._build_circulant_rounds(
            Q=self.n_qubits, degree=self.degree
        )

        # Alpha schedule per layer (deterministic, optionally quantized)
        self._alpha: np.ndarray = self._build_alpha_schedule(self.n_layers)
        self._alpha_max: float = float(np.max(self._alpha)) if self._alpha.size else 1.0

        # Build band-normalized linear maps and their physical projections
        # N_{B,s} rows are normalized by row-positive-sum -> guarantees |N_{B,s} x|_inf <= 1 on [0,1]^80
        self._N: Dict[Tuple[str, int], np.ndarray] = self._build_band_normalized_maps()

        # Combine bands per axis (equal weights); produce physical maps M_phys_B in R^{Qx80}
        self._M_phys: Dict[str, np.ndarray] = {}
        for axis in ("C", "U", "V"):
            N16 = self._N[(axis, 16)]
            N8 = self._N[(axis, 8)]
            M_axis = 0.5 * (N16 + N8)  # 80x80
            self._M_phys[axis] = self._P.T @ M_axis  # Qx80

        # Compute worst-case row positive-sum bounds on physical maps per axis
        self._U_phys_max: Dict[str, float] = {
            axis: self._row_positive_sum_max(self._M_phys[axis]) for axis in ("C", "U", "V")
        }

        # Final frozen multipliers ensuring |theta|<=theta_max without runtime clamping
        self._Lambda: Dict[str, float] = {}
        for axis in ("C", "U", "V"):
            denom = max(self._U_phys_max[axis], 1e-12)
            self._Lambda[axis] = (
                self.gamma_safety * self.theta_max / (self._alpha_max * self.single_scale * denom)
            )

        # ZZ bound across scheduled axis pairs (sum/diff share same bound)
        # schedule cycles through (C,U),(U,V),(V,C)
        combos = [("C", "U"), ("U", "V"), ("V", "C")]
        smax = 0.0
        for a, b in combos:
            smax = max(smax, self._U_phys_max[a] + self._U_phys_max[b])
        denomZZ = max(smax, 1e-12)
        self._Theta_ZZ: float = (
            self.gamma_safety * self.theta_max / (self._alpha_max * self.zz_scale * denomZZ)
        )

    # ------------------------
    # Builders
    # ------------------------
    def _hadamard(self, n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1.0]], dtype=float)
        assert (n & (n - 1)) == 0, "Hadamard size must be power of 2"
        H = self._hadamard(n // 2)
        top = np.concatenate([H, H], axis=1)
        bottom = np.concatenate([H, -H], axis=1)
        return np.concatenate([top, bottom], axis=0) / np.sqrt(n)

    def _dct(self, n: int) -> np.ndarray:
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        M = np.cos(np.pi * (m + 0.5) * k / n)
        M[0, :] *= 1.0 / np.sqrt(2.0)
        M *= np.sqrt(2.0 / n)
        return M

    def _rand_ortho(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        A = rng.normal(size=(n, n))
        Q, R = np.linalg.qr(A)
        s = np.sign(np.diag(R))
        s[s == 0.0] = 1.0
        return Q * s

    def _blkdiag(self, B: np.ndarray, repeats: int) -> np.ndarray:
        return np.kron(np.eye(repeats), B)

    def _build_block_transforms(self) -> None:
        D = self.D_CANON
        assert D % 16 == 0 and D % 8 == 0
        # C axis: Hadamard blocks
        H16 = self._hadamard(16)
        H8 = self._hadamard(8)
        self._B[("C", 16)] = self._blkdiag(H16, D // 16)
        self._B[("C", 8)] = self._blkdiag(H8, D // 8)
        # U axis: DCT blocks
        C16 = self._dct(16)
        C8 = self._dct(8)
        self._B[("U", 16)] = self._blkdiag(C16, D // 16)
        self._B[("U", 8)] = self._blkdiag(C8, D // 8)
        # V axis: random orthonormal blocks
        V16 = self._rand_ortho(16, self.seed + 101)
        V8 = self._rand_ortho(8, self.seed + 211)
        self._B[("V", 16)] = self._blkdiag(V16, D // 16)
        self._B[("V", 8)] = self._blkdiag(V8, D // 8)

    def _build_projection_matrix(self) -> np.ndarray:
        D = self.D_CANON
        Q = self.n_qubits
        # Use 16-block Hadamard basis columns as deterministic orthonormal columns
        H16 = self._hadamard(16)
        Bfull = self._blkdiag(H16, D // 16)  # 80x80
        if Q <= D:
            return Bfull[:, :Q].copy()
        pad = np.zeros((D, Q - D), dtype=float)
        return np.concatenate([Bfull, pad], axis=1)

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
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                edges.append((a, b))
            rounds.append(edges)
        return rounds

    def _build_alpha_schedule(self, L: int) -> np.ndarray:
        # alpha_t = clip(a0 + a1*tanh(kappa*c_t), alpha_min, alpha_max)
        a0, a1, kappa = 0.15, 0.8, 3.0
        alpha_min, alpha_max = 0.2, 0.8
        if L == 0:
            return np.array([], dtype=float)
        c = np.linspace(0.15, 1.0, L)
        alpha = a0 + a1 * np.tanh(kappa * c)
        alpha = np.clip(alpha, alpha_min, alpha_max)
        if self.use_quantized_alpha:
            levels = np.array([0.25, 0.5, 0.75])
            alpha = levels[np.argmin(np.abs(alpha[:, None] - levels[None, :]), axis=1)]
        return alpha.astype(float)

    def _row_positive_sum(self, M: np.ndarray) -> np.ndarray:
        return np.sum(np.maximum(M, 0.0), axis=1)

    def _row_positive_sum_max(self, M: np.ndarray) -> float:
        if M.size == 0:
            return 0.0
        return float(np.max(self._row_positive_sum(M)))

    def _band_normalize(self, T: np.ndarray) -> np.ndarray:
        # Normalize each row by the sum of positive entries (analytical worst-case bound on [0,1]^D)
        pos = self._row_positive_sum(T)
        denom = np.where(pos > 1e-12, pos, 1.0)
        return T / denom[:, None]

    def _build_band_normalized_maps(self) -> Dict[Tuple[str, int], np.ndarray]:
        N: Dict[Tuple[str, int], np.ndarray] = {}
        for axis in ("C", "U", "V"):
            for s in (16, 8):
                T = self._B[(axis, s)]  # 80x80
                N[(axis, s)] = self._band_normalize(T)
        return N

    # ------------------------
    # Feature map
    # ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare input
        D = self.D_CANON
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < D:
            x = np.pad(x, (0, D - x.size))
        elif x.size > D:
            x = x[:D]

        Q = self.n_qubits
        if Q == 0:
            return

        # Precompute physical linear features per axis: sB_phys = M_phys_B @ x
        sC_phys = self._M_phys["C"] @ x  # (Q,)
        sU_phys = self._M_phys["U"] @ x
        sV_phys = self._M_phys["V"] @ x

        # Layered circuit
        axis_pairs_cycle = [("C", "U"), ("U", "V"), ("V", "C")]

        for t in range(self.n_layers):
            alpha_t = self._alpha[t] if self._alpha.size else 1.0

            # Tri-axial singles (RZ from C, RX from U, RY from V)
            for q in range(Q):
                z = alpha_t * self.single_scale * self._Lambda["C"] * sC_phys[q]
                xang = alpha_t * self.single_scale * self._Lambda["U"] * sU_phys[q]
                yang = alpha_t * self.single_scale * self._Lambda["V"] * sV_phys[q]
                qml.RZ(phi=z, wires=q)
                qml.RX(phi=xang, wires=q)
                qml.RY(phi=yang, wires=q)

            # Sum/difference channel schedule: t%4 in {0,1} -> sum, {2,3} -> difference
            diff_mode = (t % 4) in (2, 3)

            for ridx, edges in enumerate(self._rounds):
                if not edges:
                    continue
                A, B = axis_pairs_cycle[(t + ridx) % len(axis_pairs_cycle)]
                a_vec = sC_phys if A == "C" else (sU_phys if A == "U" else sV_phys)
                b_vec = sC_phys if B == "C" else (sU_phys if B == "U" else sV_phys)

                # forward half
                for (u, v) in edges:
                    val = (a_vec[u] - b_vec[v]) if diff_mode else (a_vec[u] + b_vec[v])
                    phi = alpha_t * self.zz_scale * self._Theta_ZZ * val
                    qml.IsingZZ(phi=phi, wires=[u, v])

                # global echo
                for q in range(Q):
                    qml.PauliX(wires=q)

                # reverse half (palindrome)
                for (u, v) in reversed(edges):
                    val = (a_vec[u] - b_vec[v]) if diff_mode else (a_vec[u] + b_vec[v])
                    phi = alpha_t * self.zz_scale * self._Theta_ZZ * val
                    qml.IsingZZ(phi=phi, wires=[u, v])
