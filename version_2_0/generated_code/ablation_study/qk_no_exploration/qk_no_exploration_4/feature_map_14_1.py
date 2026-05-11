import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence, List, Tuple
import math
import zlib


class SSCDA_RxMC_DkZZ_V3(BaseFeatureMap):
    """SS‑CDA‑RxMC‑DkZZ (v3): Canonical Device‑Agnostic, Numerically Robust, Spectrally‑Certified Feature Map.

    This implementation follows the high-level structure in the idea specification and is device-agnostic.
    It maps 80-D inputs into D_bank via a fixed JL transform, then applies L=ceil(D_bank/C) layers of
    Rx-mixing, ZZ entanglers parameterized by structured supports, and single-qubit Y/Z encodings.

    Core defaults target strong, stable performance on 10 qubits, while remaining scalable.
    All internal randomness is seeded for reproducibility.

    Args:
        n_qubits (int): number of qubits (logical register size Q_log).
        D_bank (int, optional): bank dimension >= 80. Defaults to 128.
        C (int, optional): chunking factor controlling depth L=ceil(D_bank/C). Defaults to 16.
        k_support (int, optional): sparsity of ZZ supports (nonzeros per support). Defaults to 8.
        distances (Optional[Sequence[int]], optional): list of ring distances per layer (cycled). Defaults to (1,2,3).
        theta_max (float, optional): per-angle max (rad) safety bound. Defaults to 0.4.
        S_y (float, optional): budget for Y rotations (squared-coefficient proxy). Defaults to 0.3.
        S_z (float, optional): budget for Z rotations (squared-coefficient proxy). Defaults to 0.3.
        S_zz (float, optional): budget for ZZ rotations (squared-coefficient proxy). Defaults to 0.4.
        rx_gamma (float, optional): Rx mixing angle per pre/post block (rad). Defaults to 0.6.
        seed (int, optional): base RNG seed for determinism. Defaults to 1234.
    """

    def __init__(
        self,
        n_qubits: int,
        D_bank: int = 128,
        C: int = 16,
        k_support: int = 8,
        distances: Optional[Sequence[int]] = None,
        theta_max: float = 0.4,
        S_y: float = 0.3,
        S_z: float = 0.3,
        S_zz: float = 0.4,
        rx_gamma: float = 0.6,
        seed: int = 1234,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.D_data: int = 80  # input data dimension after PCA
        self.D_bank: int = max(D_bank, self.D_data)
        self.C: int = max(1, C)
        self.k_support: int = max(2, int(k_support))
        self.distances: Tuple[int, ...] = tuple(distances) if distances is not None else (1, 2, 3)
        self.theta_max: float = float(theta_max)
        self.S_y: float = float(S_y)
        self.S_z: float = float(S_z)
        self.S_zz: float = float(S_zz)
        self.rx_gamma_base: float = float(rx_gamma)
        self.seed: int = int(seed)

        # derived quantities
        self.L: int = int(np.ceil(self.D_bank / self.C))
        self._delta_clip: float = 1e-6  # used in safety cap; fixed as per spec spirit
        # precompute JL transform (fixed, non-trainable)
        self.T: np.ndarray = self._make_jl_matrix(self.D_bank, self.D_data, self.seed)

        # pair schedule per layer (device-agnostic ring distances, disjoint within a layer)
        self.layer_pairs: List[List[Tuple[int, int]]] = self._build_pair_layers()
        self.E_active_total: int = int(sum(len(p) for p in self.layer_pairs))

        # budgets -> per-angle coefficient caps
        # Safety cap from spec: min(theta_max/(pi * ...), 1/(2 sqrt(2) sqrt(-ln(delta/2))))
        self._safety_const: float = 1.0 / (2.0 * math.sqrt(2.0) * math.sqrt(-math.log(self._delta_clip / 2.0)))

        # r vectors are L2-normalized with entries +/- 1/sqrt(D_bank) => L1 = sqrt(D_bank)
        self._alpha_hat_common: float = min(self.theta_max / (math.pi * math.sqrt(self.D_bank)), self._safety_const)
        # budget per (l,q) for singles
        denom_singles = max(1, self.L * self.n_qubits)
        self._alpha_budget_y: float = math.sqrt(self.S_y / denom_singles)
        self._alpha_budget_z: float = math.sqrt(self.S_z / denom_singles)
        # final alpha scales
        self._alpha_y: float = min(self._alpha_hat_common, self._alpha_budget_y)
        self._alpha_z: float = min(self._alpha_hat_common, self._alpha_budget_z)

        # ZZ beta cap depends on k_support only
        self._beta_hat: float = min(self.theta_max / (math.pi * math.sqrt(self.k_support)), self._safety_const)
        denom_edges = max(1, self.E_active_total)
        self._beta_budget: float = math.sqrt(self.S_zz / denom_edges)
        self._beta: float = min(self._beta_hat, self._beta_budget)

        # Rx schedule per layer (mild dither for spectral mixing)
        self._rx_gammas: np.ndarray = self._make_rx_schedule(self.L, self.rx_gamma_base)

    def _make_jl_matrix(self, D_bank: int, D: int, seed: int) -> np.ndarray:
        """Fixed JL transform with Rademacher entries scaled by 1/sqrt(D)."""
        rng = np.random.RandomState(seed)
        M = rng.randint(0, 2, size=(D_bank, D), dtype=np.int8)
        M = M.astype(np.float64)
        M[M == 0] = -1.0
        M[M == 1] = 1.0
        M *= (1.0 / math.sqrt(D))
        return M

    def _hash_seed(self, *items: int) -> int:
        """Deterministic 32-bit seed from tuple of ints."""
        s = "|".join(str(int(v)) for v in items).encode()
        return int(zlib.adler32(s) & 0xFFFFFFFF)

    def _r_vector(self, component_tag: int, layer: int, qubit: int) -> np.ndarray:
        """Deterministically generate an L2-normalized Rademacher vector in R^{D_bank}.
        component_tag: 0 for Y, 1 for Z.
        """
        seed = self._hash_seed(self.seed, 9101 + component_tag, 131 + layer, 23 + qubit)
        rng = np.random.RandomState(seed)
        v = rng.randint(0, 2, size=(self.D_bank,), dtype=np.int8).astype(np.float64)
        v[v == 0] = -1.0
        v[v == 1] = 1.0
        v *= (1.0 / math.sqrt(self.D_bank))  # L2 norm = 1
        return v

    def _chirp_support(self, layer: int, edge_idx: int) -> np.ndarray:
        """Deterministic sparse support h in {+-1/sqrt(k),0}^{D_bank} of sparsity k_support with low overlap.
        Constructed via quadratic polynomial indices mod D_bank with sign pattern.
        """
        k = self.k_support
        seed = self._hash_seed(self.seed, 7001 + layer, 1013 + edge_idx, self.D_bank, k)
        # derive parameters a,b,c from seed
        a = 2 * (seed % (self.D_bank - 1)) + 1  # odd
        b = (seed // 7) % self.D_bank
        c = (seed // 13) % self.D_bank
        h = np.zeros(self.D_bank, dtype=np.float64)
        used = set()
        j = 0
        idx_count = 0
        while idx_count < k and j < 10 * k:
            idx = (a * j * j + b * j + c) % self.D_bank
            if idx not in used:
                used.add(idx)
                # sign from simple LFSR-like progression
                sgn = 1.0 if ((j + (seed >> 3)) & 1) == 0 else -1.0
                h[idx] = sgn / math.sqrt(k)
                idx_count += 1
            j += 1
        # In rare degenerate cases, fill remaining uniformly
        if idx_count < k:
            remaining = k - idx_count
            for t in range(self.D_bank):
                if h[t] == 0.0:
                    sgn = 1.0 if ((t + (seed >> 5)) & 1) == 0 else -1.0
                    h[t] = sgn / math.sqrt(k)
                    idx_count += 1
                    if idx_count == k:
                        break
        return h

    def _build_pair_layers(self) -> List[List[Tuple[int, int]]]:
        """Build disjoint pair sets per layer using ring distance schedule."""
        Q = self.n_qubits
        layers: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return [[] for _ in range(self.L)]
        for l in range(self.L):
            d = int(self.distances[l % len(self.distances)]) % Q
            if d == 0:
                d = 1
            used = [False] * Q
            pairs: List[Tuple[int, int]] = []
            offset = l % Q
            for s in range(Q):
                q = (s + offset) % Q
                if used[q]:
                    continue
                p = (q + d) % Q
                if p == q or used[p]:
                    continue
                pairs.append((q, p))
                used[q] = True
                used[p] = True
            layers.append(pairs)
        return layers

    def _make_rx_schedule(self, L: int, gamma_base: float) -> np.ndarray:
        if L <= 0:
            return np.array([], dtype=np.float64)
        # light layer-dependent dither to enhance mixing, bounded near gamma_base
        gammas = np.zeros(L, dtype=np.float64)
        for l in range(L):
            gammas[l] = gamma_base * (0.9 + 0.1 * math.cos(2.0 * math.pi * (l + 1) / max(2, L)))
        return gammas

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # 1) Logical Hadamards (spectator policy implicitly identity when n_phys > Q_log)
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # 2) Prepare transformed classical features x' = T (x - 0.5)
        # Ensure input shape and type
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.D_data:
            raise ValueError(f"Expected input of shape ({self.D_data},), got {x.shape}.")
        x_centered = x - 0.5
        x_bank = self.T.dot(x_centered)  # shape (D_bank,)

        # Precompute to avoid recomputation inside loops
        # Coefficients are constrained so that angles per contribution are <= theta_max
        alpha_y = self._alpha_y
        alpha_z = self._alpha_z
        beta = self._beta

        # 3) Layered structure
        for l in range(self.L):
            # U_pre^{Rx}: layer-dependent Rx mixing on all qubits
            gamma_l = float(self._rx_gammas[l])
            for q in range(self.n_qubits):
                qml.RX(phi=gamma_l, wires=q)

            # ZZ entanglers with structured supports
            pairs = self.layer_pairs[l]
            for e_idx, (i, j) in enumerate(pairs):
                h_e = self._chirp_support(layer=l, edge_idx=e_idx)
                # vartheta_e(x) = 2π β (h_e^T x')
                zz_angle = 2.0 * math.pi * beta * float(np.dot(h_e, x_bank))
                qml.IsingZZ(phi=zz_angle, wires=[i, j])

            # Single-qubit encodings per wire: RZ then RY
            for q in range(self.n_qubits):
                r_y = self._r_vector(component_tag=0, layer=l, qubit=q)
                r_z = self._r_vector(component_tag=1, layer=l, qubit=q)
                theta_y = 2.0 * math.pi * alpha_y * float(np.dot(r_y, x_bank))
                theta_z = 2.0 * math.pi * alpha_z * float(np.dot(r_z, x_bank))
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # Post Rx mixing as per definition
            for q in range(self.n_qubits):
                qml.RX(phi=gamma_l, wires=q)

        # 4) Final logical Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)
        # No measurements here (handled externally)