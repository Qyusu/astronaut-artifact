import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence, Tuple, List


class AIQPF3FeatureMap(BaseFeatureMap):
    """AIQPF-3: Alternating IQP Multi-Frequency Phase Feature Map (assignment-guaranteed).

    Design summary:
    - Per layer: D_Z (RZ) -> E_Z (CZ graph) -> H^{⊗n} -> D_X (RX) -> E_X (CZ graph).
    - Angles are strictly linear in a preprocessed vector y (optional orthonormal pre-mix P).
    - Deterministic slot assignment with offset ensures the same input index is never used
      for both Z and X rotations on the same qubit in the same layer.
    - Multi-frequency channels per basis (Z/X) enhance expressivity while maintaining stability
      via deterministic global scaling.

    Args:
        n_qubits (int): number of qubits.
        n_freq (int, optional): number of frequency channels per basis (Z/X). Default 2.
        depth_multiplier (Optional[int], optional): multiplier on minimal depth L_min = ceil(80 / (2*n*n_freq)).
            If None, set to 1 if n_qubits >= 10 else 2. Default None.
        use_premix (bool, optional): whether to apply a fixed orthonormal pre-mix P to inputs. Default True.
        premix_mode (str, optional): one of {"hadamard", "random_orthogonal", "identity"}. Default "hadamard".
        seed_premix (int, optional): RNG seed for random_orthogonal premix. Default 17.
        theta_max (float, optional): target maximum rotation magnitude after scaling. Default np.pi/2.
        train_max_abs (Optional[float], optional): estimate of max |(P x_std)_i| on training set for scaling.
            If None, defaults to 1.0 (safe for inputs mapped to [-1,1]). Default None.
        shift_offset (int, optional): deterministic offset for X-slot assignment (coprime w.r.t. 80 preferred).
            Default 41.
        x_entangler_degree (int, optional): degree of expander (circulant) graph for E_X (even number). Default 4.
    """

    def __init__(
        self,
        n_qubits: int,
        n_freq: int = 2,
        depth_multiplier: Optional[int] = None,
        use_premix: bool = True,
        premix_mode: str = "hadamard",
        seed_premix: int = 17,
        theta_max: float = float(np.pi / 2.0),
        train_max_abs: Optional[float] = None,
        shift_offset: int = 41,
        x_entangler_degree: int = 4,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_freq: int = int(max(1, n_freq))
        if depth_multiplier is None:
            self.depth_multiplier: int = 1 if self.n_qubits >= 10 else 2
        else:
            self.depth_multiplier = int(max(1, depth_multiplier))
        self.use_premix: bool = bool(use_premix)
        self.premix_mode: str = str(premix_mode).lower()
        self.seed_premix: int = int(seed_premix)
        self.theta_max: float = float(theta_max)
        self.train_max_abs: Optional[float] = None if train_max_abs is None else float(train_max_abs)
        self.shift_offset: int = int(shift_offset)
        self.x_entangler_degree: int = int(max(2, x_entangler_degree))

        # fixed input dimension (post-PCA)
        self._d_in: int = 80

        # Frequency sets (recommended defaults):
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self._omega_z_base: Tuple[float, ...] = (float(np.pi), float(np.pi * np.sqrt(2.0)))
        self._omega_x_base: Tuple[float, ...] = (float(np.pi * phi), float(np.pi * np.sqrt(3.0)))

        # Orthonormal pre-mix matrix P (80x80) if required
        self.P: Optional[np.ndarray] = None
        if self.use_premix:
            if self.premix_mode == "identity":
                self.P = np.eye(self._d_in)
            elif self.premix_mode == "hadamard":
                self.P = self._make_hadamard_80()
            else:
                # random orthogonal via seeded QR (deterministic)
                rng = np.random.default_rng(self.seed_premix)
                A = rng.normal(size=(self._d_in, self._d_in))
                Q, R = np.linalg.qr(A)
                d = np.sign(np.diag(R))
                d[d == 0.0] = 1.0
                self.P = Q * d

        # Preprocessing constants (deterministic): map [0,1] -> [-1,1]
        self._mu_default: float = 0.5
        self._std_default: float = 0.5

    # ------------------------ helpers ------------------------
    def _make_hadamard_power2(self, m: int) -> np.ndarray:
        """Construct orthonormal Walsh-Hadamard matrix of size m=2^k."""
        if m & (m - 1) != 0:
            raise ValueError("m must be a power of two for Walsh-Hadamard")
        H = np.array([[1.0]])
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        H = H / np.sqrt(m)
        return H

    def _make_hadamard_80(self) -> np.ndarray:
        """Deterministic 80x80 orthonormal matrix built from block-diagonal Hadamards (64⊕16)."""
        H64 = self._make_hadamard_power2(64)
        H16 = self._make_hadamard_power2(16)
        # block diagonal
        top = np.concatenate([H64, np.zeros((64, 16))], axis=1)
        bottom = np.concatenate([np.zeros((16, 64)), H16], axis=1)
        P = np.concatenate([top, bottom], axis=0)
        return P

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        # Deterministic centering/scaling suited for inputs in [0,1]
        return (x - self._mu_default) / self._std_default

    def _premix(self, x_std: np.ndarray) -> np.ndarray:
        if self.P is None:
            return x_std
        return self.P @ x_std

    def _scaling_factor(self, omegas: Sequence[float], y_sample: Optional[np.ndarray] = None) -> float:
        # Compute global scale s = theta_max / (Omega_max * max_abs)
        Omega_max = float(np.max(np.abs(omegas)))
        max_abs = self.train_max_abs if self.train_max_abs is not None else 1.0
        # safeguard
        if Omega_max <= 0.0:
            Omega_max = 1.0
        if max_abs <= 0.0:
            max_abs = 1.0
        return float(self.theta_max / (Omega_max * max_abs))

    def _omega_cycle(self, base: Sequence[float], count: int) -> List[float]:
        arr = list(base)
        if len(arr) == 0:
            arr = [1.0]
        if count <= len(arr):
            return arr[:count]
        # cycle deterministically
        tiled = (arr * (count // len(arr) + 1))[:count]
        return tiled

    def _edges_ring(self) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2:
            return []
        edges = set()
        for i in range(n):
            j = (i + 1) % n
            u, v = (i, j) if i < j else (j, i)
            edges.add((u, v))
        return sorted(edges)

    def _edges_circulant_expander(self, degree: int = 4) -> List[Tuple[int, int]]:
        # Deterministic circulant graph with symmetric offsets ensuring approx. degree
        n = self.n_qubits
        if n < 2:
            return []
        d = max(2, degree)
        # ensure even degree (each offset contributes degree 2)
        if d % 2 == 1:
            d += 1
        # choose a set of distinct offsets; prefer odd, co-prime small integers
        candidate_offsets = [1, 3, 5, 7, 9, 11, 13]
        offsets = candidate_offsets[: max(1, d // 2)]
        edges = set()
        for off in offsets:
            for i in range(n):
                j = (i + off) % n
                u, v = (i, j) if i < j else (j, i)
                if u != v:
                    edges.add((u, v))
        return sorted(edges)

    # ------------------------ feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of AIQPF-3 feature map.
        The input data is a sample of 80-D features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate and preprocess
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._d_in:
            raise ValueError(f"Expected x.shape == ({self._d_in},), got {x.shape}.")

        # Deterministic standardization and optional orthonormal pre-mix
        x_std = self._standardize(x)
        y = self._premix(x_std)

        # Frequencies per basis (cycle if n_freq > base length)
        omega_z = self._omega_cycle(self._omega_z_base, self.n_freq)
        omega_x = self._omega_cycle(self._omega_x_base, self.n_freq)

        # Global scaling s to control angle magnitudes
        s_z = self._scaling_factor(omega_z)
        s_x = self._scaling_factor(omega_x)

        # Minimal depth policy: L_min = ceil(80 / (2 * n * n_freq))
        n = self.n_qubits
        L_min = int(np.ceil(self._d_in / float(2 * max(1, n) * self.n_freq)))
        L = max(1, L_min * self.depth_multiplier)

        # Precompute graph edges (deterministic)
        edges_Z = self._edges_ring()
        edges_X = self._edges_circulant_expander(degree=self.x_entangler_degree)

        # Deterministic assignment with offset to enforce invariant
        D = self._d_in
        shift = self.shift_offset % D
        if shift == 0:
            shift = 1  # ensure non-zero

        # Layer loop
        for l in range(L):
            # D_Z: per-qubit angle from n_freq channels
            for q in range(n):
                theta_z = 0.0
                for f in range(self.n_freq):
                    base_idx = (l * (2 * n * self.n_freq) + q * self.n_freq + f) % D
                    i_z = base_idx
                    theta_z += omega_z[f] * s_z * float(y[i_z])
                qml.RZ(phi=float(theta_z), wires=q)

            # E_Z: ring CZ
            for (i, j) in edges_Z:
                qml.CZ(wires=(i, j))

            # H^{⊗n}
            for q in range(n):
                qml.Hadamard(wires=q)

            # D_X: per-qubit angle with offset assignment (i_x != i_z)
            for q in range(n):
                theta_x = 0.0
                for f in range(self.n_freq):
                    base_idx = (l * (2 * n * self.n_freq) + q * self.n_freq + f) % D
                    i_x = (base_idx + shift) % D
                    theta_x += omega_x[f] * s_x * float(y[i_x])
                qml.RX(phi=float(theta_x), wires=q)

            # E_X: expander CZ (circulant degree-4 by default)
            for (i, j) in edges_X:
                qml.CZ(wires=(i, j))
