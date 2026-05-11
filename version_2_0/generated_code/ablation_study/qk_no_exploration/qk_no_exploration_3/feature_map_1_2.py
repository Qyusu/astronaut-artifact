import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import pi
from typing import Optional, Sequence, List


class LiZZPSv3FeatureMap(BaseFeatureMap):
    """LiZZPS-v3: Robust Normalized Linear ZZ-Phase Scattering
    with Hybrid-inspired Mixer Diversity and deterministic round-robin ZZ couplings.

    Linear encoding only: angles are linear in centered-and-scaled inputs.

    Circuit per layer l (0-based):
      - RX(alpha_l) on all qubits (mixer diversity)
      - Optional global H^{\otimes n} insert every `hadamard_period` layers
      - Single-qubit phase encoding: RZ(v_{l,q} * theta_{sigma(l,q)}(x)) on each qubit q
      - Two-qubit ZZ scattering: IsingZZ(2 * sum_{r in S_e} w_{e,r} * theta_r(x)) on pairs from round-robin matching

    Defaults chosen for strong, stable performance on n=10 noiseless simulator.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): circuit depth (number of encoding/entangling layers). Defaults to 6.
        s_global (float, optional): global linear scale s for theta = s * z_hat. Defaults to pi/30.
        v_raw_max (int, optional): raw multiplier table maximum before deterministic mapping. Defaults to 16.
        v_max (int, optional): enforced max multiplier after mapping (in {1,..,v_max}). Defaults to 5.
        k_zz_features (int, optional): number of input features contributing to each ZZ edge. Must be 1 or 2.
            The default 2 respects the bound so ZZ phase (pre-Ising factor) stays within [-pi, pi] under worst-case clipping.
            Defaults to 2.
        mixer_angles (Optional[Sequence[float]], optional): RX mixer angle cycle. If None, uses [pi/2, pi/3, pi/4].
            Defaults to None.
        hadamard_period (int, optional): insert a global H layer every this many layers (>=1). If <=0, disabled.
            Defaults to 3.
        seed (int, optional): deterministic seed used in index/multiplier hashing. Defaults to 1234.
        mu (Optional[Sequence[float]]): per-feature mean for centering. If None, uses 0.5 for all features.
        sigma (Optional[Sequence[float]]): per-feature scale (std or robust scale). If None, uses 0.25. Values are
            clipped to a minimum of 1e-6 to avoid division by zero.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 6,
        s_global: float = pi / 30.0,
        v_raw_max: int = 16,
        v_max: int = 5,
        k_zz_features: int = 2,
        mixer_angles: Optional[Sequence[float]] = None,
        hadamard_period: int = 3,
        seed: int = 1234,
        mu: Optional[Sequence[float]] = None,
        sigma: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = max(1, int(n_layers))
        self.s_global: float = float(s_global)
        self.v_raw_max: int = max(1, int(v_raw_max))
        self.v_max: int = max(1, int(v_max))
        # enforce design bound v_max <= 5
        self.v_max = min(self.v_max, 5)

        # limit k_zz_features to <=2 to preserve the documented ZZ angle bound
        self.k_zz_features: int = 2 if int(k_zz_features) != 1 else 1

        if mixer_angles is None:
            self.mixer_angles: List[float] = [pi / 2.0, pi / 3.0, pi / 4.0]
        else:
            self.mixer_angles = [float(a) for a in mixer_angles]
            if len(self.mixer_angles) == 0:
                self.mixer_angles = [pi / 2.0, pi / 3.0, pi / 4.0]

        self.hadamard_period: int = int(hadamard_period)
        self.seed: int = int(seed)

        # store centering/scale; broadcast later on demand
        self._mu_input = None if mu is None else np.asarray(mu, dtype=float)
        self._sigma_input = None if sigma is None else np.asarray(sigma, dtype=float)

        # precompute a prime step for feature indexing (deterministic, seed-dependent)
        # choose from a small set of primes to disperse indices reproducibly
        primes = [17, 19, 23, 29, 31, 37, 41]
        self._prime_step = primes[abs(self.seed) % len(primes)]

    # -----------------------------
    # Helper utilities
    # -----------------------------
    def _broadcast_stats(self, d: int) -> tuple[np.ndarray, np.ndarray]:
        """Broadcast mu and sigma to shape (d,), with safe defaults."""
        if self._mu_input is None:
            mu = np.full(d, 0.5, dtype=float)
        else:
            if self._mu_input.size == 1:
                mu = np.full(d, float(self._mu_input.ravel()[0]), dtype=float)
            elif self._mu_input.size == d:
                mu = self._mu_input.astype(float)
            else:
                # repeat cyclically to length d for robustness
                mu = np.resize(self._mu_input.astype(float), d)

        if self._sigma_input is None:
            sigma = np.full(d, 0.25, dtype=float)
        else:
            if self._sigma_input.size == 1:
                sigma = np.full(d, float(self._sigma_input.ravel()[0]), dtype=float)
            elif self._sigma_input.size == d:
                sigma = self._sigma_input.astype(float)
            else:
                sigma = np.resize(self._sigma_input.astype(float), d)
        sigma = np.maximum(sigma, 1e-6)
        return mu, sigma

    def _theta_from_x(self, x: np.ndarray) -> np.ndarray:
        """Compute theta = s * clamp((x - mu)/sigma, -3, 3)."""
        d = int(x.shape[0])
        mu, sigma = self._broadcast_stats(d)
        z = (x.astype(float) - mu) / sigma
        z = np.clip(z, -3.0, 3.0)
        theta = self.s_global * z
        return theta

    def _map_raw_to_bounded(self, raw_val: int) -> int:
        """Deterministic mapping raw in [1, v_raw_max] -> v in [1, v_max] via ceil(raw * v_max / v_raw_max)."""
        raw_val = int(raw_val)
        v = int(np.ceil(raw_val * self.v_max / self.v_raw_max))
        # strict bounds
        if v < 1:
            v = 1
        if v > self.v_max:
            v = self.v_max
        return v

    def _raw_v_single(self, l: int, q: int) -> int:
        """Raw multiplier for single-qubit encoding at layer l, qubit q (1..v_raw_max)."""
        # simple hash-like deterministic function of indices and seed
        return ((l + 1) * (q + 3) + 7 * (self.seed % 97 + 1)) % self.v_raw_max + 1

    def _raw_w_edge_feat(self, l: int, i: int, j: int, t: int) -> int:
        """Raw multiplier for edge (i,j) feature contributor t at layer l (1..v_raw_max)."""
        a = (l + 1) * (i + 2)
        b = (j + 3) * (t + 5)
        c = (self.seed % 101) + 11
        return (a + b + c) % self.v_raw_max + 1

    def _sigma_single(self, l: int, q: int, d: int) -> int:
        """Feature index for single-qubit phase at layer l, qubit q (0-based)."""
        return (l * self.n_qubits + q) % d

    def _edge_feature_indices(self, l: int, i: int, j: int, d: int) -> List[int]:
        """Select k_zz_features deterministic feature indices for ZZ edge (i,j) at layer l."""
        idxs: List[int] = []
        base = (l + 1) * (i + 2) + (j + 3)
        step = self._prime_step
        for t in range(self.k_zz_features):
            idxs.append((base + t * step) % d)
        return idxs

    def _round_robin_pairs(self, n: int, round_idx: int) -> List[tuple[int, int]]:
        """Disjoint pairs for round-robin matching at round_idx (0-based)."""
        if n < 2:
            return []
        if n % 2 != 0:
            # for odd n, drop the last qubit each round to keep disjoint pairs
            n_eff = n - 1
        else:
            n_eff = n
        arr = list(range(n_eff))
        R = max(1, n_eff - 1)
        r = round_idx % R
        # circle method rotation r times
        for _ in range(r):
            arr = [arr[0]] + [arr[-1]] + arr[1:-1]
        pairs = [(arr[i], arr[-i - 1]) for i in range(n_eff // 2)]
        # if original n was odd, we leave the last qubit idle in this layer
        if n % 2 != 0:
            pass
        return pairs

    # -----------------------------
    # Feature map
    # -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create LiZZPS-v3 quantum feature map circuit (no measurements).

        Args:
            x (np.ndarray): input data shape is (D,), typically D=80 after PCA.
        """
        n = self.n_qubits
        L = self.n_layers
        d = int(x.shape[0])

        # Preprocess into linear angles theta
        theta = self._theta_from_x(x)

        # Initial global Hadamard to spread amplitudes
        for w in range(n):
            qml.Hadamard(wires=w)

        # Layered encoding/evolution
        for l in range(L):
            # Mixer diversity: RX(alpha_l) on all qubits
            alpha_l = self.mixer_angles[l % len(self.mixer_angles)]
            for q in range(n):
                qml.RX(phi=alpha_l, wires=q)

            # Optional periodic global H insertion
            if self.hadamard_period > 0 and ((l + 1) % self.hadamard_period == 0):
                for q in range(n):
                    qml.Hadamard(wires=q)

            # Single-qubit linear Z-phase encodings
            for q in range(n):
                feat_idx = self._sigma_single(l=l, q=q, d=d)
                raw_v = self._raw_v_single(l=l, q=q)
                v = self._map_raw_to_bounded(raw_v)
                angle_z = float(v) * float(theta[feat_idx])
                qml.RZ(phi=angle_z, wires=q)

            # Two-qubit ZZ scattering using round-robin matchings
            pairs = self._round_robin_pairs(n=n, round_idx=l)
            for (i, j) in pairs:
                feat_indices = self._edge_feature_indices(l=l, i=i, j=j, d=d)
                gamma = 0.0
                for t, r_idx in enumerate(feat_indices):
                    raw_w = self._raw_w_edge_feat(l=l, i=i, j=j, t=t)
                    w_mult = self._map_raw_to_bounded(raw_w)
                    gamma += float(w_mult) * float(theta[r_idx])
                # qml.IsingZZ implements exp(-i * phi/2 * Z⊗Z), so set phi = 2*gamma
                qml.IsingZZ(phi=2.0 * gamma, wires=[i, j])
