import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Optional


class CWHIPFeatureMap(BaseFeatureMap):
    """C-WHIP (final): Chirp‑Modulated Walsh–Hadamard Interference Phases

    Data-adaptive, qubit-agnostic feature map implementing per-layer
    H -> RZ(θ) -> ring IsingZZ -> RX(pi/2) with chirp-modulated inputs.

    Args:
        n_qubits (int): number of qubits.
        layers_mult (int, optional): repetition multiplier over the coverage schedule L=ceil(80/n_qubits). Defaults to 1.
        ent_angle (float, optional): entangling strength ζ in e^{i ζ Z⊗Z}. Defaults to np.pi/4.
        alpha_s (float, optional): global scaling multiplier for data-adaptive s_0. Defaults to 1.0.
        gamma (float, optional): small deterministic layer modulation amplitude. Defaults to 0.125.
        scale_quantile (float, optional): quantile for empirical scale s_0 computation per input. Defaults to 0.99.
        use_chirp (bool, optional): enable ±1 chirp modulation per layer. Defaults to True.
        use_permutation (bool, optional): enable deterministic coordinate permutation per layer. Defaults to True.
        seed (int, optional): seed for deterministic row selection and permutations. Defaults to 13.

    Notes:
        - Input dimension is fixed to 80 (PCA-compressed, normalized to [0,1]).
        - The map adapts to any n_qubits; performance target n_qubits=10.
    """

    def __init__(
        self,
        n_qubits: int,
        layers_mult: int = 1,
        ent_angle: float = np.pi / 4,
        alpha_s: float = 1.0,
        gamma: float = 0.125,
        scale_quantile: float = 0.99,
        use_chirp: bool = True,
        use_permutation: bool = True,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers_mult: int = max(1, int(layers_mult))
        self.ent_angle: float = float(ent_angle)
        self.alpha_s: float = float(alpha_s)
        self.gamma: float = float(gamma)
        self.scale_quantile: float = float(scale_quantile)
        self.use_chirp: bool = bool(use_chirp)
        self.use_permutation: bool = bool(use_permutation)
        self.seed: int = int(seed)

        # constants
        self.input_dim: int = 80
        self._golden_phi: float = (1.0 + math.sqrt(5.0)) / 2.0
        self._sqrt2: float = math.sqrt(2.0)
        self._two_pi: float = 2.0 * math.pi

        # coverage schedule: L layers cover the 80-dim vector across Q qubits
        self.L: int = int(math.ceil(self.input_dim / self.n_qubits)) * self.layers_mult

        # Build deterministic Walsh-Hadamard row bank (truncated to 80 columns)
        # Use next power-of-two >= 80 for Sylvester construction
        self._H_size: int = 1 << (self.input_dim - 1).bit_length()  # 128
        self._H: np.ndarray = self._sylvester_hadamard(self._H_size)  # shape (128,128), entries in {+1,-1}

        # Deterministic row selection over H rows; step coprime to 2^k
        self._rows_total: int = self.L * self.n_qubits
        self._row_step: int = 33  # odd, coprime with 128
        self._row_start: int = (self.seed * 7 + 19) % self._H_size
        row_indices = (self._row_start + np.arange(self._rows_total) * self._row_step) % self._H_size
        # Truncate to first 80 columns and normalize rows
        self._W_rows: np.ndarray = self._H[row_indices][:, : self.input_dim].astype(float)
        self._W_rows *= (1.0 / math.sqrt(self.input_dim))

        # Precompute chirp sign patterns and permutations per layer
        self._chirps: np.ndarray = np.ones((self.L, self.input_dim), dtype=float)
        self._perms: np.ndarray = np.tile(np.arange(self.input_dim, dtype=int), (self.L, 1))
        for l in range(self.L):
            if self.use_chirp:
                self._chirps[l] = self._layer_chirp(l)
            if self.use_permutation:
                self._perms[l] = self._layer_permutation(l)

    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        """Construct Sylvester-type Hadamard matrix of order n (n must be power of 2)."""
        H = np.array([[1.0]], dtype=float)
        size = 1
        while size < n:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return H

    def _frac(self, x: float) -> float:
        return x - math.floor(x)

    def _layer_chirp(self, l: int) -> np.ndarray:
        """Compute ±1 chirp signs c_j^{(l)} via sign(cos(2π(α_l j + β_l j^2/80)))."""
        l1 = l + 1
        alpha_l = self._frac(l1 / self._golden_phi)
        beta_l = self._frac(l1 / self._sqrt2)
        j = np.arange(self.input_dim, dtype=float)
        phase = self._two_pi * (alpha_l * j + beta_l * (j ** 2) / self.input_dim)
        c = np.cos(phase)
        signs = np.where(c >= 0.0, 1.0, -1.0)
        return signs.astype(float)

    def _layer_permutation(self, l: int) -> np.ndarray:
        """Deterministic coordinate permutation: j -> (a*j + b) mod 80, with gcd(a,80)=1."""
        a = 17  # coprime with 80
        b = (self.seed + 53 * (l + 1)) % self.input_dim
        idx = (a * np.arange(self.input_dim, dtype=int) + b) % self.input_dim
        return idx

    def _layer_scale(self, l: int, s0_emp: float) -> float:
        """Layer-dependent scale s_l = s0_emp * alpha_s * (1 + gamma * frac(l/phi))."""
        l1 = l + 1
        mod = 1.0 + self.gamma * self._frac(l1 / self._golden_phi)
        return s0_emp * self.alpha_s * mod

    def _compute_empirical_s0(self, x_centered: np.ndarray) -> float:
        """Compute data-adaptive s0_emp from this sample across all rows/layers.
        s0 = 1 / (4 * Qp), Qp = quantile(|<w_i D^{(l)}, x_c^{(perm)}>|, p).
        """
        # Gather absolute projections across all layers and rows used in this circuit
        vals = []
        for l in range(self.L):
            y = x_centered
            # Apply permutation then chirp (both are ±1 re-orderings)
            y = y[self._perms[l]]
            y = y * self._chirps[l]
            # Rows for this layer
            start = l * self.n_qubits
            stop = start + self.n_qubits
            rows = self._W_rows[start:stop]  # shape (Q, 80)
            proj = np.abs(rows @ y)
            vals.append(proj)
        U = np.concatenate(vals) if len(vals) > 0 else np.array([0.0])
        Qp = float(np.quantile(U, self.scale_quantile)) if U.size > 0 else 0.0
        eps = 1e-8
        if Qp <= eps:
            return 1.0  # safe fallback
        return 1.0 / (4.0 * Qp)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the C-WHIP feature map.
        The input data is a sample with shape (80,), values in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate and center input
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self.input_dim, "Input x must have shape (80,)"
        x_c = x - 0.5  # center to [-0.5, 0.5]

        # Empirical per-sample scale s0_emp
        s0_emp = self._compute_empirical_s0(x_c)

        # Build the layered circuit
        for l in range(self.L):
            # Prepare layer-modulated input via permutation and chirp
            y = x_c
            y = y[self._perms[l]]
            y = y * self._chirps[l]

            # Compute layer scale and rotation angles for all qubits
            s_l = self._layer_scale(l, s0_emp)
            start = l * self.n_qubits
            stop = start + self.n_qubits
            rows = self._W_rows[start:stop]  # (Q, 80)
            thetas = self._two_pi * s_l * (rows @ y)  # (Q,)

            # Apply H on all wires
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)

            # Data-dependent Z rotations
            for q in range(self.n_qubits):
                qml.RZ(phi=float(thetas[q]), wires=q)

            # Ring Ising ZZ entanglers with e^{i ζ Z Z} using qml.IsingZZ(phi) = exp(-i phi/2 Z.Z)
            phi_zz = -2.0 * self.ent_angle
            for q in range(self.n_qubits):
                q_next = (q + 1) % self.n_qubits
                qml.IsingZZ(phi=phi_zz, wires=[q, q_next])

            # Final RX(pi/2) on all wires
            for q in range(self.n_qubits):
                qml.RX(phi=math.pi / 2.0, wires=q)
