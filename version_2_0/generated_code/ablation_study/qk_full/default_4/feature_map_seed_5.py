import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, List
import pennylane as qml


class MSHRFeatureMap(BaseFeatureMap):
    """MSHR: Multi-Scale Harmonic Reuploading with Fixed Frequencies.

    Deterministically builds unit-norm frequency banks and encodes multi-scale
    linear projections via RY/RZ, interleaved with a ZZ ring whose strength
    decreases with the active scale. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits.
        layers (Optional[int], optional): number of reuploading layers. If None, set by coverage rule.
        bands (int, optional): number of frequency bands (scales). Default 3.
        gamma0 (float, optional): base scale for smallest band. Default 0.10.
        band_scale (float, optional): multiplicative step between bands. Default 2.0.
        coverage_multiplier (float, optional): target count of directions per 80-D dimension
            used by each bank; L is chosen so L*Q >= coverage_multiplier*80. Default 2.0.
        entangler_phi_base (float, optional): base ZZ angle (largest scale). Default π/4.
        entangler_phi_decay (float, optional): multiplicative decay of ZZ per higher band. Default 0.85.
        encode_scale_y (float, optional): extra global scale on RY angles. Default 1.0.
        encode_scale_z (float, optional): extra global scale on RZ angles. Default 1.0.
        center_data (bool, optional): center input as x-0.5. Default True.
        seed (int, optional): RNG seed for deterministic frequency banks. Default 20240123.
    """

    FEATURE_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        bands: int = 3,
        gamma0: float = 0.10,
        band_scale: float = 2.0,
        coverage_multiplier: float = 2.0,
        entangler_phi_base: float = math.pi / 4,
        entangler_phi_decay: float = 0.85,
        encode_scale_y: float = 1.0,
        encode_scale_z: float = 1.0,
        center_data: bool = True,
        seed: int = 20240123,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # Hyperparameters
        self.n_qubits: int = n_qubits
        self.bands: int = max(1, int(bands))
        self.gamma0: float = float(gamma0)
        self.band_scale: float = float(band_scale)
        self.coverage_multiplier: float = float(coverage_multiplier)
        self.entangler_phi_base: float = float(entangler_phi_base)
        self.entangler_phi_decay: float = float(entangler_phi_decay)
        self.encode_scale_y: float = float(encode_scale_y)
        self.encode_scale_z: float = float(encode_scale_z)
        self.center_data: bool = bool(center_data)
        self.seed: int = int(seed)

        # Determine layers to satisfy coverage per bank
        if layers is None:
            required = int(math.ceil(self.FEATURE_DIM * self.coverage_multiplier))
            self.layers: int = max(1, int(math.ceil(required / max(1, self.n_qubits))))
        else:
            self.layers: int = max(1, int(layers))

        # Precompute scales per band
        self._gammas: np.ndarray = np.array(
            [self.gamma0 * (self.band_scale ** k) for k in range(self.bands)], dtype=float
        )

        # Bank sizes: one frequency vector per (layer, qubit) for Y and Z each
        self._bank_size: int = self.layers * self.n_qubits

        # Build deterministic frequency banks (unit-norm rows in R^80)
        self._omega_y: np.ndarray = self._build_frequency_bank(
            count=self._bank_size, feature_dim=self.FEATURE_DIM, seed_offset=0
        )
        self._omega_z: np.ndarray = self._build_frequency_bank(
            count=self._bank_size, feature_dim=self.FEATURE_DIM, seed_offset=1
        )

        # Band schedules per layer (offset Y vs Z to cross bands)
        self._band_of_layer_y: List[int] = [(l % self.bands) for l in range(self.layers)]
        self._band_of_layer_z: List[int] = [((l + 1) % self.bands) for l in range(self.layers)]

    # --------------------------- helpers ------------------------------------
    def _build_frequency_bank(self, count: int, feature_dim: int, seed_offset: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 7919 * seed_offset)
        V = rng.standard_normal(size=(count, feature_dim))
        # Optional mild de-meaning to reduce bias toward any coordinate
        V -= V.mean(axis=1, keepdims=True)
        # Normalize rows to unit norm
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        V /= norms
        return V.astype(float)

    def _entangle_ring(self, phi: float) -> None:
        if self.n_qubits < 2:
            return
        for q in range(self.n_qubits):
            i = q
            j = (q + 1) % self.n_qubits
            qml.IsingZZ(phi=float(phi), wires=[i, j])

    # --------------------------- circuit ------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MSHR feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare input vector of length 80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self.FEATURE_DIM:
            x = np.pad(x, (0, self.FEATURE_DIM - x.shape[0]), mode="constant", constant_values=0.0)
        elif x.shape[0] > self.FEATURE_DIM:
            x = x[: self.FEATURE_DIM]
        x_eff = x - 0.5 if self.center_data else x

        Q = self.n_qubits
        for l in range(self.layers):
            # Select frequency blocks for this layer
            s = l * Q
            e = s + Q
            Wy = self._omega_y[s:e]  # (Q,80)
            Wz = self._omega_z[s:e]  # (Q,80)

            # Band-specific scales
            by = self._band_of_layer_y[l]
            bz = self._band_of_layer_z[l]
            gy = float(self._gammas[by])
            gz = float(self._gammas[bz])

            # Angles per qubit
            ry_vals = 2.0 * math.pi * self.encode_scale_y * gy * (Wy @ x_eff)
            rz_vals = 2.0 * math.pi * self.encode_scale_z * gz * (Wz @ x_eff)

            for q in range(Q):
                qml.RY(phi=float(ry_vals[q]), wires=q)
                qml.RZ(phi=float(rz_vals[q]), wires=q)

            # Entangler with scale-dependent strength (use stronger for coarser bands)
            b_eff = max(by, bz)
            phi_l = self.entangler_phi_base * (self.entangler_phi_decay ** b_eff)
            self._entangle_ring(phi=float(phi_l))
