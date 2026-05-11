import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from math import gcd


class GACWFeatureMap(BaseFeatureMap):
    """GA‑CW: Golden‑Angle Dithered WHIP with Co‑Prime Chord‑Weaving.

    Device-agnostic, linear feature map using orthonormal Walsh projections with
    per-layer golden-angle scale dithering and lightweight long-range ZZ chords.

    Args:
        n_qubits (int): number of qubits
        delta (float, optional): dithering amplitude δ in s_ℓ = 1 + δ(2 frac(ℓ τ) - 1).
            Defaults to 0.35.
        extra_layers (int, optional): additional layers beyond coverage L=ceil(80/Q).
            Defaults to 1 for enhanced spectral diversity.
        ring_strength (float, optional): ZZ ring interaction ζ1 (idea uses π/4).
            Defaults to math.pi/4.
        chord_strength (float, optional): ZZ chord interaction ζ2 per layer (idea uses π/6).
            Defaults to math.pi/6.
        rx_angle (float, optional): RX mixing angle per layer. Defaults to math.pi/2.

    Notes:
        - No measurements or trainable parameters are introduced.
        - Input x must be shape (80,) with values in [0, 1].
    """

    def __init__(
        self,
        n_qubits: int,
        delta: float = 0.35,
        extra_layers: int = 1,
        ring_strength: float = math.pi / 4,
        chord_strength: float = math.pi / 6,
        rx_angle: float = math.pi / 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.delta: float = float(delta)
        self.extra_layers: int = int(extra_layers)
        self.ring_strength: float = float(ring_strength)
        self.chord_strength: float = float(chord_strength)
        self.rx_angle: float = float(rx_angle)

        # constants
        self._n_features: int = 80
        self._two_pi: float = 2.0 * math.pi
        # golden ratio conjugate tau = (sqrt(5)-1)/2
        self._tau: float = (math.sqrt(5.0) - 1.0) / 2.0

        # layer count: coverage plus extras
        base_layers = int(math.ceil(self._n_features / max(1, n_qubits)))
        self.layers: int = base_layers + self.extra_layers

        # Precompute orthonormal 80x80 Walsh-like row basis
        self._W: np.ndarray = self._build_walsh_row_basis(n_features=self._n_features)

        # Map desired e^{i ζ ZZ} to PennyLane IsingZZ(phi) = exp(-i phi/2 ZZ)
        self._zz_phi_ring: float = -2.0 * self.ring_strength
        self._zz_phi_chord: float = -2.0 * self.chord_strength

        # Precompute co-prime distances for chord weaving
        self._coprime_ds = self._coprime_distances(self.n_qubits)

    def _build_walsh_row_basis(self, n_features: int) -> np.ndarray:
        """Create an orthonormal row basis using sequency-ordered Walsh signs and QR.

        Returns an array W of shape (n_features, n_features) with orthonormal rows.
        """
        def _gray(i: int) -> int:
            return i ^ (i >> 1)

        def _parity(x: int) -> int:
            return bin(x).count("1") & 1

        # Build sign matrix with sequency ordering via Gray code
        S = np.empty((n_features, n_features), dtype=float)
        for r in range(n_features):
            gr = _gray(r)
            for j in range(n_features):
                S[r, j] = 1.0 if _parity(gr & j) == 0 else -1.0
        # Orthonormalize rows: QR on transpose, then transpose back
        Qcols, _ = np.linalg.qr(S.T)
        W_rows = Qcols.T
        return W_rows.astype(float, copy=False)

    def _coprime_distances(self, Q: int):
        """Distances d in {2,...,Q-1} with gcd(d,Q)=1. Returns a list (possibly empty)."""
        if Q <= 3:
            return [1] if Q == 3 else []  # safeguard: minimal nontrivial if possible
        ds = [d for d in range(2, Q) if gcd(d, Q) == 1]
        return ds

    def _scale_for_layer(self, ell: int) -> float:
        """Golden-angle dithered scale s_ℓ = 1 + δ(2 frac(ℓ τ) - 1)."""
        ell1 = ell + 1  # 1-indexed in the idea
        frac = (ell1 * self._tau) % 1.0
        return 1.0 + self.delta * (2.0 * frac - 1.0)

    def _layer_angles(self, x_centered: np.ndarray, layer_index: int) -> np.ndarray:
        """Compute θ_q^(ℓ) for all qubits in the layer."""
        s_l = self._scale_for_layer(layer_index)
        thetas = np.empty(self.n_qubits, dtype=float)
        for q in range(self.n_qubits):
            row_idx = (layer_index * self.n_qubits + q) % self._n_features
            proj = float(np.dot(self._W[row_idx], x_centered))
            thetas[q] = self._two_pi * s_l * proj
        return thetas

    def _apply_ring_zz(self) -> None:
        """Apply nearest-neighbor ZZ ring with periodic boundary."""
        for q in range(self.n_qubits):
            q_next = (q + 1) % self.n_qubits
            qml.IsingZZ(phi=self._zz_phi_ring, wires=[q, q_next])

    def _apply_chord_zz(self, distance: int) -> None:
        """Apply ZZ chords at fixed distance across all qubits (periodic)."""
        if distance is None:
            return
        for q in range(self.n_qubits):
            q_dst = (q + distance) % self.n_qubits
            qml.IsingZZ(phi=self._zz_phi_chord, wires=[q, q_dst])

    def feature_map(self, x: np.ndarray) -> None:
        """Create GA‑CW feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center input
        x_centered = np.asarray(x, dtype=float).reshape(-1) - 0.5

        for ell in range(self.layers):
            # H^⊗Q
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)

            # Per-qubit RZ encodings
            thetas = self._layer_angles(x_centered=x_centered, layer_index=ell)
            for w, theta in enumerate(thetas):
                qml.RZ(phi=theta, wires=w)

            # ZZ ring
            self._apply_ring_zz()

            # Co-prime chord pattern for this layer (if available)
            if len(self._coprime_ds) > 0:
                d = self._coprime_ds[ell % len(self._coprime_ds)]
                self._apply_chord_zz(distance=d)

            # RX mixing
            for w in range(self.n_qubits):
                qml.RX(phi=self.rx_angle, wires=w)
