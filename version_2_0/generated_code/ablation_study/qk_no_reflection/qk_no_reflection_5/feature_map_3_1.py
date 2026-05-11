import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, List
import pennylane as qml


class PSMPTCFeatureMap(BaseFeatureMap):
    """Phase-Split RZ with Modular Permutations and Translational Chords (PS-MP-TC).

    Implements a data-encoding feature map with:
      - Orthonormal projection bank P in R^{80x80} (DCT-II basis).
      - Centered inputs x -> x - 0.5.
      - Phase-split RZ encodings separated by a weak ZZ ring (micro entangler).
      - Strong ZZ ring plus translational ZZ chords per layer.
      - Modular permutations of columns via j -> (a*j + b) mod 80.
      - Golden-angle scale dithering.

    The circuit scales with qubit count Q and sets the number of layers to L = ceil(80 / Q) by default.

    Args:
        n_qubits (int): number of qubits (Q)
        n_layers (Optional[int], optional): number of layers; default ceil(80 / n_qubits)
        zeta_main (float, optional): main ZZ ring strength (≈ pi/4)
        zeta_micro (float, optional): micro ZZ ring strength between split RZ encodes (≈ pi/8)
        zeta_chord (float, optional): translational chord ZZ strength (≈ pi/8)
        delta (float, optional): golden-angle dithering amplitude for scales (≈ 0.28)
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        zeta_main: float = float(np.pi / 4),
        zeta_micro: float = float(np.pi / 8),
        zeta_chord: float = float(np.pi / 8),
        delta: float = 0.28,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core settings
        self.n_qubits: int = n_qubits
        self.N_feat: int = 80  # fixed feature dimension after PCA
        self.n_layers: int = int(math.ceil(self.N_feat / max(1, n_qubits))) if n_layers is None else int(n_layers)
        self.zeta_main: float = float(zeta_main)
        self.zeta_micro: float = float(zeta_micro)
        self.zeta_chord: float = float(zeta_chord)
        self.delta: float = float(delta)
        self.s0: float = 1.0
        # constants for permutations / dithering
        self.tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # ≈ golden ratio - 1
        # orthonormal projection bank P (80x80 DCT-II)
        self.P: np.ndarray = self._build_dct2_matrix(self.N_feat)
        # units modulo 80 (coprime with 80)
        self.units_mod_80: List[int] = [a for a in range(1, self.N_feat) if math.gcd(a, self.N_feat) == 1]
        # chord distances with gcd(d, Q) = 1 over {2, ..., Q-1}
        self.chord_distances: List[int] = [
            d for d in range(2, max(2, self.n_qubits)) if math.gcd(d, self.n_qubits) == 1
        ]

    def _build_dct2_matrix(self, n: int) -> np.ndarray:
        """Construct an orthonormal DCT-II basis matrix of size (n, n)."""
        P = np.zeros((n, n), dtype=float)
        factor = np.pi / float(n)
        for k in range(n):
            ck = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
            for t in range(n):
                P[k, t] = ck * math.cos((t + 0.5) * k * factor)
        return P

    def _frac(self, x: float) -> float:
        return x - math.floor(x)

    def _permute_vector_mod(self, x: np.ndarray, a: int, b: int) -> np.ndarray:
        """Apply permutation Π: j -> (a*j + b) mod N to vector x, returning y = Π x.
        This uses the forward mapping: y[π(j)] = x[j]."""
        n = x.shape[0]
        y = np.empty_like(x)
        for j in range(n):
            idx = (a * j + b) % n
            y[idx] = x[j]
        return y

    def feature_map(self, x: np.ndarray) -> None:
        """Create the PS-MP-TC feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        L = self.n_layers
        N = self.N_feat

        # center data
        x_tilde = np.asarray(x, dtype=float).reshape(-1)
        if x_tilde.shape[0] != N:
            raise ValueError(f"Expected input of length {N}, got {x_tilde.shape[0]}")
        x_tilde = x_tilde - 0.5

        # iterate layers
        for l in range(L):
            # golden-angle scales
            f1 = self._frac(self.tau * l)
            f2 = self._frac(self.tau * (l + 0.5))
            s1 = self.s0 * (1.0 + self.delta * (2.0 * f1 - 1.0))
            s2 = self.s0 * (1.0 + self.delta * (2.0 * f2 - 1.0))

            # modular permutation Π_l: j -> (a_l j + b_l) mod 80
            a_l = self.units_mod_80[l % len(self.units_mod_80)]
            b_l = int(math.floor(N * f1))
            x_perm = self._permute_vector_mod(x=x_tilde, a=a_l, b=b_l)

            # H^{⊗Q}
            for q in range(Q):
                qml.H(wires=q)

            # First phase-split RZ encodes: θ1
            for q in range(Q):
                i1 = (l * Q + q) % N
                theta1 = 2.0 * np.pi * s1 * float(np.dot(self.P[i1], x_perm))
                qml.RZ(phi=theta1, wires=q)

            # micro ZZ ring (weak)
            if Q > 1:
                for q in range(Q):
                    qml.IsingZZ(phi=-2.0 * self.zeta_micro, wires=[q, (q + 1) % Q])

            # Second phase-split RZ encodes: θ2 (disjoint rows via +40)
            for q in range(Q):
                i2 = (l * Q + q + (N // 2)) % N
                theta2 = 2.0 * np.pi * s2 * float(np.dot(self.P[i2], x_perm))
                qml.RZ(phi=theta2, wires=q)

            # Strong ZZ ring
            if Q > 1:
                for q in range(Q):
                    qml.IsingZZ(phi=-2.0 * self.zeta_main, wires=[q, (q + 1) % Q])

                # Translational chord with distance d_l cycling over gcd(d, Q)=1
                if self.chord_distances:
                    d_l = self.chord_distances[l % len(self.chord_distances)]
                    for q in range(Q):
                        qml.IsingZZ(phi=-2.0 * self.zeta_chord, wires=[q, (q + d_l) % Q])

            # Basis twirl
            for q in range(Q):
                qml.RX(phi=float(np.pi / 2.0), wires=q)
