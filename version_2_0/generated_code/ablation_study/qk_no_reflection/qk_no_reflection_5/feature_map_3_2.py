import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, List
import pennylane as qml


class TSPEPMRFeatureMap(BaseFeatureMap):
    """Trotter-Split Phase Encoding with Paired Micro-Rings and Dual Permutations (TSPE-PMR).

    - Centered inputs x -> x - 0.5
    - Orthonormal projection bank P in R^{80x80} (orthonormal DCT-II)
    - Golden-angle scale dithering for phase stability
    - Symmetric Trotter-split micro ZZ rings around dual RZ encodings
    - Strong ZZ ring with translationally invariant distance-d chords per layer
    - Dual modular permutations for the two RZ passes

    Device-agnostic: works for any number of qubits Q; default layers L = ceil(80 / Q).

    Args:
        n_qubits (int): number of qubits Q
        n_layers (Optional[int], optional): number of layers; default ceil(80 / n_qubits)
        zeta_main (float, optional): main ZZ ring strength (≈ pi/4)
        zeta_micro_total (float, optional): total micro ZZ strength split across two steps (≈ pi/10)
        zeta_chord (float, optional): ZZ chord strength (≈ pi/8)
        delta (float, optional): golden-angle dithering amplitude (≈ 0.24)
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        zeta_main: float = float(np.pi / 4.0),
        zeta_micro_total: float = float(np.pi / 10.0),
        zeta_chord: float = float(np.pi / 8.0),
        delta: float = 0.24,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.N_feat: int = 80
        self.n_layers: int = int(math.ceil(self.N_feat / max(1, n_qubits))) if n_layers is None else int(n_layers)
        self.zeta_main: float = float(zeta_main)
        self.zeta_micro_total: float = float(zeta_micro_total)  # applied as two half-steps
        self.zeta_chord: float = float(zeta_chord)
        self.delta: float = float(delta)
        self.s0: float = 1.0

        # constants
        self.tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate

        # Orthonormal projection bank P (80x80 DCT-II)
        self.P: np.ndarray = self._build_dct2_matrix(self.N_feat)

        # Units modulo 80 (integers coprime with 80)
        self.units_mod_80: List[int] = [a for a in range(1, self.N_feat) if math.gcd(a, self.N_feat) == 1]

        # Chord distances for given Q: {d in [2, Q-1] | gcd(d, Q)=1}
        self.chord_distances: List[int] = [
            d for d in range(2, max(2, self.n_qubits)) if math.gcd(d, self.n_qubits) == 1
        ]

    def _build_dct2_matrix(self, n: int) -> np.ndarray:
        """Construct an orthonormal DCT-II matrix of size (n, n)."""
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
        """Apply permutation Π: j -> (a*j + b) mod N to a vector x, returning y = Π x."""
        n = x.shape[0]
        y = np.empty_like(x)
        for j in range(n):
            idx = (a * j + b) % n
            y[idx] = x[j]
        return y

    def feature_map(self, x: np.ndarray) -> None:
        """Create the TSPE-PMR feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        L = self.n_layers
        N = self.N_feat

        # Center input
        x_tilde = np.asarray(x, dtype=float).reshape(-1)
        if x_tilde.shape[0] != N:
            raise ValueError(f"Expected input of length {N}, got {x_tilde.shape[0]}")
        x_tilde = x_tilde - 0.5

        for l in range(L):
            # Golden-angle dithering scales
            f1 = self._frac(self.tau * l)
            f2 = self._frac(self.tau * (l + 0.5))
            s1 = self.s0 * (1.0 + self.delta * (2.0 * f1 - 1.0))
            s2 = self.s0 * (1.0 + self.delta * (2.0 * f2 - 1.0))

            # Dual modular permutations Π^{(1)} and Π^{(2)}
            a1 = self.units_mod_80[l % len(self.units_mod_80)]
            a2 = self.units_mod_80[(l + 1) % len(self.units_mod_80)]  # ensure a2 != a1
            b1 = int(math.floor(N * f1))
            b2 = int(math.floor(N * f2))

            x_perm1 = self._permute_vector_mod(x=x_tilde, a=a1, b=b1)
            x_perm2 = self._permute_vector_mod(x=x_tilde, a=a2, b=b2)

            # H^{⊗Q}
            for q in range(Q):
                qml.H(wires=q)

            # First RZ pass (indices i1)
            for q in range(Q):
                i1 = (l * Q + q) % N
                theta1 = 2.0 * np.pi * s1 * float(np.dot(self.P[i1], x_perm1))
                qml.RZ(phi=theta1, wires=q)

            # Micro ZZ ring half-step: exp(i (zeta_micro_total/2) Z Z)
            # IsingZZ(phi) = exp(-i * phi/2 Z Z) -> set phi = - zeta_micro_total
            if Q > 1:
                for q in range(Q):
                    qml.IsingZZ(phi=-self.zeta_micro_total, wires=[q, (q + 1) % Q])

            # Second RZ pass (indices i2)
            for q in range(Q):
                i2 = (l * Q + q + (N // 2)) % N
                theta2 = 2.0 * np.pi * s2 * float(np.dot(self.P[i2], x_perm2))
                qml.RZ(phi=theta2, wires=q)

            # Second micro ZZ ring half-step
            if Q > 1:
                for q in range(Q):
                    qml.IsingZZ(phi=-self.zeta_micro_total, wires=[q, (q + 1) % Q])

                # Main ZZ ring: exp(i zeta_main Z Z) -> IsingZZ phi = -2*zeta_main
                for q in range(Q):
                    qml.IsingZZ(phi=-2.0 * self.zeta_main, wires=[q, (q + 1) % Q])

                # Translational chord with distance d_l cycling over gcd(d,Q)=1
                if self.chord_distances:
                    d_l = self.chord_distances[l % len(self.chord_distances)]
                    for q in range(Q):
                        qml.IsingZZ(phi=-2.0 * self.zeta_chord, wires=[q, (q + d_l) % Q])

            # Basis twirl
            for q in range(Q):
                qml.RX(phi=float(np.pi / 2.0), wires=q)
