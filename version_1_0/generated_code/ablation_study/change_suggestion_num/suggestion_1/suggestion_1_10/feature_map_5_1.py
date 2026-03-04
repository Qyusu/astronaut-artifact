import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Post-Local Permutation Enhanced Map feature map.

    This feature map implements a post-local permutation enhanced circuit, designed for a 10-qubit simulator.
    The 80-dimensional input (divided as 10 groups of 8 features) is processed over 8 layers. In each layer, for each qubit:
      - Data encoding: Fixed RY and RX rotations are applied with angles computed as linear functions of the input features,
        scaled by variance-based factors (delta for RY and gamma for RX).
      - Local entanglement block (U_local): A cyclic ring of CNOT gates entangles each qubit with its neighbor.
      - Permutation block (U_perm): On every alternate (even-numbered, when considering 1-indexed layer numbers) layer,
        a fixed cyclic permutation is applied via SWAP gates to promote diverse cross-layer interactions.
      - Comprehensive correlation block (U_corr): CZ gates are applied between qubit pairs as specified by a precomputed
        correlation set, optionally filtered by an adaptive significance threshold.
      - Optional error mitigation block (U_err): An error mitigation unit is optionally applied, here represented by two
        consecutive PauliX gates per qubit, serving as a placeholder for adaptive strategies such as zero-noise extrapolation.

    Overall, the circuit is given by:
      |Φ(x)> = ∏_(l=1)^8 [ U_corr^(l) · (I + δ_even(l) · U_perm^(l)) · U_local^(l) · (⊗_(j=1)^10 Ry(δ·x_(8·(j-1)+l)) Rx(γ·x_(8·(j-1)+l)) ) ] |0>^(⊗10)
    """
    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, layers: int = 8,
                 corr_pairs: Optional[List[Tuple[int, int]]] = None,
                 adaptive_threshold: Optional[float] = None,
                 corr_vals: Optional[dict] = None,
                 use_err: bool = False) -> None:
        """Initialize the Post-Local Permutation Enhanced Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input organized as 10 groups, n_qubits should be 10.
            gamma (float): Scaling factor for RX rotations; default is 1.0.
            delta (float): Scaling factor for RY rotations; default is 1.0.
            layers (int): Number of layers in the circuit; default is 8 (corresponding to 8 features per group).
            corr_pairs (Optional[List[Tuple[int, int]]]): List of qubit pairs for the correlation entanglement block.
                If None, a default set (all non-neighboring pairs in a cyclic ring) is used.
            adaptive_threshold (Optional[float]): Adaptive significance threshold for correlation; if provided, only pairs
                with |corr| > adaptive_threshold (as specified in corr_vals) are applied.
            corr_vals (Optional[dict]): A dictionary mapping qubit pairs (tuples) to their correlation values.
                Required if adaptive_threshold is set.
            use_err (bool): Whether to include the error mitigation block; default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.layers: int = layers
        self.use_err: bool = use_err
        self.adaptive_threshold: Optional[float] = adaptive_threshold
        self.corr_vals: dict = corr_vals if corr_vals is not None else {}

        # Set default correlation pairs if not provided: use all non-neighboring pairs in a cyclic ring
        if corr_pairs is None:
            self.corr_pairs: List[Tuple[int, int]] = []
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    # Exclude immediate neighbors in a cyclic arrangement
                    if (j == i + 1) or (i == 0 and j == n_qubits - 1):
                        continue
                    self.corr_pairs.append((i, j))
        else:
            self.corr_pairs = corr_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Post-Local Permutation Enhanced Map.
        
        The input x is an 80-dimensional vector arranged as 10 groups of 8 features. For layer l (0 ≤ l < layers) and qubit j (0 ≤ j < n_qubits):
          - The feature used is x[layers * j + l].
          - RY and RX rotations are applied using angles delta · x and gamma · x, respectively.
        After the rotations, a local entanglement block (ring of CNOT gates) is applied on all qubits.
        On layers where (layer + 1) is even (i.e., layers 2, 4, 6, 8 in 1-indexing), a permutation block via SWAP gates is executed.
        Then, a comprehensive correlation entanglement block applies CZ gates to selected qubit pairs based on the provided
        correlation data and adaptive threshold.
        Optionally, an error mitigation block is appended.

        Args:
            x (np.ndarray): Input feature vector with dimension equal to n_qubits * layers (e.g., 80 for 10 qubits and 8 layers).
        """
        required_features = self.n_qubits * self.layers
        if x.shape[0] != required_features:
            raise ValueError(f"Input data must be of dimension {required_features}, got {x.shape[0]}")

        for layer in range(self.layers):
            # Data encoding: Apply RY and RX rotations using features from each group
            for qubit in range(self.n_qubits):
                feature_index = self.layers * qubit + layer  # Maps group j and layer l to index in x
                qml.RY(phi=self.delta * x[feature_index], wires=[qubit])
                qml.RX(phi=self.gamma * x[feature_index], wires=[qubit])

            # Local entanglement block: Apply a ring of CNOT gates
            for j in range(self.n_qubits):
                qml.CNOT(wires=[j, (j + 1) % self.n_qubits])

            # Permutation block: On even-numbered layers (1-indexed even layers)
            if (layer + 1) % 2 == 0:
                for j in range(self.n_qubits):
                    qml.SWAP(wires=[j, (j + 1) % self.n_qubits])

            # Comprehensive correlation block: Apply CZ gates based on correlation pairs
            if self.adaptive_threshold is not None:
                # Only apply CZ if correlation value exceeds adaptive_threshold
                for pair in self.corr_pairs:
                    corr_val = self.corr_vals.get(pair, None)
                    if corr_val is not None and abs(corr_val) > self.adaptive_threshold:
                        qml.CZ(wires=[pair[0], pair[1]])
            else:
                for pair in self.corr_pairs:
                    qml.CZ(wires=[pair[0], pair[1]])

            # Optional error mitigation block: Apply two consecutive PauliX gates per qubit as a placeholder
            if self.use_err:
                for qubit in range(self.n_qubits):
                    qml.PauliX(wires=[qubit])
                    qml.PauliX(wires=[qubit])
