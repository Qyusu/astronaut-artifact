import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PCAWeightedHybridEncodingWithQuadrupleConnectivity(BaseFeatureMap):
    """PCA-Weighted Hybrid Encoding with Quadruple Connectivity feature map.

    This feature map performs a two-step encoding of an 80-dimensional input vector (post-PCA) across a set
    of qubits. The input is partitioned into equal segments (each of size 8 when using 10 qubits), with each
    segment assigned to a specific qubit.

    The circuit is structured in four blocks:
      1. First Encoding Block: Each qubit applies a fixed sequence of rotations for each of its assigned
         features. The rotations are RY with angle π*x followed by RZ with angle (π/2)*x, embedding local
         information directly.
      2. Intermediate Extended Entanglement Layer (U_extended): CZ gates are applied to create quadruple
         connectivity. Each qubit is entangled with its nearest neighbor as well as qubits three and four
         positions away (modulo the number of qubits), capturing both local and long-range correlations.
      3. Second (Weighted) Encoding Block: The same features are re-encoded on each qubit, but now each
         rotation angle is modulated by a fixed, normalized weight w (derived from PCA statistics).
         This results in rotations of the form RY(w·π·x) and RZ(w·(π/2)·x). Angles are taken modulo 2π if needed.
      4. Final Entanglement Layer (U_final): A simple ring configuration of CZ gates is applied to reinforce
         global correlations across all qubits.

    The complete feature map is given by:
        Φ(x) = U_final { [⊗₍ⱼ₌₁₎^(#qubits) Π₍ₖ₌₁₎^(group_size) (RY(π·x) followed by RZ((π/2)·x))]
                 · U_extended ·
                 [⊗₍ⱼ₌₁₎^(#qubits) Π₍ₖ₌₁₎^(group_size) (RY(w·π·x) followed by RZ(w·(π/2)·x))] } |0⟩^(⊗qubits).

    Note:
        - The input x must be an 80-dimensional vector and the weight vector w must also be of length 80.
        - Although the design is independent of the number of qubits, 80 must be evenly divisible by n_qubits.
    """

    def __init__(self, n_qubits: int, weights: np.ndarray = None) -> None:
        """Initialize the PCA-Weighted Hybrid Encoding with Quadruple Connectivity feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80.
            weights (np.ndarray, optional): An array of normalized PCA-derived weights of shape (80,).
                                            If None, defaults to a vector of ones.

        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits or if weights do not have shape (80,).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

        if weights is None:
            self.weights = np.ones(80)
        else:
            if weights.shape[0] != 80:
                raise ValueError("Weights array must have 80 elements.")
            self.weights = weights

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the PCA-Weighted Hybrid Encoding with Quadruple Connectivity feature map.

        The circuit applies two rounds of encoding interleaved with entanglement layers.

        First Encoding Block:
            For each qubit, for each of its assigned 8 features, apply an RY rotation (angle = π*x) followed by
            an RZ rotation (angle = (π/2)*x).

        Intermediate Extended Entanglement Layer (U_extended):
            For each qubit j, apply CZ gates connecting to qubits at positions (j+1) mod n_qubits,
            (j+3) mod n_qubits, and (j+4) mod n_qubits, ensuring each edge is applied only once.

        Second (Weighted) Encoding Block:
            For each qubit, for each feature in its segment, apply rotations scaled by the corresponding weight w:
            RY with angle = (w·π·x) and RZ with angle = (w·(π/2)·x), with angles taken modulo 2π.

        Final Entanglement Layer (U_final):
            Establish a ring connectivity by applying CZ gates between each qubit and its immediate neighbor.

        Args:
            x (np.ndarray): Input data array of shape (80,).

        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block -------------------
        # For each qubit, encode its group of features with fixed rotations: RY then RZ.
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply fixed RY rotation with angle π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[j])
                # Apply fixed RZ rotation with angle (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[j])

        # ------------------- Intermediate Extended Entanglement Layer (U_extended) -------------------
        # Each qubit j is connected to qubits (j+1), (j+3) and (j+4) modulo n_qubits
        offsets = [1, 3, 4]
        applied_pairs = set()
        for j in range(self.n_qubits):
            for offset in offsets:
                partner = (j + offset) % self.n_qubits
                pair = tuple(sorted((j, partner)))
                if pair not in applied_pairs:
                    applied_pairs.add(pair)
                    qml.CZ(wires=[j, partner])

        # ------------------- Second (Weighted) Encoding Block -------------------
        # For each qubit, apply rotations scaled by the PCA-derived weight for each feature
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Retrieve the precomputed weight for the current feature
                weight = self.weights[idx]
                # Calculate weighted rotation angles
                angle_ry = np.mod(weight * np.pi * x[idx], 2 * np.pi)
                angle_rz = np.mod(weight * (np.pi / 2) * x[idx], 2 * np.pi)
                # Apply weighted RY rotation followed by RZ rotation
                qml.RY(phi=angle_ry, wires=[j])
                qml.RZ(phi=angle_rz, wires=[j])

        # ------------------- Final Entanglement Layer (U_final) -------------------
        # Establish a ring connectivity: apply CZ gates between each qubit and its immediate neighbor
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by connecting the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
