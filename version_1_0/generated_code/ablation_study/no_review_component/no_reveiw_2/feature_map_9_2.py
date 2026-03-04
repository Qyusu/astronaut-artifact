import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ClusteredModularWavefrontRingEntanglementFeatureMap(BaseFeatureMap):
    """
    Clustered Modular with Wavefront and Ring Entanglement feature map.

    This feature map encodes an 80-dimensional input vector into a quantum state on n_qubits qubits.
    The input vector is divided into 10 blocks of 8 features (for a 10-qubit system), where each block is
    encoded on one qubit using a fixed sequence of alternating rotations:
      - For each block of 8 features, if the feature index (1-indexed) is odd use R_z, and if it is even use R_x.
        (Equivalently, for 0-indexed j: if j is even apply R_z; if j is odd, apply R_x.)
      - Each rotation uses an angle of π multiplied by the normalized feature value.

    After encoding, the following layers are applied:
      1. H_init: A global Hadamard layer applied to all qubits to create a uniform superposition.
      2. Cluster entanglement: The qubits are divided into two clusters:
            - Cluster A: Qubits 1–5 (wires 0–4) with all-to-all CZ entanglement.
            - Cluster B: Qubits 6–10 (wires 5–9) with all-to-all CZ entanglement.
      3. U_wave: A wavefront entanglement layer coupling corresponding qubits from Cluster A and Cluster B
                 (i.e., qubit 1 with 6, 2 with 7, etc.).
      4. U_ring: A ring entanglement layer that cyclically connects all qubits via CZ gates.
      5. H_final: A final global Hadamard layer applied to all qubits.

    The overall circuit is:
      |Φ(x)⟩ = H_final · U_ring · U_wave · (U_clusterA ⊗ U_clusterB) · H_init · (⊗_{i=1}^{10} ∏_{j=1}^{8} R_c(π·x_{8(i-1)+j})) |0⟩^(⊗10),
    where
      U_clusterA = ∏_{i<j, i,j∈{1,...,5}} CZ(i,j),
      U_clusterB = ∏_{i<j, i,j∈{6,...,10}} CZ(i,j),
      U_wave     = ∏_{k=1}^{5} CZ(k, k+5),
      U_ring     = ∏_{i=1}^{10} CZ(i, (i mod 10)+1),
      and
      R_c(θ) = { R_z(θ) if j is odd, R_x(θ) if j is even } [with j being the feature index within the block].

    Note: The input feature vector should have 8 * n_qubits dimensions (80 for a 10-qubit system).
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Clustered Modular with Wavefront and Ring Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional feature vector, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit performs the following steps:
          1. Validates that the input x has 8 * n_qubits features.
          2. For each qubit, extracts 8 features and applies alternating rotations:
                - For feature indices 1,3,5,7 (0-indexed even positions): apply R_z with angle π * feature value.
                - For feature indices 2,4,6,8 (0-indexed odd positions): apply R_x with angle π * feature value.
          3. Applies an initial global Hadamard layer (H_init) on all qubits.
          4. Applies intra-cluster entanglement via CZ gates for:
                - Cluster A: wires 0 to 4 (all-to-all entanglement).
                - Cluster B: wires 5 to 9 (all-to-all entanglement).
          5. Applies a wavefront entanglement layer coupling qubit k with qubit k+5 (for k = 0,...,4).
          6. Applies a ring entanglement layer coupling each qubit with its cyclic neighbor.
          7. Applies a final global Hadamard layer (H_final) on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        expected_features: int = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector length {expected_features}, got {x.shape[0]}.")

        # Step 1: Data encoding
        # Divide x into n_qubits blocks, each containing 8 features
        for q in range(self.n_qubits):
            block = x[8 * q : 8 * (q + 1)]
            # Apply alternating rotations for each feature in the block:
            # For j=0,2,4,6 (1-indexed odd): use R_z
            # For j=1,3,5,7 (1-indexed even): use R_x
            for j in range(8):
                angle: float = np.pi * block[j]
                if j % 2 == 0:
                    # j even -> corresponds to odd-indexed feature (1-indexed): use R_z
                    qml.RZ(phi=angle, wires=[q])
                else:
                    # j odd -> corresponds to even-indexed feature (1-indexed): use R_x
                    qml.RX(phi=angle, wires=[q])

        # Step 2: Apply initial global Hadamard layer (H_init) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 3: Intra-cluster entanglement
        # Cluster A: qubits 0-4
        cluster_a = range(0, 5)
        for i in cluster_a:
            for j in cluster_a:
                if j > i:
                    qml.CZ(wires=[i, j])
        
        # Cluster B: qubits 5-9
        cluster_b = range(5, self.n_qubits)
        for i in cluster_b:
            for j in cluster_b:
                if j > i:
                    qml.CZ(wires=[i, j])

        # Step 4: Wavefront entanglement (coupling qubit k in Cluster A with qubit k in Cluster B)
        for k in range(5):
            qml.CZ(wires=[k, k + 5])

        # Step 5: Ring entanglement (connect each qubit with its cyclic neighbor)
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, next_qubit])

        # Step 6: Apply final global Hadamard layer (H_final) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
