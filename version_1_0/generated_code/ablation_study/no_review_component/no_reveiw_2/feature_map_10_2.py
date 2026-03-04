import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedClusteredModularOptimizedWavefrontRingGlobalMixerFeatureMap(BaseFeatureMap):
    """
    Enhanced Clustered Modular with Optimized Wavefront-Ring and Global Mixer feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state over n_qubits qubits
    by partitioning the input into 10 blocks of 8 features (for a 10-qubit device). Each qubit is encoded
    with a fixed sequence of alternating rotations: R_z for odd-indexed features and R_x for even-indexed features,
    with each rotation angle set to π times the corresponding normalized feature value.

    After encoding, the circuit applies a global Hadamard layer (H_init) to create a superposition,
    then divides qubits into two clusters: Cluster A (qubits 1–5) and Cluster B (qubits 6–10).
    Each cluster is internally entangled using all-to-all CZ gates. A wavefront bridging layer (U_wave)
    applies CZ gates between corresponding qubits of the two clusters. An optional fixed phase correction
    (via PhaseShift gates) can be applied after U_wave if desired. Next, an intermediate Hadamard layer (H_mid)
    is used to further mix the amplitudes, followed by a ring entanglement layer (U_ring) that cyclically connects all qubits.
    A final Hadamard layer (H_final) completes the circuit.

    Overall, the circuit implements:
        |Φ(x)⟩ = H_final · U_ring · H_mid · U_wave · (U_clusterA ⊗ U_clusterB) · H_init · [encoding] |0⟩^(⊗n),
    where for each qubit i (1-indexed) the encoding is given by:
        ∏_{j=1}^{8} R_c(π · x_{8(i-1)+j}) with R_c = { R_z if j odd, R_x if j even }

    Hyperparameter:
        phase_corr (float): Optional fixed phase correction angle applied after the wavefront layer (default: 0.0).
    """

    def __init__(self, n_qubits: int, phase_corr: float = 0.0) -> None:
        """Initialize the feature map with the specified number of qubits and phase correction.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input vector).
            phase_corr (float, optional): Fixed phase correction angle. Defaults to 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.phase_corr: float = phase_corr

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Clustered Modular with Optimized Wavefront-Ring and Global Mixer feature map.

        The circuit performs the following steps:
          1. Validate that the input feature vector has length 8*n_qubits (80 for 10 qubits).
          2. For each qubit, extract 8 features and apply a fixed sequence of alternating rotations:
             - For odd-indexed features (1st, 3rd, 5th, 7th in human counting; indices 0,2,4,6) use R_z.
             - For even-indexed features (2nd, 4th, 6th, 8th in human counting; indices 1,3,5,7) use R_x.
             Each rotation angle is π multiplied by the corresponding feature value.
          3. Apply an initial global Hadamard layer (H_init) on all qubits to create a uniform superposition.
          4. Divide the qubits into two clusters:
                 Cluster A: wires 0–4 (qubits 1–5)
                 Cluster B: wires 5–9 (qubits 6–10)
             and apply internal all-to-all entanglement in each cluster using CZ gates.
          5. Apply a wavefront bridging layer (U_wave) by applying CZ gates between corresponding qubits in the two clusters:
                 (wire 0 with 5, 1 with 6, ..., 4 with 9).
             Optionally, apply a fixed phase correction if phase_corr is non-zero.
          6. Apply an intermediate Hadamard layer (H_mid) on all qubits.
          7. Apply a ring entanglement layer (U_ring) by applying CZ gates in a cyclic manner (each qubit with its neighbor).
          8. Apply a final Hadamard layer (H_final) on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features: int = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector length {expected_features}, but got {x.shape[0]}")

        # Step 1: Encoding - Partition the input into blocks and apply alternating rotations
        for qubit in range(self.n_qubits):
            # Extract 8 features for the current qubit
            block_features: np.ndarray = x[8 * qubit : 8 * (qubit + 1)]
            for j in range(8):
                angle: float = np.pi * block_features[j]
                # For human-indexed position j+1: if odd -> R_z, if even -> R_x
                if (j % 2) == 0:  # j=0,2,4,6 correspond to positions 1,3,5,7 (odd-indexed)
                    qml.RZ(phi=angle, wires=[qubit])
                else:             # j=1,3,5,7 correspond to positions 2,4,6,8 (even-indexed)
                    qml.RX(phi=angle, wires=[qubit])
        
        # Step 2: H_init - Global initial Hadamard layer
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 3: U_cluster - Internal all-to-all entanglement in two clusters
        # Cluster A: wires 0 to 4
        cluster_A = list(range(0, self.n_qubits // 2))
        # Cluster B: wires self.n_qubits//2 to self.n_qubits-1
        cluster_B = list(range(self.n_qubits // 2, self.n_qubits))

        # Apply all-to-all CZ gates within Cluster A
        for i in range(len(cluster_A)):
            for j in range(i + 1, len(cluster_A)):
                qml.CZ(wires=[cluster_A[i], cluster_A[j]])

        # Apply all-to-all CZ gates within Cluster B
        for i in range(len(cluster_B)):
            for j in range(i + 1, len(cluster_B)):
                qml.CZ(wires=[cluster_B[i], cluster_B[j]])

        # Step 4: U_wave - Wavefront bridging between clusters
        # Connect qubit 0 with 5, 1 with 6, ..., 4 with 9
        for k in range(len(cluster_A)):
            qml.CZ(wires=[cluster_A[k], cluster_B[k]])

        # Optional: Apply fixed phase correction if phase_corr is non-zero
        if self.phase_corr != 0.0:
            for qubit in range(self.n_qubits):
                qml.PhaseShift(phi=self.phase_corr, wires=[qubit])

        # Step 5: H_mid - Intermediate global Hadamard layer
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 6: U_ring - Ring entanglement: connect each qubit with its cyclic neighbor
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # Step 7: H_final - Final global Hadamard layer
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
