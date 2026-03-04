import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class PartitionedMultiAngleEntangledFeatureMap(BaseFeatureMap):
    """Partitioned Multi-Angle Entangled Feature Map class.

    This feature map divides an 80-dimensional input vector into 10 groups of 8 features. Each qubit is
    associated with one group and is encoded locally with 4 pairs of RX and RZ rotations, where the
    rotation angles are computed as 2π multiplied by the respective feature value. A global entanglement
    layer is then applied using CZ gates arranged in a ring topology, connecting qubit i and qubit (i+1) modulo 10.
    The number of entanglement layers, L, can be adjusted (default is 1). For less separable data, L may be
    increased (e.g., L = 2) to enhance global correlations.
    
    Quantum state preparation:
        |Φ(x)⟩ = (∏ₗ₌₁ᴸ U_ent ∏ᵢ₌₁¹⁰ U_encode^(i)(x)) |0⟩^(⊗10),
    where
        U_encode^(i)(x) = ∏ₖ₌₁⁴ [ RX(2π·x₍₈(i-1)+2k-1₎) RZ(2π·x₍₈(i-1)+2k₎) ]
        U_ent = ∏ᵢ₌₁¹⁰ CZ(i, (i mod 10)+1)
    """

    def __init__(self, n_qubits: int = 10, entanglement_layers: int = 1) -> None:
        """Initialize the Partitioned Multi-Angle Entangled Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, default should be 10.
            entanglement_layers (int): Number of entanglement layers (L). Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.entanglement_layers: int = entanglement_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the partitioned multi-angle entangled feature map.

        The input x is expected to be an 80-dimensional vector (for 10 qubits, each qubit encoding 8 features).
        For each qubit, the corresponding 8 features are partitioned into 4 pairs. Each pair is used to apply
        an RX gate followed by an RZ gate, with angles scaled by 2π. After local encoding, a ring of CZ gates
        is applied to introduce global entanglement across the qubits.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Check that the input feature vector has the correct length
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")

        # Repeat the encoding and entanglement layers according to the specified number of layers
        for layer in range(self.entanglement_layers):
            # Local encoding: each qubit is encoded with 4 pairs of rotations (RX then RZ) using its set of 8 features
            for qubit in range(self.n_qubits):
                for k in range(4):
                    # Compute indices for the 2k-th and (2k+1)-th features for qubit 'qubit'
                    index_rx = qubit * 8 + 2 * k
                    index_rz = qubit * 8 + 2 * k + 1

                    # Scale the features by 2π to compute the rotation angles
                    angle_rx = 2 * np.pi * x[index_rx]
                    angle_rz = 2 * np.pi * x[index_rz]

                    # Apply RX and RZ gates with explicit argument names
                    qml.RX(phi=angle_rx, wires=qubit)
                    qml.RZ(phi=angle_rz, wires=qubit)

            # Global entanglement layer: apply CZ gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
