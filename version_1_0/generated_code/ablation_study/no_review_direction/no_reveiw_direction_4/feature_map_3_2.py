import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingReuploadingWithInterleavedMixedEntanglementFeatureMap(BaseFeatureMap):
    """
    Overlapping Reuploading with Interleaved Mixed Entanglement Feature Map.

    This feature map reuploads an 80-dimensional input into the circuit using an overlapping block strategy.
    For each layer l (l = 1,...,8) and each qubit i (i = 1,...,n_qubits), the input feature is selected
    using the index:
        k(l,i) = (((l-1)*8 + (i-1)) mod 80) + 1
    which is adapted to 0-indexing as:
        feature_index = ((layer * 8) + qubit) % 80
    Each qubit is then encoded via two successive rotations: first, an R_y rotation with angle π·x and then
    an R_z rotation with angle (π/2)·x. The entanglement is applied in an interleaved manner:
      - For odd layers (l odd, i.e. when (layer index % 2) == 0 in 0-indexing): a star entanglement is applied
        by connecting qubit 0 with all other qubits.
      - For even layers (l even, i.e. when (layer index % 2) == 1 in 0-indexing): a hybrid entanglement is applied
        that first uses star entanglement (connecting qubit 0 with every other qubit) and then adds ring entanglement
        connecting each qubit to its neighbor (with cyclic wrap-around).
    
    This design leverages overlapping data reuploading and a mixed entanglement strategy to enhance inter-layer
    correlations while maintaining a strictly linear and non-trainable encoding scheme.
    """
    def __init__(self, n_qubits: int, layers: int = 8) -> None:
        """Initialize the Overlapping Reuploading with Interleaved Mixed Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (the circuit will be executed on a 10-qubit simulator, typically).
            layers (int, optional): Number of reuploading layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Overlapping Reuploading with Interleaved Mixed Entanglement Feature Map.
        
        The 80-dimensional input vector is reuploaded using an overlapping block strategy. For each layer and qubit,
        the rotation angles are determined using an overlapping index:
            feature_index = ((layer * 8) + qubit) % 80
        The qubit is then rotated by R_y(π * x[feature_index]) followed by R_z((π/2) * x[feature_index]).
        
        Entanglement is applied as follows:
          - Star entanglement: Connect qubit 0 with every other qubit via CZ gates.
          - For even layers (l even in 1-indexing, i.e. layer index % 2 == 1 in 0-indexing), additional ring entanglement
            is implemented by connecting each qubit to its neighbor in a cyclic manner.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Ensure input feature vector has 80 elements
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")
        
        # Iterate over each reuploading layer
        for layer in range(self.layers):
            # Apply successive rotations with overlapping indices
            for qubit in range(self.n_qubits):
                # Compute overlapping feature index (0-indexed)
                feature_index = ((layer * 8) + qubit) % 80
                angle_ry = np.pi * x[feature_index]
                angle_rz = (np.pi / 2) * x[feature_index]

                # Apply R_y rotation followed by R_z rotation
                qml.RY(phi=angle_ry, wires=[qubit])
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Always apply star entanglement: connect qubit 0 with all others
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
            
            # For even layers (l even in 1-indexing, i.e. layer index % 2 == 1 in 0-indexing), add ring entanglement
            if (layer % 2) == 1:
                for qubit in range(self.n_qubits):
                    target = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, target])
