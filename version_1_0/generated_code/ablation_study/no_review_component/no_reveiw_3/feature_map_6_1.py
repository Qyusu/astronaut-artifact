import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class StreamlinedOverlapEntanglementMap(BaseFeatureMap):
    """
    Streamlined Overlap Entanglement Map feature map.

    In this feature map, an 80-dimensional PCA-reduced input vector is partitioned among 10 qubits using an
    overlapping scheme. Each qubit j (with j = 1,...,10) is assigned 16 features according to the indexing
    function

        h(j,k) = ((j-1)*8 + k) mod 80,   for k = 1,...,16

    which, in a 0-indexed implementation, is equivalent to using the mapping:

        feature_index = (j*8 + k) mod 80

    with j = 0,...,9 and k = 0,...,15. This overlapping assignment ensures an 8-feature overlap between
    consecutive qubits and a cyclic boundary condition for the last qubit.

    For each assigned feature x, two rotations are applied on the corresponding qubit:
      - An RY rotation with angle (pi/2) * x
      - Followed by an RZ rotation with angle (pi/4) * x

    After encoding, the circuit applies a local entanglement layer using Controlled-Z gates between adjacent
    qubits in a cyclic manner to capture fine-grained correlations. Finally, a global entanglement layer is
    applied using all-to-all Controlled-PhaseShift gates with a fixed phase of pi/8, thereby reinforcing
    long-range correlations.

    Hyperparameters:
        scale_y (float): Scaling factor for the RY rotation. Defaults to pi/2.
        scale_z (float): Scaling factor for the RZ rotation. Defaults to pi/4.
        global_phase (float): The phase angle used in the global entanglement layer. Defaults to pi/8.

    Note:
        - The input x must be an 80-dimensional vector.
        - This implementation is designed to be executed on a 10-qubit simulator; however, the scheme itself does
          not depend on the number of qubits.
    """

    def __init__(self, n_qubits: int, scale_y: float = np.pi/2, scale_z: float = np.pi/4, global_phase: float = np.pi/8) -> None:
        """Initialize the Streamlined Overlap Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input with overlapping encoding, a typical value is 10.
            scale_y (float, optional): Scaling factor for the RY rotation. Defaults to pi/2.
            scale_z (float, optional): Scaling factor for the RZ rotation. Defaults to pi/4.
            global_phase (float, optional): Phase angle for all-to-all ControlledPhaseShift operations. Defaults to pi/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale_y: float = scale_y
        self.scale_z: float = scale_z
        self.global_phase: float = global_phase
        
        # Total number of features in the PCA reduced input
        self.total_features: int = 80
        
        # Each qubit is assigned 16 features
        self.features_per_qubit: int = 16
        
        # Overlap offset: each subsequent qubit shifts by 8 features
        self.overlap_offset: int = 8

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Overlap Entanglement Map.

        The circuit consists of the following stages:
          1. Data Encoding: For each qubit, 16 input features are selected using an overlapping scheme
             (feature_index = (qubit * 8 + k) mod 80, with k = 0,...,15), and encoded using RY and RZ rotations.
             The rotations are applied sequentially for each feature:
                - RY rotation with angle = (pi/2) * x[feature_index]
                - RZ rotation with angle = (pi/4) * x[feature_index]

          2. Local Entanglement Layer: Controlled-Z gates are applied between adjacent qubits in a cyclic
             manner (i.e., qubit (n_qubits-1) is connected back to qubit 0) to capture local correlations.

          3. Global Entanglement Layer: All-to-all ControlledPhaseShift gates with a constant phase of pi/8
             are applied between every pair of qubits to reinforce global correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Validate the input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")
        
        # Data Encoding: Apply rotations on each qubit based on its assigned (overlapping) features
        for qubit in range(self.n_qubits):
            for k in range(self.features_per_qubit):
                # Determine the feature index using the overlapping scheme
                feature_idx: int = (qubit * self.overlap_offset + k) % self.total_features
                feature_value: float = x[feature_idx]
                
                # Apply an RY rotation with angle (pi/2) * feature_value on the current qubit
                qml.RY(phi=self.scale_y * feature_value, wires=[qubit])
                
                # Apply an RZ rotation with angle (pi/4) * feature_value on the current qubit
                qml.RZ(phi=self.scale_z * feature_value, wires=[qubit])
        
        # Local Entanglement Layer: Apply CZ gates between adjacent qubits in a cyclic pattern
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits  # cyclic connection
            qml.CZ(wires=[qubit, next_qubit])
        
        # Global Entanglement Layer: Apply all-to-all ControlledPhaseShift gates with phase (pi/8)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, j])
