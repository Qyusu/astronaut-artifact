import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicInterleavedEncodingFeatureMap(BaseFeatureMap):
    """Cyclic Interleaved Encoding with Single Local-Global Entanglement feature map.
    
    This feature map performs the following steps:
      1. Data encoding:
         - The 80-dimensional PCA-reduced input is first divided into 4 non-overlapping subsets of 20 features each.
         - These subsets are interleaved across 10 qubits such that each qubit is assigned 8 features. The interleaving is
           performed by assigning each qubit two features from each subset. For a given qubit q (0-indexed), its features
           are selected as follows:
             * From subset 0 (features 0-19): x[q] and x[q+10]
             * From subset 1 (features 20-39): x[20 + q] and x[20 + q + 10]
             * From subset 2 (features 40-59): x[40 + q] and x[40 + q + 10]
             * From subset 3 (features 60-79): x[60 + q] and x[60 + q + 10]
           These 8 features are arranged in an interleaved order, i.e. one from each subset in the first round,
           then repeating the same for the second round.
         - For each feature assigned to a qubit, a rotation gate is applied with an angle given by π multiplied by
           the feature value. The rotation axis is chosen in a cyclic order:
           For the j-th rotation (with j starting from 1):
             if j ≡ 1 (mod 3) → Rx,
             if j ≡ 2 (mod 3) → Ry,
             if j ≡ 0 (mod 3) → Rz.
      
      2. Local entanglement:
         - A ring of CNOT gates is applied linking qubit i to qubit (i+1) modulo the number of qubits, ensuring
           nearest-neighbor connectivity.
      
      3. Global entanglement:
         - A complete graph of CZ gates is applied over all qubits, mixing the quantum state across the entire
           circuit.
    
    This design does not depend on the number of qubits and is intended to be executed on a 10-qubit simulator.
    """
    
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Cyclic Interleaved Encoding feature map.
        
        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this feature map).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80  # The PCA-reduced input has 80 features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Interleaved Encoding with Single Local-Global Entanglement.
        
        The circuit performs the following:
          1. Data encoding via cyclic rotations with angles π * x_i, where the rotation axes follow the pattern:
             Rx, Ry, Rz, Rx, Ry, Rz, Rx, Ry (for j = 1,...,8).
          2. A local entanglement layer by applying a ring of CNOT gates connecting qubit i to qubit (i+1) mod n_qubits.
          3. A global entanglement layer by applying CZ gates on every pair of qubits.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")
        
        # Interleaved encoding: Divide the 80 features into 4 subsets of 20 features each.
        # Each subset is assigned to the qubits such that every qubit gets 2 features from each subset.
        # For qubit q (0-indexed):
        #   - From subset 0 (indices 0-19): features at indices q and q+10
        #   - From subset 1 (indices 20-39): features at indices 20+q and 20+q+10
        #   - From subset 2 (indices 40-59): features at indices 40+q and 40+q+10
        #   - From subset 3 (indices 60-79): features at indices 60+q and 60+q+10
        # The interleaved order is: first round from each subset then second round.
        
        for qubit in range(self.n_qubits):
            features = []
            # First round: take the q-th element from each subset
            for subset_start in [0, 20, 40, 60]:
                features.append(x[subset_start + qubit])
            # Second round: take the (q+10)-th element from each subset
            for subset_start in [0, 20, 40, 60]:
                features.append(x[subset_start + qubit + 10])
            
            # Apply 8 rotation gates on each qubit using a cyclic order of rotation axes:
            # Mapping: if (j+1) mod 3 == 1 -> Rx, == 2 -> Ry, == 0 -> Rz, where j = 0,1,...,7
            for j, feature in enumerate(features):
                angle = np.pi * feature
                mod_val = (j + 1) % 3
                if mod_val == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif mod_val == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:  # mod_val == 0
                    qml.RZ(phi=angle, wires=[qubit])
        
        # Local entanglement: Apply a ring of CNOT gates connecting each qubit to its nearest neighbor
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
        
        # Global entanglement: Apply a complete graph of CZ gates across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
