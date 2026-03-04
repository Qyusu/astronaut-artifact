import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SymmetricTripleAxisEnhancedBlockReuploadingGlobalHybridEntanglementFeatureMap(BaseFeatureMap):
    """Symmetric Triple-Axis Enhanced Block Reuploading with Global Hybrid Entanglement Feature Map.
    
    This feature map partitions an 80-dimensional PCA-reduced input into 10 disjoint blocks (each containing 8 features),
    assigning one block to each qubit. For each qubit (block), the encoding is performed in multiple stages:
      1. U_Rz: The first subset of features (indices 1–3, i.e. block indices 0,1,2) is encoded via R_z rotations
         with angles 2π * λ * x, where λ is a scaling factor.
      2. U_E0: An intermediate global entanglement layer is applied across qubits. This is implemented as a ring of
         CNOT gates augmented with diagonal couplings (linking qubit i with qubit (i+2) mod 10).
      3. U_Rx: The next subset of features (indices 4–6, i.e. block indices 3,4,5) is encoded via R_x rotations.
      4. U_E1: A second global entanglement stage is applied across qubits using a simple ring of CNOT gates.
      5. U_Ry: The final subset of features (indices 7–8, i.e. block indices 6,7) is encoded via R_y rotations.
      6. U_E2: A reuploading step is performed on each qubit via an additional R_z rotation using an aggregated
         property (here, the average) of the eight features in the block.
    Finally, an all-to-all global hybrid entanglement operator (combining controlled-Z and CNOT gates) is applied
    to fully interconnect the qubit register, thereby enhancing phase interference and kernel expressivity.
    
    The rotation angle for each feature is given by 2π * λ * x, with x being the normalized feature value.
    """
    def __init__(self, n_qubits: int = 10, lam: float = 1.0, global_phase: float = np.pi/4) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input partitioned into 10 blocks, this
                                      should be 10. Default is 10.
            lam (float, optional): Scaling factor for the rotation angles. Default is 1.0.
            global_phase (float, optional): Fixed phase angle used in the global hybrid entanglement operator. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lam: float = lam
        self.global_phase: float = global_phase
        self.block_size: int = 8  # Each qubit is assigned a block of 8 features
        self.total_features: int = self.n_qubits * self.block_size  # Should be 80
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Symmetric Triple-Axis Enhanced Block Reuploading with Global Hybrid Entanglement Feature Map.
        
        The circuit workflow is as follows:
          1. For each qubit (block), apply local R_z rotations to encode the first 3 features.
          2. Apply an intermediate global entanglement layer (U_E0) using a ring of CNOT gates together with diagonal couplings
             (linking each qubit i with qubit (i+2) mod n_qubits).
          3. For each qubit, apply local R_x rotations to encode the next 3 features.
          4. Apply a second global entanglement layer (U_E1) using a ring of CNOT gates.
          5. For each qubit, apply local R_y rotations to encode the final 2 features.
          6. For each qubit, reupload the block information via an additional R_z rotation using the average of the block's features.
          7. Finally, apply an all-to-all global hybrid entanglement operator (combining controlled-Z and CNOT gates) across all qubits.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Step 1: Local encoding U_Rz for features S1 = {1,2,3} -> block indices [0, 1, 2]
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            for i in [0, 1, 2]:
                angle = two_pi * self.lam * block[i]
                qml.RZ(phi=angle, wires=[q])

        # Step 2: Global intermediate entanglement U_E0
        # Ring of CNOT gates
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, target])
        # Augmented diagonal couplings: connect qubit i with qubit (i+2) mod n_qubits
        for i in range(self.n_qubits):
            target = (i + 2) % self.n_qubits
            qml.CNOT(wires=[i, target])

        # Step 3: Local encoding U_Rx for features S2 = {4,5,6} -> block indices [3, 4, 5]
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            for i in [3, 4, 5]:
                angle = two_pi * self.lam * block[i]
                qml.RX(phi=angle, wires=[q])

        # Step 4: Global second entanglement U_E1 using a ring of CNOT gates
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, target])

        # Step 5: Local encoding U_Ry for features S3 = {7,8} -> block indices [6, 7]
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            for i in [6, 7]:
                angle = two_pi * self.lam * block[i]
                qml.RY(phi=angle, wires=[q])

        # Step 6: Reuploading step U_E2 using R_z rotation over the whole block
        # Here, we use the average of all 8 features in the block to determine the reuploading angle
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            avg_angle = two_pi * self.lam * np.mean(block)
            qml.RZ(phi=avg_angle, wires=[q])

        # Step 7: Global Hybrid Entanglement Operator U_GH
        # Apply all-to-all entanglement combining controlled-Z and CNOT gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
                qml.CNOT(wires=[i, j])
