import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveSymmetricTripleAxisBlockReuploadingRefinedGlobalHybridEntanglementFeatureMap(BaseFeatureMap):
    """Adaptive Symmetric Triple-Axis Block Reuploading with Refined Global Hybrid Entanglement feature map.
    
    This feature map partitions an 80-dimensional PCA-reduced input into 10 disjoint blocks (each containing 8 features),
    with one block assigned to each qubit. The encoding proceeds in the following stages:

      1. U_{R_z}^{(init)}: For each qubit, the first 3 features (indices 0,1,2) are encoded using R_z rotations
         with rotation angles 2π * x.
         
      2. U_{R_x}: For each qubit, the next 3 features (indices 3,4,5) are encoded via R_x rotations.
         
      3. U_A (Adaptive Entanglement Layer): An adaptive entanglement layer is applied using subgroup controlled-phase
         gates. The phase for each controlled-phase shift is computed from the average of the initial three features
         for the involved qubit blocks. Here, the 10 qubits are divided into two subgroups (e.g., even-indexed and odd-indexed
         qubits) and entangled in a ring structure.
         
      4. U_{R_y}: For each qubit, the remaining 2 features (indices 6,7) are encoded using R_y rotations.
         
      5. U_B (Secondary Entanglement): A secondary entanglement stage is applied via an extended CNOT ring
         with diagonal connections. First, a ring of adjacent CNOTs is applied, followed by additional CNOTs connecting
         qubits two apart.
         
      6. U_{R_z}^{(final)}: A final reuploading stage on each qubit where all 8 features are encoded using R_z rotations.
         
      7. U_{GH} (Global Hybrid Entanglement): A comprehensive global entanglement operator is applied over all qubits,
         which uses an all-to-all network of controlled-Z and CNOT gates to fully mix the qubit register.
         
    All rotation angles are scaled by 2π and a hyperparameter 'lam'.
    """
    def __init__(self, n_qubits: int = 10, lam: float = 1.0) -> None:
        """Initialize the Adaptive Symmetric Triple-Axis Block Reuploading with Refined Global Hybrid Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input partitioned into 10 blocks, use 10.
            lam (float, optional): Scaling factor for the rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lam: float = lam
        self.block_size: int = 8  # Each block contains 8 features
        self.total_features: int = self.n_qubits * self.block_size  # Should be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Symmetric Triple-Axis Block Reuploading with
        Refined Global Hybrid Entanglement feature map.
        
        The circuit applies the following sequence of operations on the 10-qubit register:
          1. For each qubit, apply U_{R_z}^{(init)}: R_z rotations for features {1,2,3} (indices 0,1,2).
          2. For each qubit, apply U_{R_x}: R_x rotations for features {4,5,6} (indices 3,4,5).
          3. Apply the adaptive entanglement layer U_A: Controlled-phase shifts on subgroups of qubits based on the
             average of the initial features in their blocks.
          4. For each qubit, apply U_{R_y}: R_y rotations for features {7,8} (indices 6,7).
          5. Apply the secondary entanglement layer U_B using an extended CNOT ring with diagonal connections.
          6. For each qubit, apply U_{R_z}^{(final)}: R_z rotations encoding all 8 features of the block.
          7. Apply the global hybrid entanglement operator U_{GH} using all-to-all controlled-Z and CNOT gates.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")
        
        two_pi = 2 * np.pi
        
        # Precompute the average of the initial features (features 1-3) for each block for use in U_A
        avg_inits = []
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            avg_inits.append(np.mean(block[0:3]))
        
        # 1. U_{R_z}^{(q,init)}: Encode features 1-3 with R_z rotations on each qubit
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            for i in [0, 1, 2]:
                angle = two_pi * self.lam * block[i]
                qml.RZ(phi=angle, wires=[q])
        
        # 2. U_{R_x}^{(q)}: Encode features 4-6 with R_x rotations on each qubit
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            for i in [3, 4, 5]:
                angle = two_pi * self.lam * block[i]
                qml.RX(phi=angle, wires=[q])
        
        # 3. U_A: Adaptive entanglement layer using subgroup controlled-phase shifts
        # Divide qubits into two subgroups: even-indexed and odd-indexed
        subgroup1 = [0, 2, 4, 6, 8]
        subgroup2 = [1, 3, 5, 7, 9]
        for subgroup in [subgroup1, subgroup2]:
            num = len(subgroup)
            for idx in range(num):
                control = subgroup[idx]
                target = subgroup[(idx + 1) % num]
                # Compute adaptive phase angle based on average of initial feature values from control and target blocks
                phi = two_pi * self.lam * (avg_inits[control] + avg_inits[target]) / 2.0
                qml.ControlledPhaseShift(phi=phi, wires=[control, target])
        
        # 4. U_{R_y}^{(q)}: Encode features 7-8 with R_y rotations on each qubit
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            for i in [6, 7]:
                angle = two_pi * self.lam * block[i]
                qml.RY(phi=angle, wires=[q])
        
        # 5. U_B: Secondary entanglement using an extended CNOT ring with diagonal connections
        # First, a ring of CNOT gates connecting adjacent qubits
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, target])
        # Then, additional diagonal CNOT connections (each qubit to the qubit two positions ahead)
        for i in range(self.n_qubits):
            target = (i + 2) % self.n_qubits
            qml.CNOT(wires=[i, target])
        
        # 6. U_{R_z}^{(q,final)}: Final reuploading stage - encode all 8 features with R_z rotations on each qubit
        for q in range(self.n_qubits):
            start = q * self.block_size
            block = x[start:start + self.block_size]
            for i in range(self.block_size):
                angle = two_pi * self.lam * block[i]
                qml.RZ(phi=angle, wires=[q])
        
        # 7. U_{GH}: Global hybrid entanglement - all-to-all connections using controlled-Z and CNOT gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
                qml.CNOT(wires=[i, j])
