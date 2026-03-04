import numpy as np
import pennylane as qml
import math
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiScaleResidualOverlappingBlockFeatureMapV10(BaseFeatureMap):
    """Multi-Scale Residual Overlapping Block Feature Map V10
    
    This feature map implements the following steps on a 10-qubit circuit (n_qubits):
    
    1. Initialization: Apply Hadamard gates on all qubits to prepare a uniform superposition.
    
    2. Local Block Encoding: For each qubit q (0-indexed, q=0,...,9), the 80-dimensional input x (assumed to have length 8*n_qubits)
       is partitioned into 10 primary blocks (each of 8 features). For qubit q, the following rotations are applied sequentially:
         a. U_primary: For k = 0,...,7, apply a rotation gate with angle π * x[8*q + k].
            - If k is even (corresponding to the (k+1)th feature being odd-indexed in 1-indexed notation), use RZ.
            - If k is odd, use RY.
         b. U_fwd: Apply 4 forward overlapping rotations using RX. For j = 0,...,3, the feature index is computed as
            (8*(q+1) + j) modulo 80.
         c. U_bwd: Apply 4 backward overlapping rotations using RX. For j = 0,...,3, the feature index is computed as
            (8*q - (j+1)) modulo 80.
         d. U_res: Apply a residual rotation using RZ with the last feature of the primary block (index 8*q + 7).
    
    3. Structured Entanglement Layers:
         a. U_ring: Local ring entanglement using CNOT gates connecting each qubit to its adjacent neighbor (with wrap-around).
         b. U_offset: Offset entanglement using CZ gates connecting each qubit with the qubit three positions ahead (mod n_qubits).
         c. U_global: Global entanglement by applying CZ gates between every pair of distinct qubits.
         d. U_star: Star entanglement by connecting a designated central qubit (qubit 0) to all other qubits using CNOT gates.
    
    The full circuit is constructed as:
       U(x) = U_star · U_global · U_offset · U_ring · (⊗_{q=0}^{9} [U_res^(q)(x) · U_bwd^(q)(x) · U_fwd^(q)(x) · U_primary^(q)(x)]) · H^(⊗10)
    
    The angles for the rotation gates are scaled by a factor 'scale' (default π), and x is assumed to be normalized in [0, 1].
    
    Note: The input vector x must have a length equal to 8 * n_qubits (i.e., 80 for n_qubits = 10).
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Multi-Scale Residual Overlapping Block Feature Map V10.
        
        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            scale (float, optional): Scaling factor for rotation angles (default: π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Scale Residual Overlapping Block Feature Map V10.
        
        The circuit applies the following sequence of operations:
          1. Initializes the qubits in a uniform superposition using Hadamard gates.
          2. For each qubit, encodes a primary block of 8 features with RZ and RY rotations, and two overlapping blocks
             (forward and backward) using RX rotations, followed by a residual RZ rotation.
          3. Applies a local ring of CNOT gates, an offset entanglement layer (CZ gates), a full global CZ entanglement,
             and a star entanglement layer connecting the central qubit to all others.
        
        Args:
            x (np.ndarray): Input data vector of length 8 * n_qubits (e.g., 80 for 10 qubits), with values in [0, 1].
        """
        total_features = x.shape[0]
        expected_features = 8 * self.n_qubits
        if total_features != expected_features:
            raise ValueError(f"Input dimension must be {expected_features}, but got {total_features}.")
        
        # Step 1: Initialization - Apply Hadamard gate to all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
        
        # Step 2: Local Block Encoding for each qubit
        for q in range(self.n_qubits):
            # Primary Block: Process 8 features for qubit q
            block_start = 8 * q
            for k in range(8):
                feature_index = block_start + k
                angle = self.scale * x[feature_index]
                # Using 0-index: if k is even (i.e., original 1-index odd) use RZ, if odd use RY
                if k % 2 == 0:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])
            
            # Forward Overlapping Block: Process next 4 features using RX rotations
            for j in range(4):
                feature_index = (8 * (q + 1) + j) % total_features
                angle = self.scale * x[feature_index]
                qml.RX(phi=angle, wires=[q])
            
            # Backward Overlapping Block: Process previous 4 features using RX rotations
            for j in range(4):
                feature_index = (8 * q - (j + 1)) % total_features
                angle = self.scale * x[feature_index]
                qml.RX(phi=angle, wires=[q])
            
            # Residual Encoding: Extra RZ rotation using the last feature of the primary block
            feature_index = 8 * q + 7
            angle = self.scale * x[feature_index]
            qml.RZ(phi=angle, wires=[q])
        
        # Step 3: U_ring - Local ring entanglement using CNOT gates between adjacent qubits
        for q in range(self.n_qubits):
            qml.CNOT(wires=[q, (q + 1) % self.n_qubits])
        
        # Step 4: U_offset - Offset entanglement using CZ gates connecting qubits three apart
        for q in range(self.n_qubits):
            qml.CZ(wires=[q, (q + 3) % self.n_qubits])
        
        # Step 5: U_global - Global entanglement: Apply CZ gates between every pair of qubits
        for q in range(self.n_qubits):
            for p in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, p])
        
        # Step 6: U_star - Star entanglement: Connect central qubit (qubit 0) to all others using CNOT gates
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
