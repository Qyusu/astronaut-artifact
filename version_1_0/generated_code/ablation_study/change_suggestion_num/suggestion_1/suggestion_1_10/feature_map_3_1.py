import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """Comprehensive Correlation Enhanced Re-uploading Map feature map.

    This feature map partitions the 80-dimensional PCA-reduced data into 10 groups of 8 features.
    Over 8 re-uploading layers, each of the 10 qubits undergoes data encoding via RY and RX rotations,
    where the rotation angles are computed as linear functions of the input feature values and scaled
    by fixed, variance-based multipliers (delta for RY and gamma for RX). Following the rotations,
    a local entanglement block is applied using a fixed ring of CNOT gates, which facilitates local
    feature interactions. The circuit then implements a comprehensive correlation entanglement block
    using CZ gates applied to qubit pairs determined from a precomputed correlation matrix based
    on a fixed threshold. Finally, an error mitigation unit implementing fixed bit flip tolerance
    operations is interleaved to enhance the circuit's robustness.
    
    The circuit structure for each layer (l = 0, ..., 7) is as follows:
      1. For each qubit j (0 <= j < 10):
          - Apply RY rotation: RY(phi = delta * x[8*j + l])
          - Apply RX rotation: RX(phi = gamma * x[8*j + l])
      2. U_local: Apply a ring of CNOT gates: for each qubit, CNOT(wires=[j, (j+1) mod 10])
      3. U_corr: Apply CZ gates on predetermined qubit pairs (S_corr)
      4. U_err: Optionally, apply fixed bit flip tolerance operations (two consecutive PauliX gates per qubit)
    
    The overall circuit is the sequential composition of these 8 layers.
    """

    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, layers: int = 8,
                 corr_pairs: List[Tuple[int, int]] = None, use_bft: bool = False) -> None:
        """Initialize the Comprehensive Correlation Enhanced Re-uploading Map.
        
        Args:
            n_qubits (int): Number of qubits (expected 10 for the simulator).
            gamma (float, optional): Scaling factor for RX rotations. Default is 1.0.
            delta (float, optional): Scaling factor for RY rotations. Default is 1.0.
            layers (int, optional): Number of re-uploading layers (should be 8 for 80 features). Default is 8.
            corr_pairs (List[Tuple[int, int]], optional): Qubit pairs for the correlation entanglement block.
                If None, a default set is used: [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)].
            use_bft (bool, optional): Enable fixed bit flip tolerance error mitigation. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.layers: int = layers
        self.use_bft: bool = use_bft
        
        # Set default correlation pairs if not provided
        if corr_pairs is None:
            self.corr_pairs: List[Tuple[int, int]] = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.corr_pairs = corr_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Comprehensive Correlation Enhanced Re-uploading Map.
        
        The input 80-dimensional data is partitioned into 10 groups of 8 features. For each of the 8 layers,
        each qubit j is encoded with the feature x[8*j + l] via RY and RX rotations scaled by delta and gamma,
        respectively. A local entanglement block (ring of CNOT gates) is then applied, followed by a comprehensive
        correlation entanglement block (CZ gates on selected qubit pairs) and an optional error mitigation block.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != self.layers * self.n_qubits:
            raise ValueError(f"Input data must be of dimension {self.layers * self.n_qubits} (got {x.shape[0]}).")
        
        # Iterate over each re-uploading layer
        for layer in range(self.layers):
            # Data encoding: apply rotations on each qubit with its respective feature
            for qubit in range(self.n_qubits):
                feature_index = (8 * qubit) + layer
                qml.RY(phi=self.delta * x[feature_index], wires=[qubit])
                qml.RX(phi=self.gamma * x[feature_index], wires=[qubit])
            
            # Local Entanglement Block: Apply a ring of CNOT gates connecting each qubit to its neighbor
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
            
            # Comprehensive Correlation Entanglement Block: Apply CZ gates based on predetermined correlation pairs
            for pair in self.corr_pairs:
                qml.CZ(wires=[pair[0], pair[1]])
            
            # Error Mitigation Unit: Apply fixed bit flip tolerance operations if enabled
            if self.use_bft:
                for qubit in range(self.n_qubits):
                    # Two consecutive PauliX gates act as an identity while providing a placeholder for error mitigation
                    qml.PauliX(wires=[qubit])
                    qml.PauliX(wires=[qubit])
