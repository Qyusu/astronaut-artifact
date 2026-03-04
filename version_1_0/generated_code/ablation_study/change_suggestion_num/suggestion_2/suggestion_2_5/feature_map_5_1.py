import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """
    Variance-Optimized Adaptive Sliding Window Map

    This feature map encodes an 80-dimensional PCA-reduced feature vector using an adaptive sliding-window
    scheme. The vector is partitioned into segments of 10 features each (corresponding to 10 qubits) with an adaptive
    stride which can be tuned based on offline variance and correlation analysis. In each layer, every qubit undergoes
    a fixed rotation: even layers use RY rotations and odd layers use RX rotations with angles given by lambda_scaling * π * feature_value.
    A local cyclic entanglement is then established via CZ gates between adjacent qubits.
    Intermediate global entanglement stages (inserted after layers 2, 4, 6, and 8) use ControlledPhaseShift gates
    over a set of qubits (even-indexed by default) to propagate broad correlations. Finally, a targeted entanglement stage
    applies additional ControlledPhaseShift gates selectively between qubits based on a thresholded PCA correlation analysis.

    Note: Although the mapping design is independent of the number of qubits, it is intended to run on a 10-qubit simulator.
    """

    def __init__(self, 
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 adaptive_strides: List[int] = None,
                 global_cp_phase: float = np.pi/4,
                 targeted_entanglement_pairs: List[Tuple[int, int]] = None,
                 targeted_cp_phase: float = np.pi/6) -> None:
        """
        Initialize the Variance-Optimized Adaptive Sliding Window Map feature map.

        Args:
            n_qubits (int): Number of qubits; the circuit is designed for 10 qubits.
            lambda_scaling (float, optional): Scaling factor for rotation angles. Default is 1.0.
            adaptive_strides (List[int], optional): List of strides for the adaptive sliding window for each layer.
                Each stride determines how far to slide the window to pick the next block of 10 features.
                Default is [8, 8, 8, 8, 8, 8, 8, 8, 8, 8] (10 layers with constant stride 8).
            global_cp_phase (float, optional): Phase angle for the intermediate global entanglement stages. Default is π/4.
            targeted_entanglement_pairs (List[Tuple[int, int]], optional): List of qubit pairs (as tuples) for the final targeted
                entanglement stage. Default is [(0,5), (1,6), (2,7), (3,8), (4,9)].
            targeted_cp_phase (float, optional): Phase angle for the final targeted entanglement stage. Default is π/6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.global_cp_phase: float = global_cp_phase
        self.targeted_cp_phase: float = targeted_cp_phase

        # If adaptive strides are not provided, use a default constant stride of 8 for 10 layers.
        if adaptive_strides is None:
            self.adaptive_strides: List[int] = [8] * 10
        else:
            self.adaptive_strides = adaptive_strides
        
        # Determine the number of layers based on the adaptive strides list
        self.n_layers: int = len(self.adaptive_strides)

        # If targeted entanglement pairs are not provided, use a default set of pairs.
        if targeted_entanglement_pairs is None:
            self.targeted_entanglement_pairs: List[Tuple[int, int]] = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.targeted_entanglement_pairs = targeted_entanglement_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Variance-Optimized Adaptive Sliding Window Map.

        The 80-dimensional input x is assumed to be normalized. The data is segmented using an adaptive sliding-window
        approach with a fixed block size of 10 features per layer. The starting index for layer l is determined by
        the cumulative sum of adaptive strides. If the window exceeds the available features, the last 10 features are used.

        In each layer:
          - Even layers use RY rotations; odd layers use RX rotations, with angle = lambda_scaling * π * feature_value.
          - A local cyclic entanglement is applied via CZ gates between each qubit and its neighbor (with wrap-around).
          - After layers 2, 4, 6, and 8, an intermediate global entanglement stage is inserted using ControlledPhaseShift gates
            applied among even-indexed qubits (by default, qubits [0, 2, 4, 6, 8]).

        After all layers, a final targeted entanglement stage is applied using ControlledPhaseShift gates between qubit pairs
        specified by a thresholded PCA correlation analysis.

        Args:
            x (np.ndarray): The normalized input feature vector of shape (80,).
        """
        start_index = 0
        for layer in range(self.n_layers):
            # Determine the start index for the current layer using the adaptive sliding window
            current_start = start_index
            if current_start + self.n_qubits <= len(x):
                group = x[current_start: current_start + self.n_qubits]
            else:
                # If not enough features remain, use the last 'n_qubits' features
                group = x[-self.n_qubits:]
            
            # Apply single-qubit rotations according to the layer's parity
            for qubit in range(self.n_qubits):
                angle = self.lambda_scaling * np.pi * group[qubit]
                if layer % 2 == 0:
                    # Even layer: apply RY rotation
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    # Odd layer: apply RX rotation
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply local cyclic entanglement using CZ gates between adjacent qubits (with wrap-around)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Intermediate global entanglement stage after layers 2, 4, 6, and 8
            if layer in [2, 4, 6, 8]:
                # Select even-indexed qubits for global entanglement (default pattern for 10 qubits)
                global_qubits = [q for q in range(self.n_qubits) if q % 2 == 0]
                for idx in range(len(global_qubits)):
                    current_wire = global_qubits[idx]
                    next_wire = global_qubits[(idx + 1) % len(global_qubits)]
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[current_wire, next_wire])
            
            # Update the starting index for the next layer using the adaptive stride
            start_index += self.adaptive_strides[layer]
        
        # Final targeted entanglement stage based on thresholded PCA correlation matrix
        for (wire_a, wire_b) in self.targeted_entanglement_pairs:
            qml.ControlledPhaseShift(phi=self.targeted_cp_phase, wires=[wire_a, wire_b])
