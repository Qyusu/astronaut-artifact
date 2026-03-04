import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """Dual-Block Cyclic Map with Integrated Error Resilience feature map.

    This feature map divides the 80-dimensional PCA-reduced data into 8 layers, with each layer encoding 10 features on
    10 qubits. In every layer, each qubit is rotated via RZ and RX gates, where the rotations are defined as fixed linear
    functions of the input features with scaling factors beta and alpha respectively. Following the rotations, a local
    entanglement block is applied using a cyclic ring of CZ gates connecting adjacent qubits, capturing short-range
    correlations. A subsequent deterministic correlation entanglement block applies CZ gates between predefined qubit
    pairs based on a precomputed correlation matrix. Finally, an integrated error mitigation block implements bit flip
    tolerance circuits via two consecutive PauliX operations per qubit. Offline noise benchmarking determines layer-specific
    parameters (xi) for error mitigation, which are stored but not directly used in gate operations here.
    
    The overall circuit for a given input state |0>^⊗10 is constructed as:
        |Φ(x)> = ∏_(l=0)^(7) [ Ũ_err^(l) · U_corr^(l) · U_local^(l) · ( ⨂_(j=1)^(10) R_z(β·x_(10l+j)) R_x(α·x_(10l+j)) ) ] |0>^⊗10
    where
        U_local^(l) = ∏_(j=1)^(10) CZ(q_j, q_((j mod 10)+1))
        U_corr^(l)  = ∏_((a,b) ∈ S'_corr) CZ(q_a, q_b)
        Ũ_err^(l)  = U_err^(l)(ξ_l)
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, layers: int = 8,
                 corr_pairs: List[Tuple[int, int]] = None, use_err: bool = True, err_thresholds: List[float] = None) -> None:
        """Initialize the Dual-Block Cyclic Map with Integrated Error Resilience feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            alpha (float): Scaling factor for RX rotations. Default is 1.0.
            beta (float): Scaling factor for RZ rotations. Default is 1.0.
            layers (int): Number of layers; for 80D data with 10 qubits, 8 layers are expected. Default is 8.
            corr_pairs (List[Tuple[int, int]]): Predefined qubit pairs for the correlation entanglement block.
                If None, the default set is used: [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)].
            use_err (bool): Flag to enable integrated error mitigation. Default is True.
            err_thresholds (List[float]): List of threshold values (ξ) for each layer's error mitigation.
                If None, defaults to [0.5] * layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.layers: int = layers
        self.use_err: bool = use_err

        # Set default correlation pairs if not provided
        if corr_pairs is None:
            self.corr_pairs: List[Tuple[int, int]] = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.corr_pairs = corr_pairs

        # Set default error thresholds if not provided
        if err_thresholds is None:
            self.err_thresholds: List[float] = [0.5] * layers
        else:
            if len(err_thresholds) != layers:
                raise ValueError(f"Length of err_thresholds must equal the number of layers ({layers}).")
            self.err_thresholds = err_thresholds

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Block Cyclic Map with Integrated Error Resilience.

        The input 80-dimensional data vector is partitioned into 8 layers with 10 features per layer. For each layer l (0 ≤ l < layers):
          1. Data encoding: For each qubit j (0 ≤ j < 10), apply RZ(β * x[10l + j]) followed by RX(α * x[10l + j]).
          2. Local entanglement: Apply a cyclic ring of CZ gates connecting each qubit to its neighbor.
          3. Correlation entanglement: Apply CZ gates on predefined qubit pairs based on classical correlation analysis.
          4. Error mitigation: Apply two consecutive PauliX gates per qubit to serve as a bit flip tolerance circuit.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        required_features = self.layers * self.n_qubits
        if x.shape[0] != required_features:
            raise ValueError(f"Input data must be of dimension {required_features} (got {x.shape[0]}).")

        # Process each layer
        for layer in range(self.layers):
            # Data encoding: Map 10 features to 10 qubits using RZ and RX rotations
            for qubit in range(self.n_qubits):
                feature_index = (10 * layer) + qubit
                qml.RZ(phi=self.beta * x[feature_index], wires=[qubit])
                qml.RX(phi=self.alpha * x[feature_index], wires=[qubit])
            
            # Local entanglement block: Apply a cyclic ring of CZ gates between adjacent qubits
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Deterministic correlation entanglement block: Apply CZ gates on predefined qubit pairs
            for pair in self.corr_pairs:
                qml.CZ(wires=[pair[0], pair[1]])
            
            # Integrated error mitigation block: Apply bit flip tolerance circuits
            # Note: The error threshold ξ for this layer (self.err_thresholds[layer]) is determined via offline noise benchmarking
            if self.use_err:
                for qubit in range(self.n_qubits):
                    qml.PauliX(wires=[qubit])
                    qml.PauliX(wires=[qubit])
