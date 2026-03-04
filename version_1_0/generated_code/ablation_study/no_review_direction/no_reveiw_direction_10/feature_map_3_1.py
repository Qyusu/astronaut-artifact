import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridDeterministicOverlapMapWithPartialCompleteEntanglement(BaseFeatureMap):
    """Hybrid Deterministic Overlap Map with Partial Complete Entanglement feature map.

    This feature map deterministically and redundantly encodes all 80 PCA-reduced features using a cyclic
    mapping function defined as:
        f(l, j, k) = ((j + l*k) mod 80) + 1
    where l is the layer index (starting from 1), j is the qubit index (starting from 0), and k indexes the
    rotation gate (1, 2, or 3). In each layer, every qubit undergoes three sequential rotation gates with
    an order that alternates between layers:
        - For even layers (l even): Rz (with scaling factor β), Rx (with scaling factor γ) and Ry (with scaling factor α).
        - For odd layers (l odd):  Rx (with scaling factor γ), Rz (with scaling factor β) and Ry (with scaling factor α).
    The rotation angles are computed as fixed linear functions of the input features, preserving the relative
    importance of each feature. After the rotational encoding in every layer, the circuit applies a two-tier
    entanglement strategy:
        1. A conventional ring of CNOT gates, connecting each qubit with its immediate neighbor in a circular
           fashion.
        2. A partial complete graph entanglement block that selectively connects non-neighboring qubits by
           applying additional CNOT gates (here, connecting each qubit with those at positions (j+2) and (j+3) mod n_qubits).

    This architecture leverages deterministic, overlapping encoding to maximize feature utilization and
    expressivity while maintaining fixed, non-trainable parameters suitable for NISQ devices.

    Args:
        n_qubits (int): Number of qubits to be used in the circuit.
        layers (int): Number of re-uploading layers. Default is 8.
        alpha (float): Scaling coefficient for the Ry gate. Default is 1.0.
        beta (float): Scaling coefficient for the Rz gate. Default is 1.0.
        gamma (float): Scaling coefficient for the Rx gate. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0) -> None:
        """Initialize the Hybrid Deterministic Overlap Map with Partial Complete Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of re-uploading layers. Defaults to 8.
            alpha (float, optional): Scaling coefficient for the Ry gate. Defaults to 1.0.
            beta (float, optional): Scaling coefficient for the Rz gate. Defaults to 1.0.
            gamma (float, optional): Scaling coefficient for the Rx gate. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the circuit for the Hybrid Deterministic Overlap Map with Partial Complete Entanglement.

        For each layer l (with l starting from 1), and each qubit j, three rotation gates are applied with parameters
        derived from a cyclic mapping of the 80-dimensional input x. The rotation order alternates between layers:
            - Even layers (l even): Rz(β*x[f(l,j,1)]), Rx(γ*x[f(l,j,2)]), Ry(α*x[f(l,j,3)]).
            - Odd layers  (l odd):  Rx(γ*x[f(l,j,1)]), Rz(β*x[f(l,j,2)]), Ry(α*x[f(l,j,3)]).
        The mapping function is defined as:
            f(l, j, k) = ((j + (l)*k) mod 80) in 0-indexed notation
        
        After the rotations, a two-tier entanglement strategy is applied:
            1. A conventional ring of CNOT gates connecting each qubit with its immediate neighbor.
            2. A partial complete graph entanglement block, where each qubit is further entangled with the qubits
               at positions (j+2) mod n_qubits and (j+3) mod n_qubits, capturing long-range feature correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        def feature_index(layer: int, qubit: int, k: int) -> int:
            # Convert layer to 1-indexed by using (layer + 1); mapping function: ((j + (l)*k) mod 80)
            return ((qubit + (layer + 1) * k) % 80)
        
        for layer in range(self.layers):
            # Apply data re-uploading rotations for each qubit
            for qubit in range(self.n_qubits):
                idx1: int = feature_index(layer, qubit, 1)
                idx2: int = feature_index(layer, qubit, 2)
                idx3: int = feature_index(layer, qubit, 3)
                
                # Determine rotation order based on the layer number (using 1-indexed layer value)
                if ((layer + 1) % 2) == 0:
                    # Even layer: apply Rz, then Rx, then Ry
                    qml.RZ(phi=self.beta * x[idx1], wires=[qubit])
                    qml.RX(phi=self.gamma * x[idx2], wires=[qubit])
                    qml.RY(phi=self.alpha * x[idx3], wires=[qubit])
                else:
                    # Odd layer: apply Rx, then Rz, then Ry
                    qml.RX(phi=self.gamma * x[idx1], wires=[qubit])
                    qml.RZ(phi=self.beta * x[idx2], wires=[qubit])
                    qml.RY(phi=self.alpha * x[idx3], wires=[qubit])
            
            # Apply conventional ring entanglement: connect each qubit to its immediate neighbor
            for qubit in range(self.n_qubits):
                target: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])
            
            # Apply partial complete graph entanglement block:
            # Selectively connect non-neighboring qubits to capture long-range correlations
            for qubit in range(self.n_qubits):
                target: int = (qubit + 2) % self.n_qubits
                qml.CNOT(wires=[qubit, target])
            for qubit in range(self.n_qubits):
                target: int = (qubit + 3) % self.n_qubits
                qml.CNOT(wires=[qubit, target])
