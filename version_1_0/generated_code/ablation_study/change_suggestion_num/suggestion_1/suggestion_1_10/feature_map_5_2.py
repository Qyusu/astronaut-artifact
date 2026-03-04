import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Classical Relabeling Integrated Cyclic Feature Map.

    This feature map divides the 80-dimensional input (post-PCA reduction) into 8 sequential layers,
    with each layer encoding 10 features on dedicated qubits using fixed RX and RZ rotations.
    The rotation angles are computed as linear functions of the input features scaled by factors alpha and beta.
    After the data encoding of each layer, a predetermined classical relabeling (via a cyclic permutation
    of qubit indices) is applied. This step redistributes the encoded information without adding extra quantum
    gate depth. Then, a local entanglement block is executed as a cyclic ring of CZ gates on the relabeled
    qubits, followed by a global entanglement block that applies CZ gates according to a full, precomputed
    correlation matrix (provided as a list of qubit pairs). This design is fully compatible with existing hardware
    calibration routines and hybrid FPGA-based simulations.

    The overall circuit structure for an input |x> is given by:
      |Φ(x)> = ∏ₗ₌₀⁷ [ U_corr^(l) · U_local^(l, relabeled) · (⊗₍ⱼ₌₁₎¹⁰ Rz(β · x₍₁₀ₗ₊ⱼ₎) Rx(α · x₍₁₀ₗ₊ⱼ₎)) ] |0>^(⊗10)
    where U_local^(l, relabeled) is implemented as a cyclic ring of CZ gates over the relabeled qubits and
    U_corr^(l) applies CZ gates for qubit pairs defined in a full correlation matrix.
    """
    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, layers: int = 8,
                 corr_pairs: Optional[List[Tuple[int, int]]] = None) -> None:
        """Initialize the Classical Relabeling Integrated Cyclic Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input organized into 8 layers, n_qubits should be 10.
            alpha (float): Scaling factor for RX rotations.
            beta (float): Scaling factor for RZ rotations.
            layers (int): Number of layers; default is 8.
            corr_pairs (Optional[List[Tuple[int, int]]]): List of qubit pairs for the global entanglement block. 
                If None, defaults to all pairs (i, j) with i < j.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.layers: int = layers
        if corr_pairs is None:
            self.corr_pairs: List[Tuple[int, int]] = [
                (i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)
            ]
        else:
            self.corr_pairs = corr_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Classical Relabeling Integrated Cyclic Feature Map.

        The 80-dimensional input x is divided into 8 layers (each having 10 features).
        For each layer l (0 ≤ l < 8) and each qubit j (0 ≤ j < n_qubits):
          - The feature used is x[10*l + j].
          - A Rz rotation with angle (beta * x[10*l + j]) and a Rx rotation with angle (alpha * x[10*l + j])
            are applied on the qubit indicated by the current classical relabeling mapping.
        After the data encoding, a classical relabeling step is performed by cyclically permuting the qubit indices.
        Then, a local entanglement block (cyclic ring of CZ gates) is applied on the relabeled qubits,
        followed by a global entanglement block that applies CZ gates for each qubit pair in the correlation matrix.

        Args:
            x (np.ndarray): Input feature vector with 80 elements (n_qubits * layers).
        """
        required_features = self.n_qubits * self.layers
        if x.shape[0] != required_features:
            raise ValueError(f"Input data must be of dimension {required_features}, got {x.shape[0]}")

        # Initialize the classical relabeling mapping (logical to physical qubit indices)
        current_mapping = list(range(self.n_qubits))

        # Process each layer sequentially
        for layer in range(self.layers):
            # Data encoding: apply rotations on each qubit according to the current mapping
            for qubit in range(self.n_qubits):
                feature_index = self.n_qubits * layer + qubit
                qml.RZ(phi=self.beta * x[feature_index], wires=[current_mapping[qubit]])
                qml.RX(phi=self.alpha * x[feature_index], wires=[current_mapping[qubit]])

            # Classical relabeling: update the mapping via a cyclic permutation to redistribute encoded information
            current_mapping = current_mapping[1:] + current_mapping[:1]

            # Local entanglement block: apply a cyclic ring of CZ gates on the relabeled qubits
            for j in range(self.n_qubits):
                qml.CZ(wires=[current_mapping[j], current_mapping[(j + 1) % self.n_qubits]])

            # Global entanglement block: apply CZ gates for qubit pairs defined in the correlation matrix
            for pair in self.corr_pairs:
                qml.CZ(wires=[current_mapping[pair[0]], current_mapping[pair[1]]])
