import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GranularGroupCalibratedRotationStarPatternEntanglementFeatureMap(BaseFeatureMap):
    """
    Granular Group-Calibrated Rotation with Star-Pattern All-to-All Entanglement Feature Map.
    
    This feature map partitions an 80-dimensional input (assumed to be PCA-reduced) into 10 groups, each
    of 8 features, which are mapped onto 10 qubits. For each group i, local encoding is performed by applying
    alternating RZ and RY rotations. The rotation angle for each feature in the group is determined by:

        angle = (α_i * π + β_i * δ + γ_i * μ) * x

    where α_i, β_i, and γ_i are fixed, group-specific scaling parameters, δ is the normalized variance
    of the group, and μ is the normalized mean absolute deviation of that group's features.

    After local rotations, a two-stage entanglement scheme is used. First, a cyclic ring entanglement layer
    couples adjacent qubits to establish short-range correlations. Then, a star-pattern all-to-all entanglement
    layer couples a designated hub qubit (qubit 0) to all other qubits, promoting global feature interdependencies.

    The overall circuit structure is given by:
    
        |Φ(x)⟩ = U_star [ ⨂_{i=1}^{10} ∏_{j=1}^{8} RZ((α_iπ + β_i · δ + γ_i · μ) x_{8(i-1)+j}) RY((α_iπ + β_i · δ + γ_i · μ) x_{8(i-1)+j}) ] U_ring |0⟩^(⊗10)
    
    Note: This implementation assumes that 80 features perfectly partition among the provided number of qubits (10).
    """

    def __init__(self, n_qubits: int, alpha: list[float] = None, beta: list[float] = None, gamma: list[float] = None) -> None:
        """Initialize the Granular Group-Calibrated Rotation with Star-Pattern All-to-All Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically 10 qubits are used.
            alpha (list of float, optional): Group-specific scaling constants for the π term. Default is [1.0]*n_qubits.
            beta (list of float, optional): Group-specific scaling constants for the variance term. Default is [0.5]*n_qubits.
            gamma (list of float, optional): Group-specific scaling constants for the mean absolute deviation term. Default is [0.25]*n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        
        # Set default scaling parameters if not provided
        if alpha is None:
            self.alpha = [1.0] * n_qubits
        else:
            if len(alpha) != n_qubits:
                raise ValueError(f"Length of alpha must equal n_qubits ({n_qubits}).")
            self.alpha = alpha
        
        if beta is None:
            self.beta = [0.5] * n_qubits
        else:
            if len(beta) != n_qubits:
                raise ValueError(f"Length of beta must equal n_qubits ({n_qubits}).")
            self.beta = beta
        
        if gamma is None:
            self.gamma = [0.25] * n_qubits
        else:
            if len(gamma) != n_qubits:
                raise ValueError(f"Length of gamma must equal n_qubits ({n_qubits}).")
            self.gamma = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Granular Group-Calibrated Rotation with Star-Pattern All-to-All Entanglement feature map.
        
        The 80-dimensional input vector is partitioned into non-overlapping groups (each of size 80/n_qubits, here 8).
        For each group, two statistical measures are computed:
          - Normalized variance (δ) of the group's features
          - Normalized mean absolute deviation (μ) of the group's features
        These measures, together with fixed scaling constants (α, β, γ), determine the rotation angles for the
        alternating RZ and RY gates applied on the corresponding qubit.
        
        After local rotations, the circuit applies a cyclic ring entanglement layer to couple adjacent qubits,
        followed by a star-pattern entanglement layer that connects the hub qubit (qubit 0) to all others.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")

        group_size = 80 // self.n_qubits
        
        # Local rotation block for each qubit/group
        for qubit in range(self.n_qubits):
            # Extract the group features for the current qubit
            group_features = x[qubit * group_size : (qubit + 1) * group_size]
            
            # Compute the normalized variance (δ) for this group
            group_variance = np.var(group_features)
            
            # Compute the normalized mean absolute deviation (μ) for this group
            group_mean = np.mean(group_features)
            group_mad = np.mean(np.abs(group_features - group_mean))
            
            # Apply alternating RZ and RY rotations for each feature in the group
            for feature in group_features:
                angle = (self.alpha[qubit] * np.pi + self.beta[qubit] * group_variance + self.gamma[qubit] * group_mad) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Entanglement layer 1: Cyclic ring entanglement (couple adjacent qubits)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
        
        # Entanglement layer 2: Star-pattern all-to-all entanglement with hub at qubit 0
        hub_qubit = 0
        for target_qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[hub_qubit, target_qubit])
