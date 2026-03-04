import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
# New imports below this line
from scipy.stats import skew


class AdaptiveGroupCalibratedRotationDualStageSparseAllToAllEntanglementFeatureMap(BaseFeatureMap):
    """
    Adaptive Group-Calibrated Rotation with Dual-Stage & Sparse All-to-All Entanglement (Noise-Aware Calibration Enhanced) Feature Map.

    This feature map encodes an 80-dimensional input (after PCA reduction) by dividing it into non-overlapping groups 
    that are each mapped onto a distinct qubit. For each group (of size 8 for a 10-qubit implementation), group-specific scaling
    constants (alpha, beta, gamma) are applied to compute the rotation angles according to the linear function:

       angle = (alpha_i * π + beta_i * (variance) + gamma_i * (skewness)) * x

    where the variance (δ) is computed for the group (as normalized variance) and the skewness (η) is evaluated as a
    higher-order moment. Two sequential local rotation blocks are implemented (each applying an alternating sequence of RZ and RY
    gates on every qubit) interleaved with dual-stage entanglement layers. The first entanglement layer (U_ring) applies a
    standard cyclic ring connectivity, while the second stage applies a reversed cyclic ring (U_ring^(rev)) followed by a
    sparse all-to-all entanglement (U_sparse) implemented via fixed qubit pairings (e.g., pairing qubits separated by n_qubits/2).

    The overall circuit structure is:

        |Φ(x)⟩ = U_sparse · U_ring^(rev) · [ ⨂_{i=1}^{10} ∏_{j=1}^{8} RZ_i,j RY_i,j ] · U_ring · [ ⨂_{i=1}^{10} ∏_{j=1}^{8} RZ_i,j RY_i,j ] |0⟩^(⊗10)
    
    Note: This implementation assumes that 80 features can be evenly divided among the provided number of qubits (typically 10).
    Group-specific scaling constants (alpha, beta, gamma) should be provided as lists of length equal to n_qubits. If not,
    defaults [1.0]*n_qubits, [0.5]*n_qubits, and [0.25]*n_qubits are used for alpha, beta, and gamma respectively.
    """

    def __init__(self, n_qubits: int, alpha: list[float] = None, beta: list[float] = None, gamma: list[float] = None) -> None:
        """Initialize the Adaptive Group-Calibrated Rotation Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically 10 qubits are used.
            alpha (list of float, optional): Group-specific scaling constants for the π term. Default is [1.0]*n_qubits.
            beta (list of float, optional): Group-specific scaling constants for the variance term. Default is [0.5]*n_qubits.
            gamma (list of float, optional): Group-specific scaling constants for the skewness term. Default is [0.25]*n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        
        # Set default scaling constants if not provided
        if alpha is None:
            self.alpha = [1.0] * n_qubits
        else:
            if len(alpha) != n_qubits:
                raise ValueError(f"Length of alpha ({len(alpha)}) must equal n_qubits ({n_qubits}).")
            self.alpha = alpha

        if beta is None:
            self.beta = [0.5] * n_qubits
        else:
            if len(beta) != n_qubits:
                raise ValueError(f"Length of beta ({len(beta)}) must equal n_qubits ({n_qubits}).")
            self.beta = beta

        if gamma is None:
            self.gamma = [0.25] * n_qubits
        else:
            if len(gamma) != n_qubits:
                raise ValueError(f"Length of gamma ({len(gamma)}) must equal n_qubits ({n_qubits}).")
            self.gamma = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Group-Calibrated Rotation Feature Map.

        The 80-dimensional input vector is divided into non-overlapping groups (each of size 80/n_qubits).
        For each group, the normalized variance and skewness are computed, and these statistics, along with the 
        group-specific scaling constants, determine the rotation angles for the RZ and RY gates applied on the corresponding qubit.

        The circuit then applies a dual-stage entanglement: first with a standard cyclic ring (U_ring), followed by a
        reversed cyclic ring (U_ring^(rev)), and finally a sparse all-to-all entanglement (U_sparse) using fixed sparse pairings.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Validate the input dimension
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")

        group_size: int = 80 // self.n_qubits
        
        # First local rotation block
        for qubit in range(self.n_qubits):
            # Extract features for this qubit/group
            group_features = x[qubit * group_size : (qubit + 1) * group_size]
            # Compute group-level statistics: variance and skewness
            group_variance = np.var(group_features)  # Normalized variance
            group_skew = skew(group_features)          # Skewness as a higher-order moment
            
            # Apply an alternating sequence of RZ and RY rotations for each feature in the group
            for feature in group_features:
                angle = (self.alpha[qubit] * np.pi + self.beta[qubit] * group_variance + self.gamma[qubit] * group_skew) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # First entanglement layer: Standard cyclic ring (U_ring)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
        
        # Second local rotation block
        for qubit in range(self.n_qubits):
            group_features = x[qubit * group_size : (qubit + 1) * group_size]
            group_variance = np.var(group_features)
            group_skew = skew(group_features)
            
            for feature in group_features:
                angle = (self.alpha[qubit] * np.pi + self.beta[qubit] * group_variance + self.gamma[qubit] * group_skew) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Second entanglement layer: Reversed cyclic ring (U_ring^(rev))
        for qubit in range(self.n_qubits):
            previous_qubit = (qubit - 1) % self.n_qubits
            qml.CNOT(wires=[qubit, previous_qubit])
        
        # Third entanglement layer: Sparse all-to-all entanglement (U_sparse)
        # For an even number of qubits, connect qubit i with qubit (i + n_qubits/2) mod n_qubits
        if self.n_qubits % 2 == 0:
            offset = self.n_qubits // 2
            for i in range(offset):
                qml.CNOT(wires=[i, (i + offset) % self.n_qubits])
        else:
            # For odd number of qubits, use a fixed sparse pairing (e.g., cyclic shift by 2 positions)
            for i in range(self.n_qubits):
                target = (i + 2) % self.n_qubits
                if i < target:
                    qml.CNOT(wires=[i, target])
