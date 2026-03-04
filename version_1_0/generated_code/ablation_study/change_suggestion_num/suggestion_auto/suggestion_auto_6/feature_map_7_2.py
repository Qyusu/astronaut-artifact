import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Reinforcement Map with Extra Critical Layer feature map.

    This feature map partitions an 80-dimensional PCA-reduced input into eight non-overlapping blocks of 10 features
    that are each encoded into separate layers on a 10-qubit quantum circuit. In each of the eight primary layers, every
    qubit undergoes a pair of rotations: an R_Z gate followed by an R_X gate, both with angles set to π multiplied by the
    corresponding feature value. After these rotations, a uniform reversed cyclic entanglement is applied, connecting each qubit
    to its immediate predecessor (mod 10) using a CNOT gate.
    
    A ninth reinforcement layer is then appended to emphasize critical features. In this reinforcement layer, each qubit
    first receives a feature-specific phase shift P(θ), where θ is computed as (π/2) times a predetermined, non-trainable
    coefficient that reflects the feature's relative importance. This is followed by the same R_Z and R_X rotations (using
    the feature values selected via a fixed reinforcement mapping) and a final reversed cyclic entanglement.
    
    The reinforcement mapping is defined (using 1-indexed notation) as:
      γ(1)=1, γ(2)=5, γ(3)=15, γ(4)=25, γ(5)=35, γ(6)=45, γ(7)=55, γ(8)=65, γ(9)=75, γ(10)=80.
    In the implementation below, these indices are converted to 0-indexed values: [0, 4, 14, 24, 34, 44, 54, 64, 74, 79].
    """

    def __init__(self, n_qubits: int = 10, rotation_multiplier: float = np.pi, critical_coeff: np.ndarray = None) -> None:
        """Initialize the Hybrid Reinforcement Map with Extra Critical Layer feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (should be 10 for encoding 80 features over 8 layers plus reinforcement).
            rotation_multiplier (float, optional): Multiplier for the rotation angles (typically π). Defaults to np.pi.
            critical_coeff (np.ndarray, optional): A fixed array of coefficients (of length 10) for the reinforcement phase shifts.
                Each coefficient w is used to compute the phase shift angle as (π/2) * w. If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier
        self.n_primary_layers: int = 8  # There are 8 primary layers (each handling 10 features)
        
        # Set the predetermined critical coefficients for the reinforcement layer
        if critical_coeff is None:
            self.critical_coeff = np.ones(self.n_qubits)  # Default: all ones
        else:
            if len(critical_coeff) != self.n_qubits:
                raise ValueError(f"critical_coeff must be of length {self.n_qubits}")
            self.critical_coeff = np.array(critical_coeff)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Reinforcement Map with Extra Critical Layer feature map.

        The input x is an 80-dimensional vector (8 primary layers × 10 features per layer).
        For each of the 8 primary layers:
          - Each of the 10 qubits is rotated using an R_Z gate and then an R_X gate with angle = π * feature_value.
          - A uniform reversed cyclic entanglement is applied, where each qubit j is entangled with qubit (j-1 mod 10) via a CNOT.
        The reinforcement layer then encodes 10 critical features specified by the fixed mapping:
          [γ(1), γ(2), …, γ(10)] = [1, 5, 15, 25, 35, 45, 55, 65, 75, 80] (1-indexed),
        which corresponds to indices [0, 4, 14, 24, 34, 44, 54, 64, 74, 79] in 0-indexed form.
        In the reinforcement layer, each qubit first receives a feature-specific phase shift P(θ) (implemented via a PhaseShift
        gate) with angle θ = (π/2) * w, where w is the predetermined coefficient. It is then followed by an R_Z and an R_X rotation
        with angle = π * feature_value, and finally the same reversed cyclic entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with normalized feature values in [0, 1].
        """
        expected_features = self.n_primary_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, got {x.shape[0]}")

        # Apply the 8 primary layers
        for layer in range(self.n_primary_layers):
            # For each qubit in the current layer, apply R_Z and R_X rotations based on the corresponding feature
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = self.rotation_multiplier * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply uniform reversed cyclic entanglement in the primary layer
            for j in range(self.n_qubits):
                target = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
        
        # Define the reinforcement mapping (0-indexed)
        reinforcement_indices = [0, 4, 14, 24, 34, 44, 54, 64, 74, 79]
        
        # Apply the reinforcement layer
        for qubit in range(self.n_qubits):
            # Get the corresponding feature index for reinforcement
            feat_index = reinforcement_indices[qubit]
            # Compute the phase shift specific to the critical qubit using its predetermined coefficient
            phase_angle = (np.pi / 2) * self.critical_coeff[qubit]
            qml.PhaseShift(phi=phase_angle, wires=[qubit])
            
            # Apply R_Z and R_X rotations for the reinforcement feature
            angle = self.rotation_multiplier * x[feat_index]
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
        
        # Apply uniform reversed cyclic entanglement in the reinforcement layer
        for j in range(self.n_qubits):
            target = (j - 1) % self.n_qubits
            qml.CNOT(wires=[j, target])
