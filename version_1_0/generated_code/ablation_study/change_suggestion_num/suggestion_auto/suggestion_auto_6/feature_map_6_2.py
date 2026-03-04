import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Overlapping Uniform Map with Fixed Scaling feature map.

    This feature map divides the 80-dimensional input into 16 overlapping layers using a sliding window with a shift of 5.
    Each layer encodes 10 features so that every feature is represented in exactly two layers.
    In each layer, every qubit undergoes two rotations:
      - an R_Z rotation, and then
      - an R_X rotation,
    with rotation angles computed as π multiplied by a scaling factor s(l) and the normalized feature value.
    Here, s(l) is 1 for all layers except for one designated layer (default layer 8) where s(l) is set to a fixed scaling factor
    (default value 1.1) to enhance inter-feature separability and mitigate noise effects.
    After the rotations, every layer applies a uniform reversed cyclic entanglement pattern by connecting each qubit to its immediate
    predecessor (modulo 10) via a CNOT gate. Additionally, in the designated scaled layer, an extra fixed Controlled Phase Shift gate
    (CPHASE) is inserted between qubits 0 and 5 to capture higher-order interactions.

    Formula:
      Φ(x) = ∏ₗ₌₀¹⁵ [ ( ⨂ⱼ₌₀⁹ R_Z(π · s(l) · x_{(5l+j) mod 80}) R_X(π · s(l) · x_{(5l+j) mod 80}) )
                         U_rev
                         (CPHASE₍0,5₎)^(δ(l)) ],
    where
      - U_rev = ∏ⱼ₌₀⁹ CNOT(j, (j-1) mod 10),
      - δ(l) = 1 if l is the designated layer and 0 otherwise,
      - and s(l) = scaling_factor for the designated layer, otherwise 1.
    """

    def __init__(self, n_qubits: int, designated_layer: int = 8, scaling_factor: float = 1.1, rotation_multiplier: float = np.pi, cphase_angle: float = np.pi/2) -> None:
        """Initialize the Overlapping Uniform Map with Fixed Scaling feature map.

        Args:
            n_qubits (int): number of qubits (expected to be 10 for an 80-feature input).
            designated_layer (int, optional): Layer index (0-indexed) where scaling and extra CPHASE gate are applied. Defaults to 8.
            scaling_factor (float, optional): Fixed factor for scaling in the designated layer. Defaults to 1.1.
            rotation_multiplier (float, optional): Factor (typically π) for rotation angles. Defaults to np.pi.
            cphase_angle (float, optional): The fixed phase angle for the CPHASE gate in the designated layer. Defaults to np.pi/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.designated_layer: int = designated_layer
        self.scaling_factor: float = scaling_factor
        self.rotation_multiplier: float = rotation_multiplier
        self.cphase_angle: float = cphase_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping Uniform Map with Fixed Scaling feature map.

        The 80-dimensional input data is encoded in 16 overlapping layers using a sliding window with a shift of 5. In each layer l (0 ≤ l ≤ 15):
          1. For each qubit j (0 ≤ j ≤ 9), the feature index is computed as (5*l + j) mod 80.
          2. The rotation angle is then calculated as: rotation_multiplier * s(l) * x[feature_index], where s(l) = scaling_factor if
             l is the designated layer, and 1 otherwise.
          3. An R_Z gate followed by an R_X gate is applied to each qubit with the computed angle.
          4. A reversed cyclic entanglement is applied by using a CNOT gate from each qubit j to qubit ((j-1) mod n_qubits).
          5. In the designated layer, an additional fixed Controlled Phase Shift gate is applied between qubits 0 and 5.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each feature normalized in the range [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")

        n_layers = 16  # Fixed number of layers for overlapping sliding window encoding
        
        for l in range(n_layers):
            # Determine the scaling factor for this layer: use the fixed scaling_factor for the designated layer
            factor = self.scaling_factor if l == self.designated_layer else 1.0
            
            # Apply rotations for each qubit in the layer
            for j in range(self.n_qubits):
                # Compute feature index using a sliding window with shift of 5 and modulo 80
                feature_index = (5 * l + j) % 80
                angle = self.rotation_multiplier * factor * x[feature_index]
                
                # Apply R_Z and then R_X rotations on qubit j
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Apply reversed cyclic entanglement: each qubit j controls a CNOT on qubit ((j-1) mod n_qubits)
            for j in range(self.n_qubits):
                target = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # In the designated (scaled) layer, apply an additional fixed Controlled Phase Shift gate between qubits 0 and 5
            if l == self.designated_layer:
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[0, 5])
