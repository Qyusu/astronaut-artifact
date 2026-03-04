import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Dual-Entanglement Uniform Reversed Cyclic Map feature map.

    This feature map partitions the 80-dimensional input into 8 distinct blocks (layers) of 10 features each. For each layer:
      - Every qubit undergoes two sequential rotations: first an R_Z rotation and then an R_X rotation, with rotation angles determined as
        π multiplied by the normalized feature value corresponding to that qubit.
      - A reversed cyclic entanglement sub-layer is applied by executing CNOT gates from each qubit j to qubit ((j - 1) mod 10).
      - A subsequent entanglement sub-layer further applies CNOT gates connecting each qubit j to its next-nearest neighbor ((j - 2) mod 10).
      - In even-numbered layers (according to 1-indexing), an additional fixed controlled phase shift (CPHASE) gate is applied between qubit 0 and qubit 5
        to probe higher-order dependencies.

    Formula:
         Φ(x) = ∏ₗ₌₁⁸ [ ( ⨂ⱼ₌₁¹⁰ R_Z(π·x_{10(l-1)+j}) R_X(π·x_{10(l-1)+j}) )
                      U_rev
                      U_nn
                      (CPHASE_{{0,5}})^{{δ_even(l)}} ],
    where
         U_rev = ∏ⱼ₌₀⁹ CNOT( j, (j - 1) mod 10 ),
         U_nn  = ∏ⱼ₌₀⁹ CNOT( j, (j - 2) mod 10 ),
         δ_even(l) = 1 if layer l is even (with layers indexed from 1) and 0 otherwise.
    """

    def __init__(self, n_qubits: int, rotation_multiplier: float = np.pi, cphase_angle: float = np.pi/2) -> None:
        """Initialize the Dual-Entanglement Uniform Reversed Cyclic Map feature map.

        Args:
            n_qubits (int): Number of qubits. For 80-dimensional input, n_qubits should evenly divide 80 (e.g., 10).
            rotation_multiplier (float, optional): Scaling factor for rotation angles (multiplied with input features). Defaults to np.pi.
            cphase_angle (float, optional): Fixed phase angle for the additional CPHASE gate in even layers. Defaults to np.pi/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier
        self.cphase_angle: float = cphase_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Entanglement Uniform Reversed Cyclic Map feature map.

        The input, an 80-dimensional array, is divided into 8 layers (blocks) of size n_qubits. For each layer l (1-indexed):
          1. Each qubit j (0-indexed) undergoes a sequential application of R_Z followed by R_X rotations with angles given by
             rotation_multiplier * x[10*(l-1) + j].
          2. A reversed cyclic entanglement is introduced by applying a CNOT from qubit j to qubit ((j - 1) mod n_qubits).
          3. A next-nearest neighbor entanglement is added by applying a CNOT from qubit j to qubit ((j - 2) mod n_qubits).
          4. If the layer number l is even, an additional fixed CPHASE gate is applied between qubit 0 and qubit 5.

        Args:
            x (np.ndarray): Input data array with shape (80,), where each value is normalized to [0, 1].
        """
        
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")

        if 80 % self.n_qubits != 0:
            raise ValueError("The number of features (80) must be an integer multiple of n_qubits.")

        n_layers = 80 // self.n_qubits  # should be 8 layers for 80 features with 10 qubits per layer

        for l in range(n_layers):
            # Apply rotations for each qubit in the current layer
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + j
                angle = self.rotation_multiplier * x[feature_index]
                
                # First apply R_Z followed by R_X on each qubit
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])

            # Apply reversed cyclic entanglement: CNOT from qubit j to qubit ((j - 1) mod n_qubits)
            for j in range(self.n_qubits):
                target = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Apply next-nearest neighbor entanglement: CNOT from qubit j to qubit ((j - 2) mod n_qubits)
            for j in range(self.n_qubits):
                target = (j - 2) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # In even-numbered layers (considering 1-indexing), apply an additional fixed CPHASE gate between qubit 0 and qubit 5
            if (l + 1) % 2 == 0:
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[0, 5])
