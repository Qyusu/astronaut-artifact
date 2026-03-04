import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingRotationEntanglementFeatureMap(BaseFeatureMap):
    """
    Alternating Rotation-Entanglement Feature Map.

    This feature map partitions the 80-dimensional input vector into 8 disjoint groups, each corresponding
    to one reuploading layer. For odd layers (j = 1, 3, 5, 7, using 1-indexing), each qubit is rotated by
      R_y(π * x) followed by R_z((π/2) * x) and then entangled in a local ring configuration, where each qubit
      is connected to its neighbor in a cyclic fashion.
    For even layers (j = 2, 4, 6, 8), the rotation order is reversed: each qubit is rotated by
      R_z((π/2) * x) followed by R_y(π * x), and the layer then implements star entanglement where the
      central hub (qubit 0 in our 0-indexed convention, corresponding to qubit 1 in 1-indexing) is entangled
      with all other qubits.

    The circuit thus realizes the following transformation (with 1-indexed notation):

      |Φ(x)⟩ = ∏_(j=1)^8 [ U_ent^(j) ∏_(i=1)^10 U_rot^(j,i)(x) ] |0⟩^(⊗10)

    where for odd layers (j odd):

      U_rot^(j,i)(x) = R_y(π * x_(10(j-1)+i)) R_z((π/2) * x_(10(j-1)+i))
      U_ent^(j) = ∏_(i=1)^10 CZ(i, (i mod 10)+1)

    and for even layers (j even):

      U_rot^(j,i)(x) = R_z((π/2) * x_(10(j-1)+i)) R_y(π * x_(10(j-1)+i))
      U_ent^(j) = ∏_(i=2)^10 CZ(1, i)

    Note: In the code below, we use 0-indexing, so the star entanglement for even layers uses qubit 0 as the hub
    (corresponding to qubit 1 in 1-indexed notation), entangling it with qubits 1 through 9.
    """
    def __init__(self, n_qubits: int, layers: int = 8) -> None:
        """Initialize the Alternating Rotation-Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this is expected to be 10.
            layers (int, optional): Number of reuploading layers (default is 8).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Alternating Rotation-Entanglement Feature Map.

        The 80-dimensional input vector is divided into 8 groups of 10 features each. For each layer, the
        corresponding 10 features are used to encode the qubits via rotation gates. The rotation order and
        entanglement strategy alternate between layers:
          - For odd layers (0-indexed even layers): Apply R_y then R_z rotations followed by ring entanglement
            (each qubit entangled with its cyclic neighbour).
          - For even layers (0-indexed odd layers): Apply R_z then R_y rotations followed by star entanglement
            (hub qubit 0 entangled with every other qubit).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input feature vector must have {total_features} elements, got {x.shape[0]}")

        # Loop over each reuploading layer
        for layer in range(self.layers):
            # Process rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                if layer % 2 == 0:
                    # Odd layers (j = 1, 3, 5, 7 in 1-indexing):
                    # Apply R_y(π * x) then R_z((π/2) * x)
                    ry_angle = np.pi * x[feature_index]
                    rz_angle = (np.pi / 2) * x[feature_index]
                    qml.RY(phi=ry_angle, wires=[qubit])
                    qml.RZ(phi=rz_angle, wires=[qubit])
                else:
                    # Even layers (j = 2, 4, 6, 8 in 1-indexing):
                    # Apply R_z((π/2) * x) then R_y(π * x)
                    rz_angle = (np.pi / 2) * x[feature_index]
                    ry_angle = np.pi * x[feature_index]
                    qml.RZ(phi=rz_angle, wires=[qubit])
                    qml.RY(phi=ry_angle, wires=[qubit])
            
            # Apply entanglement operations based on layer parity
            if layer % 2 == 0:
                # Odd layers: Ring entanglement
                # Connect each qubit with its neighbor in a cyclic fashion
                for qubit in range(self.n_qubits):
                    target = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, target])
            else:
                # Even layers: Star entanglement
                # Use qubit 0 as the hub (corresponding to qubit 1 in 1-indexing) and entangle with all other qubits
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
