import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GroupedHybridQubitSpecificScalingFeatureMap(BaseFeatureMap):
    """
    Grouped Hybrid Qubit-Specific Scaling with Layer-Dependent Rotation and Consolidated Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input into 8 layers using a round-robin assignment. For each layer l (0,...,7),
    the feature x[8*j + l] is encoded on qubit j (j = 0,...,9) using a unique scaling factor s[l][j] that modulates the rotation angles.
    The rotation order for each layer is determined by offline sensitivity metrics and can be either R_Z followed by R_X or vice versa.

    After the qubit-specific rotations in each layer, three groups of entangling operations are applied in sequence:
      1. A circular (nearest-neighbor) entangler: CNOT from qubit j to (j+1) mod n_qubits.
      2. A star-pattern entangler: CNOT from a central hub (default qubit 0) to every other qubit.
      3. A consolidated offset entangler: parallelized CNOT operations with offsets of 5, 3, 7, and 9.

    Overall, the circuit for each layer l is given by:
        [ (tensor product over j of R_{alpha(l)} and R_{beta(l)} with angles = s[l][j] * π * x[8*j+l] ) 
          followed by the grouped entangling operations ].
    The complete feature map is the sequential composition (product) of the 8 layers.
    """
    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, scaling_factors: list = None, rotation_orders: list = None) -> None:
        """
        Initialize the Grouped Hybrid Qubit-Specific Scaling feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit (e.g., 10).
            n_layers (int, optional): Number of layers to partition the input. For an 80-dimensional input, n_layers should be 8.
            hub (int, optional): The hub qubit used in the star-pattern entanglement. Default is 0.
            scaling_factors (list, optional): A 2D list of scaling factors with shape (n_layers, n_qubits),
                                              where scaling_factors[l][j] is the scaling factor for qubit j in layer l.
                                              If None, a default scaling factor of 1.0 is used for all qubits and layers.
            rotation_orders (list, optional): A list of length n_layers where each element is a tuple
                                               (first_rotation, second_rotation) denoting the order of rotations.
                                               Allowed values for each rotation are 'RZ' and 'RX'.
                                               If None, the default order ('RZ', 'RX') is applied for every layer.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.hub = hub

        # Initialize scaling factors
        if scaling_factors is None:
            # Default: use a scaling factor of 1.0 for each qubit in each layer
            self.scaling_factors = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Expected scaling_factors to have {n_layers} layers, got {len(scaling_factors)}")
            for l in range(n_layers):
                if len(scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Expected scaling_factors[{l}] to have {n_qubits} elements, got {len(scaling_factors[l])}")
            self.scaling_factors = scaling_factors

        # Initialize rotation orders
        if rotation_orders is None:
            # Default: each layer uses RZ followed by RX
            self.rotation_orders = [("RZ", "RX") for _ in range(n_layers)]
        else:
            if len(rotation_orders) != n_layers:
                raise ValueError(f"Expected rotation_orders to have {n_layers} elements, got {len(rotation_orders)}")
            for l, order in enumerate(rotation_orders):
                if not (isinstance(order, (list, tuple)) and len(order) == 2):
                    raise ValueError(f"Rotation order for layer {l} must be a tuple/list of two elements.")
                if order[0] not in ["RZ", "RX"] or order[1] not in ["RZ", "RX"]:
                    raise ValueError(f"Invalid rotation order {order} for layer {l}. Only 'RZ' and 'RX' are allowed.")
            self.rotation_orders = rotation_orders

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The 80-dimensional input is partitioned into layers using a round-robin assignment such that for layer l and qubit j,
        the feature x[8*j+l] is encoded using two rotations. The rotation angles for qubit j in layer l are computed as:
            angle = scaling_factors[l][j] * π * x[8*j+l]
        The order of the rotations (either RZ then RX or RX then RZ) is determined by the layer-specific rotation order.

        After the rotations, the entanglement operations are applied in three grouped blocks:
            1. Circular entangler: for each qubit j, apply CNOT from qubit j to (j+1) mod n_qubits.
            2. Star-pattern entangler: apply CNOT from the hub qubit to every other qubit.
            3. Consolidated offset entangler: for offsets in {5, 3, 7, 9}, apply CNOT from qubit j to (j+offset) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (n_qubits * n_layers,), e.g., 80 for 10 qubits and 8 layers.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected dimension {expected_dim}.")

        for l in range(self.n_layers):
            # Apply qubit-specific rotations for layer l
            for j in range(self.n_qubits):
                feature_index = j * self.n_layers + l  # Round-robin assignment: x[8*j+l]
                angle = self.scaling_factors[l][j] * np.pi * x[feature_index]
                rot_order = self.rotation_orders[l]
                
                # Apply the first rotation based on the order
                if rot_order[0] == "RZ":
                    qml.RZ(phi=angle, wires=[j])
                elif rot_order[0] == "RX":
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rot_order[0]} in layer {l}.")

                # Apply the second rotation based on the order
                if rot_order[1] == "RZ":
                    qml.RZ(phi=angle, wires=[j])
                elif rot_order[1] == "RX":
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rot_order[1]} in layer {l}.")
            
            # Grouped Entanglement Stage
            # Block 1: Circular entangler (nearest-neighbor connectivity)
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # Block 2: Star-pattern entangler (hub-based global connectivity)
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])
            
            # Block 3: Consolidated offset entangler with offsets 5, 3, 7, and 9
            for offset in [5, 3, 7, 9]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
