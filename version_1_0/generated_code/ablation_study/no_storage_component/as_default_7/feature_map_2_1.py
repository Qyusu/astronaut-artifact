import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed


class DynamicBlockEncoderWithDualEntanglementLayers(BaseFeatureMap):
    """Dynamic Block Encoder with Dual Entanglement Layers feature map.

    This feature map dynamically groups an 80-dimensional PCA-reduced input into
    multiple subsets per layer using cyclic permutations. In each layer, every qubit
    is assigned a subset of features. For each feature in the subset, a fixed-angle
    single-qubit rotation is applied on the corresponding qubit using alternating
    RX and RZ gates. The rotation angle is computed as a linear function of the feature
    value scaled by a fixed factor. 

    After the rotations, a local entanglement layer is implemented via a cyclic chain
    of CNOT gates connecting adjacent qubits, capturing short-range correlations.
    This is followed by a global entanglement layer arranged in a star-network
    configuration centered on a designated qubit, which aggregates distant qubit
    information. 

    The overall circuit is given by:
        |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_global^(l) · U_chain^(l) · ∏ᵢ₌₁ᴺ ∏ⱼ∈Gᵢ^(l) R(α₍ᵢⱼ₎ xⱼ) ] |0⟩,
    where N is the number of qubits, Gᵢ^(l) is the feature subset assigned to qubit i in layer l,
    and R denotes an alternating RX/RZ single-qubit rotation.

    Args:
        n_qubits (int): Number of qubits used in the circuit (default is 10). Must evenly divide 80.
        num_layers (int): Number of layers to repeat the encoding and entanglement blocks (default is 2).
        scale (float): Scaling factor used to map the input features to rotation angles (default is π).
        central_qubit (int): Index of the central qubit for the global (star-network) entanglement layer (default is 0).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, central_qubit: int = 0) -> None:
        """Initialize the Dynamic Block Encoder with Dual Entanglement Layers feature map.

        Args:
            n_qubits (int): Number of qubits to be used in the circuit. The input dimension (80)
                            must be divisible by n_qubits.
            num_layers (int): Number of repeated layers in the quantum circuit.
            scale (float): Scaling factor to adjust the rotation angles from feature values.
            central_qubit (int): The qubit index used as the center in the global entanglement (star network).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For DynamicBlockEncoderWithDualEntanglementLayers, 80 must be divisible by n_qubits.")
        self.group_size: int = 80 // self.n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale

        if not (0 <= central_qubit < self.n_qubits):
            raise ValueError("central_qubit must be between 0 and n_qubits - 1.")
        self.central_qubit: int = central_qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic Block Encoder with Dual Entanglement Layers.
        
        The 80-dimensional input is dynamically partitioned into groups per layer using cyclic
        permutations. For each layer l and each qubit i, the assigned group is determined by
        the index (i + l) mod n_qubits. Within each group, for every feature, an alternating rotation
        (RX for even-indexed features, RZ for odd-indexed features) is applied with an angle
        computed as scale * feature_value. 
        
        After the local rotations, a cyclic chain of CNOT gates is applied to establish local
        entanglement among adjacent qubits. Subsequently, a global entanglement layer in a
        star-network configuration (centered on the specified central qubit) is applied to
        aggregate long-range correlations.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Determine the number of features per group
        group_size: int = self.group_size

        # Loop over each layer
        for layer in range(self.num_layers):
            # Dynamic grouping with cyclic permutation for this layer
            for qubit in range(self.n_qubits):
                # Determine the group index by cyclically permuting across layers
                group_index: int = (qubit + layer) % self.n_qubits
                start_idx: int = group_index * group_size
                end_idx: int = start_idx + group_size
                feature_group: np.ndarray = x[start_idx:end_idx]

                # Apply alternating single-qubit rotations on the corresponding qubit
                for idx, feature in enumerate(feature_group):
                    angle: float = self.scale * feature
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Local entanglement layer: cyclic chain of CNOT gates
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # Global entanglement layer: star-network configuration with a central qubit
            for qubit in range(self.n_qubits):
                if qubit != self.central_qubit:
                    qml.CZ(wires=[self.central_qubit, qubit])
