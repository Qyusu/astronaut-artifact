import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed


class InterlacedDistributedEncoderWithGlobalShuffle(BaseFeatureMap):
    """Interlaced Distributed Encoder with Global Shuffle feature map.

    This feature map embeds an 80-dimensional PCA-reduced input into a quantum state using a
    pseudo-random, interlaced assignment of input features across qubits that varies from layer to layer.
    Reproducibility is ensured by using a fixed seed for the pseudo-random partitioning process.

    For each layer, the 80 input features are randomly permuted and then partitioned into groups assigned
    to each qubit (with 80/n_qubits features per qubit). Each qubit computes a rotation angle using a fixed
    linear combination (here, the average) of its assigned features multiplied by a scaling factor. The rotation
    gate applied is chosen in an interlaced fashion (alternating between RX and RZ based on the sum of the
    current layer index and qubit index).

    After the single-qubit rotations, a local entanglement layer is applied via a sequential chain of CNOT gates
    connecting adjacent qubits to capture short-range correlations. This is followed by a global shuffle layer,
    implemented as a star-network entanglement where a designated hub qubit (set by the parameter hub_qubit)
    entangles with all other qubits via controlled-Z (CZ) gates, capturing long-range feature dependencies.

    The overall circuit per layer is given by:
        |Φ(x)⟩ = U_star^(l) · U_chain^(l) · ∏_[i=1]^N R( Σ_(j ∈ S_i^(l)) β_ij x_j ) |0⟩,
    where S_i^(l) is the set of feature indices assigned to qubit i at layer l and β_ij are fixed coefficients (here 1/|S_i^(l)|).

    Args:
        n_qubits (int): Number of qubits used in the circuit (default is 10). Must evenly divide 80.
        num_layers (int): Number of encoding layers (default is 2).
        scale (float): Scaling factor applied to the computed weighted sum of features to obtain the rotation angle (default is π).
        hub_qubit (int): Index of the hub qubit for the global shuffle (star-network) entanglement layer (default is 0).
        seed (int): Seed for the pseudo-random feature grouping to ensure reproducibility (default is 42).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0, seed: int = 42) -> None:
        """Initialize the Interlaced Distributed Encoder with Global Shuffle feature map.

        Args:
            n_qubits (int): Number of qubits to be used. Must evenly divide 80.
            num_layers (int): Number of repeated layers in the circuit.
            scale (float): Scaling factor for mapping the weighted sum of features to a rotation angle.
            hub_qubit (int): The qubit index that acts as the hub in the global shuffle layer.
            seed (int): Seed for the pseudo-random partitioning of input features.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For InterlacedDistributedEncoderWithGlobalShuffle, 80 must be divisible by n_qubits.")
        self.group_size: int = 80 // self.n_qubits

        self.num_layers: int = num_layers
        self.scale: float = scale

        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits - 1.")
        self.hub_qubit: int = hub_qubit

        # Initialize the random generator with the fixed seed for reproducibility
        rng = np.random.RandomState(seed)
        # Precompute and store the pseudo-random feature assignments for each layer
        self.layer_feature_indices = []
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)  # Random permutation of feature indices [0, 79]
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interlaced Distributed Encoder with Global Shuffle.

        The 80-dimensional input vector is partitioned for each layer using a pseudo-random permutation
        (precomputed in __init__). For each qubit, the assigned group of features is used to compute a
        rotation angle (via a fixed linear combination, here the average) which is then applied using either
        an RX or RZ gate in an interlaced manner determined by the sum of the current layer and qubit index.

        After local rotations, a sequential chain of CNOT gates is applied to capture local correlations,
        followed by a global shuffle layer where a designated hub qubit entangles with all other qubits via CZ gates.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Loop over each layer
        for layer in range(self.num_layers):
            # Retrieve the pseudo-random permutation for the current layer
            permutation = self.layer_feature_indices[layer]

            # Apply single-qubit rotations based on the interlaced, distributed feature assignments
            for qubit in range(self.n_qubits):
                # Determine the indices for the features assigned to this qubit in the current layer
                start_idx = qubit * self.group_size
                end_idx = start_idx + self.group_size
                feature_indices = permutation[start_idx:end_idx]

                # Compute the weighted sum using fixed coefficients (here, the average of the selected features)
                weighted_sum = np.mean(x[feature_indices])
                angle = self.scale * weighted_sum

                # Choose the rotation gate in an interlaced manner: alternate based on (layer + qubit) parity
                if (layer + qubit) % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])

            # Local entanglement layer: sequential chain of CNOT gates connecting adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

            # Global shuffle layer: star-network entanglement with the designated hub qubit
            for qubit in range(self.n_qubits):
                if qubit != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, qubit])
