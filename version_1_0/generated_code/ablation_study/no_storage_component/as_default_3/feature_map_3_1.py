import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OverlappingMultiAxisHybridReuploadingFeatureMap(BaseFeatureMap):
    """Overlapping Multi-Axis Hybrid Reuploading Feature Map class.

    This feature map refines layered quantum encoding by using overlapping feature groups in a sliding window
    approach. Instead of dividing the input into disjoint segments, each qubit is assigned an overlapping group
    of features (default: window_size=8 with overlap=2). For each qubit, three fixed rotations (RX, RY, RZ) are applied
    with angles computed as a predetermined linear function of the normalized sum of the features in its group.

    In each layer, after local encoding, an entanglement block is applied, whose structure alternates as follows:
      - For odd-numbered layers: a ring topology of CNOTs is used.
      - For even-numbered layers: a balanced binary tree structure of CNOTs is implemented.
      - Additionally, every third layer is augmented with an all-to-all connectivity pattern via CNOTs.

    The rotation angle for qubit q in layer l along axis α ∈ {x, y, z} is given by:
        θ^(l)_(q,α) = a^(l)_(q,α) * (1/|𝒢̃_q|) * Σ_(i ∈ 𝒢̃_q) x_i,
    where |𝒢̃_q| is the group size (default 8), and a^(l)_(q,α) are fixed, non-trainable coefficients.

    Attributes:
        n_qubits (int): Number of qubits; default is 10.
        layers (int): Number of layers in the feature map.
        window_size (int): Number of features per group (default: 8).
        overlap (int): Number of overlapping features between consecutive groups (default: 2).
        weight_x (np.ndarray): Fixed coefficients for RX rotations with shape (layers, n_qubits).
        weight_y (np.ndarray): Fixed coefficients for RY rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for RZ rotations with shape (layers, n_qubits).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 3, window_size: int = 8, overlap: int = 2,
                 weight_x: np.ndarray = None, weight_y: np.ndarray = None, weight_z: np.ndarray = None) -> None:
        """Initialize the Overlapping Multi-Axis Hybrid Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 3.
            window_size (int, optional): Number of features per overlapping group. Defaults to 8.
            overlap (int, optional): Number of features that overlap between consecutive groups. Defaults to 2.
            weight_x (np.ndarray, optional): Coefficients for RX rotations; shape must be (layers, n_qubits).
                                               Defaults to None (an array of ones is used).
            weight_y (np.ndarray, optional): Coefficients for RY rotations; shape must be (layers, n_qubits).
                                               Defaults to None (an array of ones is used).
            weight_z (np.ndarray, optional): Coefficients for RZ rotations; shape must be (layers, n_qubits).
                                               Defaults to None (an array of ones is used).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.window_size: int = window_size
        self.overlap: int = overlap
        
        # Calculate the step size for the sliding window
        self.step: int = self.window_size - self.overlap
        
        # Verify that the overlapping window configuration fits within the input dimension (80 features)
        # For the highest-indexed qubit (q = n_qubits - 1), the group will span indices [q*step, q*step + window_size).
        if (self.n_qubits - 1) * self.step + self.window_size > 80:
            raise ValueError("The combination of n_qubits, window_size, and overlap does not fit within 80 input features.")
        
        # Set default rotation coefficients if not provided
        if weight_x is None:
            self.weight_x: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_x.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_x must have shape (layers, n_qubits)")
            self.weight_x = weight_x

        if weight_y is None:
            self.weight_y: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_y.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_y must have shape (layers, n_qubits)")
            self.weight_y = weight_y

        if weight_z is None:
            self.weight_z: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_z.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_z must have shape (layers, n_qubits)")
            self.weight_z = weight_z

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Overlapping Multi-Axis Hybrid Reuploading Feature Map.
        
        The circuit is built in layers. In each layer, the following operations are performed:
          1. For each qubit, an overlapping group of features (of size window_size) is extracted using a sliding
             window with step size (window_size - overlap).
          2. Three rotations (RX, RY, RZ) are applied on each qubit with angles computed as:
                 θ^(l)_(q,α) = a^(l)_(q,α) * (1/window_size) * Σ_(i in group) x_i,  α ∈ {x, y, z}.
          3. An entanglement block is applied, selected by the layer number (l+1):
                 - For odd-numbered layers: ring topology of CNOTs.
                 - For even-numbered layers: balanced binary tree of CNOTs.
                 - Additionally, every third layer is augmented with an all-to-all connectivity pattern via CNOTs.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")
        
        # For normalization, use the group size
        normalization: float = 1.0 / self.window_size
        
        # Build the circuit layer by layer
        for layer in range(self.layers):
            # Data encoding using overlapping feature groups
            for qubit in range(self.n_qubits):
                start_index: int = qubit * self.step
                end_index: int = start_index + self.window_size
                # Extract the overlapping group for qubit q
                group = x[start_index:end_index]
                group_sum: float = float(np.sum(group))
                avg_sum: float = group_sum * normalization

                # Compute rotation angles for each axis using fixed coefficients
                theta_x: float = float(self.weight_x[layer, qubit] * avg_sum)
                theta_y: float = float(self.weight_y[layer, qubit] * avg_sum)
                theta_z: float = float(self.weight_z[layer, qubit] * avg_sum)
                
                # Apply rotations: the order follows R_x, then R_y, then R_z
                qml.RX(phi=theta_x, wires=[qubit])
                qml.RY(phi=theta_y, wires=[qubit])
                qml.RZ(phi=theta_z, wires=[qubit])
            
            # Entanglement block: select pattern based on (layer + 1)
            effective_layer: int = layer + 1
            
            if effective_layer % 2 == 1:
                # Odd-numbered layer: ring topology
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:
                # Even-numbered layer: balanced binary tree
                leaves = list(range(self.n_qubits))
                while len(leaves) > 1:
                    new_leaves = []
                    for i in range(0, len(leaves) - 1, 2):
                        control: int = leaves[i]
                        target: int = leaves[i + 1]
                        qml.CNOT(wires=[control, target])
                        new_leaves.append(control)
                    if len(leaves) % 2 == 1:
                        new_leaves.append(leaves[-1])
                    leaves = new_leaves
            
            if effective_layer % 3 == 0:
                # Every third layer: augment with all-to-all connectivity
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
