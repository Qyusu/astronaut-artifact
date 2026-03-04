import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class PCAInformedDualStitchingFeatureMap(BaseFeatureMap):
    """PCA-Informed Dual Stitching Feature Map.

    This feature map first reorders an 80-dimensional PCA-reduced MNIST data vector according to descending
    PCA-explained variance (if a permutation is provided), so that the most informative features are grouped together.
    The reordered vector is then partitioned into eight disjoint blocks (each of 10 features), and each block is
    encoded into a dedicated layer on a 10-qubit circuit.

    In odd-numbered layers (1, 3, 5, 7), every qubit undergoes an Rx(2πx) rotation followed by an Rz(2πx)
    rotation. A ring entanglement is then applied by executing CZ gates between adjacent qubits (with the last
    qubit connected cyclically to the first).

    In even-numbered layers (2, 4, 6, 8), the rotation order is reversed (Rz followed by Rx) and a star
    entanglement pattern is implemented, where a designated central qubit (wire 0) is entangled with all other
    qubits via CZ gates.

    To further foster inter-block correlations, two stitching operators are applied after every layer except the
    final one:
      - S: a CZ gate connecting the last qubit of the current layer (wire n_qubits-1) to the first qubit of the
           next layer (wire 0), and
      - T: a CZ gate connecting a pair of mid-region qubits. In this implementation (for a 10-qubit device),
           T connects wire 4 to wire 5.

    The overall circuit is constructed as:
      |Φ(x)⟩ = U₈ · T₇ · S₇ · U₇ · ... · T₁ · S₁ · U₁ |0⟩^(⊗10),
    where Uₗ encodes the lᵗʰ block of features as described above.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scale: float = 2 * np.pi, permutation: np.ndarray = None) -> None:
        """Initialize the PCA-Informed Dual Stitching Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            scale (float): Scaling factor for rotation angles. Each rotation angle is computed as scale * feature.
                           Default is 2π.
            permutation (np.ndarray): Optional permutation array of length n_layers*n_qubits that reorders the input
                                      vector according to descending PCA-explained variance.
                                      If None, the original ordering is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale
        
        # For disjoint blocks, the expected input dimension is n_layers * n_qubits (80 for default parameters)
        self.expected_dim: int = self.n_layers * self.n_qubits
        
        # Store the permutation if provided. It should be an array of indices of length expected_dim.
        if permutation is not None:
            if len(permutation) != self.expected_dim:
                raise ValueError(f"Permutation length mismatch: expected {self.expected_dim} elements, but got {len(permutation)}.")
        self.permutation = permutation
        
        # Define stitching operator wires:
        # S stitching: connects the last qubit (wire n_qubits - 1) with the first qubit (wire 0).
        self.stitch_S = [self.n_qubits - 1, 0]
        
        # T stitching: connects a pair of mid-region qubits.
        # Here we choose the pair: (n_qubits//2 - 1, n_qubits//2).
        if self.n_qubits < 2:
            raise ValueError("n_qubits must be at least 2 for stitching operations.")
        self.stitch_T = [self.n_qubits // 2 - 1, self.n_qubits // 2]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the PCA-Informed Dual Stitching Feature Map.

        The input vector x (expected shape: (n_layers * n_qubits,)) is first optionally reordered if a permutation
        was provided during initialization. It is then partitioned into disjoint blocks of n_qubits features each.

        For each layer l (1-indexed):
          - If l is odd:
              * Each qubit is rotated with Rx(2πx) then Rz(2πx).
              * Ring entanglement is applied by performing CZ gates between adjacent qubits (in a cyclic manner).
          - If l is even:
              * Each qubit is rotated with Rz(2πx) then Rx(2πx).
              * Star entanglement is applied by entangling the central qubit (wire 0) with all other qubits via CZ gates.

        After each layer except the final one, two stitching operations are applied:
          - S stitching: CZ gate between the last qubit (wire n_qubits - 1) and the first qubit (wire 0), and
          - T stitching: CZ gate connecting a chosen pair of mid-region qubits (wires as defined in self.stitch_T).

        Args:
            x (np.ndarray): Input data array of shape (expected_dim,). For default parameters, shape should be (80,).
        
        Raises:
            ValueError: If the input dimension does not match the expected dimension.
        """
        if x.shape[0] != self.expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.expected_dim} features, but got {x.shape[0]}.")
        
        # Reorder the input vector if a permutation is provided
        if self.permutation is not None:
            x_reordered = x[self.permutation]
        else:
            x_reordered = x
        
        # Loop over each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            
            # Determine if the layer is odd or even (1-indexed)
            if (layer + 1) % 2 == 1:
                # Odd layer: rotation order Rx then Rz
                for qubit in range(self.n_qubits):
                    angle = self.scale * x_reordered[start_idx + qubit]
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                
                # Apply ring entanglement: CZ between each qubit and its neighbor (cyclic)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            else:
                # Even layer: rotation order Rz then Rx
                for qubit in range(self.n_qubits):
                    angle = self.scale * x_reordered[start_idx + qubit]
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
                
                # Apply star entanglement: entangle central qubit (wire 0) with all others
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
            
            # Apply stitching operators after each layer except the last one
            if layer < self.n_layers - 1:
                # Stitching operator S: connects last qubit of current layer with first qubit of next layer
                qml.CZ(wires=self.stitch_S)
                
                # Stitching operator T: connects the chosen mid-region qubit pair across layers
                qml.CZ(wires=self.stitch_T)
