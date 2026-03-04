import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedCyclicRotationMap(BaseFeatureMap):
    """Permutation Enhanced Cyclic Rotation Map feature map.

    This feature map applies a fixed permutation π to the 80-dimensional PCA input features
to partition them into 8 blocks. For each layer L (L = 0,...,7) and for each block b (b = 0,...,7),
each qubit i (i = 0,..., n_qubits-1) is rotated via an R_z gate with an angle computed as:

        θ = 2π · x[ π((10*b + i + L) mod 80) ]

    After the rotation layer for a given L, a cyclic entanglement is applied using a ring of
    CNOT gates connecting qubit i to qubit (i+1) mod n_qubits. Optionally, a global mixing
    operator (implemented as either a Hadamard layer or a QFT layer) is applied, further enhancing
    global correlations in the circuit.

    Overall, the circuit implements the transformation:

        |Φ(x)⟩ = ∏_(L=0)^7 [ U_mix · (∏_(i=0)^(n_qubits-1) CNOT(i, (i+1) mod n_qubits)) · (⊗_(b=0)^7 ⊗_(i=0)^(n_qubits-1) R_z(2π · x_{π((10b+i+L) mod 80)})) ] |0⟩^(⊗ n_qubits)

    Args:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        use_global_mixing (bool): Flag to apply a global mixing operator after each layer (default True).
        mixing_operator (str): Type of global mixing operator to use ('hadamard' or 'qft', default is 'hadamard').
        permutation (np.ndarray): A 1D array of length 80 representing the fixed permutation to apply to the input.
                                 If None, a default fixed permutation is generated.
    """

    def __init__(self, n_qubits: int = 10, use_global_mixing: bool = True, mixing_operator: str = "hadamard", permutation: np.ndarray = None) -> None:
        """Initialize the Permutation Enhanced Cyclic Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            use_global_mixing (bool): Whether to apply a global mixing operator after each layer (default: True).
            mixing_operator (str): The type of mixing operator ('hadamard' or 'qft', default: 'hadamard').
            permutation (np.ndarray): Optional 1D array with a permutation of indices (length 80). If None, a fixed permutation is generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.use_global_mixing: bool = use_global_mixing
        self.mixing_operator: str = mixing_operator.lower()
        self.n_features: int = 80  # The input feature vector must be of length 80

        # Initialize the permutation. If none is provided, generate a fixed permutation for reproducibility.
        if permutation is None:
            # Set a fixed seed to ensure the permutation is reproducible
            np.random.seed(42)
            self.permutation: np.ndarray = np.random.permutation(self.n_features)
        else:
            permutation = np.array(permutation)
            if permutation.shape[0] != self.n_features:
                raise ValueError(f"Permutation must be of length {self.n_features}.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation Enhanced Cyclic Rotation Map.

        The input x is an 80-dimensional numpy array (with values normalized to [0, 1]).
        For each layer L (0 to 7), the circuit performs the following steps:
          1. For each block b (0 to 7) and each qubit i (0 to n_qubits-1):
             - Compute index = (10 * b + i + L) mod 80.
             - Map this index through the fixed permutation to determine the feature to encode.
             - Apply an R_z rotation on qubit i with angle 2π * x[permuted index].
          2. Apply cyclic entanglement via a ring of CNOT gates connecting qubit i to qubit (i+1) mod n_qubits.
          3. Optionally, apply a global mixing operator (Hadamard or QFT) to blend correlations.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Input data must be of length {self.n_features}, but got {x.shape[0]}.")

        n_layers: int = 8  # There are 8 layers (L = 0, ..., 7)
        n_blocks: int = 8  # The 80 features are partitioned into 8 blocks

        # Loop over each layer
        for L in range(n_layers):
            # Apply R_z rotations for each block and each qubit
            for b in range(n_blocks):
                for i in range(self.n_qubits):
                    # Compute the index based on block, qubit, and layer, then take modulo n_features (80)
                    idx: int = (10 * b + i + L) % self.n_features
                    # Apply the fixed permutation pi
                    permuted_idx: int = int(self.permutation[idx])
                    # Compute the rotation angle
                    angle: float = 2 * np.pi * x[permuted_idx]
                    qml.RZ(phi=angle, wires=[i])

            # Apply cyclic entanglement: ring of CNOT gates connecting qubit i to qubit (i+1) mod n_qubits
            for i in range(self.n_qubits):
                target: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Optionally, apply a global mixing operator to further blend qubit correlations
            if self.use_global_mixing:
                if self.mixing_operator == "hadamard":
                    for wire in range(self.n_qubits):
                        qml.Hadamard(wires=[wire])
                elif self.mixing_operator == "qft":
                    qml.QFT(wires=list(range(self.n_qubits)))
                else:
                    # If an unrecognized mixing operator is specified, no mixing is applied
                    pass
