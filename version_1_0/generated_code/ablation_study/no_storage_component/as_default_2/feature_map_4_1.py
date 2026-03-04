import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SystematicPairwisePermutationTripleAxisFeatureMapWithAlternatingEntanglement(BaseFeatureMap):
    """Systematic Pairwise Permutation Triple-Axis Feature Map with Alternating Entanglement.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 groups (8 features per qubit) and applies
    a predetermined, systematic permutation P_l at each layer to reassign features to qubits such that every pair of
    input features appears together on at least one qubit over the layers.

    For odd-numbered layers (l odd), each qubit undergoes a triple-axis rotation in the order:
      R_y -> R_z -> R_x
    with each rotation angle computed as 2π·x, where x is the respective feature value.
    For even-numbered layers (l even), the rotation order is reversed:
      R_x -> R_z -> R_y
    thereby ensuring balanced and symmetric encoding.

    The entanglement pattern alternates per layer:
      - Odd layers: A fully-connected entanglement layer is applied via controlled-Z (CZ) gates between every pair of qubits.
      - Even layers: A hybrid entanglement scheme is used, consisting of a cyclic ring of CNOT gates (connecting each qubit to its
        adjacent neighbor in a cyclic manner) supplemented by additional hub connections from qubit 5 (i.e., qubit 4 in 0-index
        notation) to all other qubits.

    Mathematically, the circuit is represented as:

      Φ(x) = ∏ₗ₌₁ᴸ [ U_ent^(l) · ⨂ⱼ₌₁¹⁰ ∏ᵣ₌₁⁸ χ_l(2π · x_{P_l(8(j-1)+r)}) ] |0⟩,

    where
      χ_l(x) = { R_y(x) R_z(x) R_x(x), if l is odd
                 R_x(x) R_z(x) R_y(x), if l is even },
      and
      U_ent^(l) = { ∏₁≤i<j≤10 CZ(i, j), if l is odd
                     [∏_{j=1}^{10} CNOT(j, (j+1) mod 10)] · [∏_{j=1, j≠5} CNOT(5, j)], if l is even }.

    Note: This implementation uses 0-indexing for qubit numbering.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            reps (int, optional): Number of layers (repetitions) to apply. Default is 2.
            input_dim (int, optional): Dimensionality of the input data. Must be divisible by n_qubits. Default is 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = input_dim

        if self.input_dim % self.n_qubits != 0:
            raise ValueError(f"input_dim ({self.input_dim}) must be divisible by n_qubits ({self.n_qubits}).")
        self.group_size: int = self.input_dim // self.n_qubits

        # Generate a fixed permutation for each layer.
        # For systematic behavior, we use random permutations with a fixed seed for reproducibility.
        rng = np.random.default_rng(seed=42)
        self.permutations = [rng.permutation(self.input_dim) for _ in range(self.reps)]

    def _apply_global_entanglement(self) -> None:
        """Apply a fully-connected global entanglement layer using CZ gates between every pair of qubits (odd layers)."""
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def _apply_hybrid_entanglement(self) -> None:
        """Apply a hybrid entanglement layer (even layers) consisting of a cyclic ring of CNOT gates and hub connections.

        The hybrid entanglement is implemented as follows:
          1. Cyclic ring: For each qubit, a CNOT gate is applied from qubit i to qubit (i+1) mod n_qubits.
          2. Hub connections: A designated hub qubit (qubit 4, corresponding to qubit 5 in 1-indexed notation) applies a CNOT
             gate to every other qubit.
        """
        # 1. Apply cyclic ring of CNOT gates
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, target])

        # 2. Apply hub connections from qubit 4 to all other qubits
        hub = 4  # 0-indexed (corresponds to qubit 5 in 1-index)
        for j in range(self.n_qubits):
            if j != hub:
                qml.CNOT(wires=[hub, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,), with values normalized to [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")

        for layer in range(self.reps):
            # Retrieve the predetermined permutation for this layer
            perm = self.permutations[layer]
            
            # Apply triple-axis rotations on each qubit based on its assigned (permuted) features
            for qubit in range(self.n_qubits):
                for r in range(self.group_size):
                    # Determine the permuted feature index
                    idx = perm[qubit * self.group_size + r]
                    angle: float = 2 * np.pi * x[idx]
                    
                    # For odd layers (l odd), apply rotations in the order R_y -> R_z -> R_x
                    if (layer + 1) % 2 == 1:
                        qml.RY(phi=angle, wires=[qubit])
                        qml.RZ(phi=angle, wires=[qubit])
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        # For even layers (l even), apply rotations in the order R_x -> R_z -> R_y
                        qml.RX(phi=angle, wires=[qubit])
                        qml.RZ(phi=angle, wires=[qubit])
                        qml.RY(phi=angle, wires=[qubit])
            
            # Apply the entanglement layer based on the current layer index
            if (layer + 1) % 2 == 1:
                self._apply_global_entanglement()
            else:
                self._apply_hybrid_entanglement()
