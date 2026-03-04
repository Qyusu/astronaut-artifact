import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedHybridDualAxisFeatureMapWithExtendedConnectivity(BaseFeatureMap):
    """Permutation-Enhanced Hybrid Dual-Axis Feature Map with Extended Connectivity.
    
    This feature map implements a multi-layer encoding strategy where an 80-dimensional PCA-reduced and normalized
    input is split into 10 groups of 8 features each, with each group initially assigned to a specific qubit.
    At each layer, a fixed permutation P_l is applied to reshuffle the feature assignments across qubits,
    enabling different combinations of features to be encoded in each layer.
    
    For odd-numbered layers, every qubit undergoes an R_y rotation followed by an R_z rotation with angles
    set as 2π multiplied by the corresponding (permuted) feature value. For even-numbered layers, the order
    is reversed (R_z followed by R_y). 
    
    After the local rotations in each layer, a hybrid entanglement operation is applied consisting of:
      1. A local ring of CNOT gates connecting adjacent qubits (with periodic boundary conditions)
      2. A hub entanglement stage where a designated hub qubit (qubit 0) connects to all other qubits
      3. Additional fixed long-range CNOTs between selected qubit pairs (specifically, CNOT from qubit 2 to 6
         and CNOT from qubit 4 to 8, which correspond to CNOT(3,7) and CNOT(5,9) in 1-indexed notation)
    
    The overall circuit is constructed as:

      Φ(x) = ∏ₗ₌₁ᴸ [ U_E^(l) · ⨂ⱼ₌₁¹⁰ ∏ᵣ₌₁⁸ χₗ(2π · x_{P_l(8(j-1)+r)}) ] |0⟩,
    where
      χₗ(x) = { R_y(x) R_z(x), if l is odd
                 R_z(x) R_y(x), if l is even }
      and
      U_E^(l) = (∏₍ⱼ₌₁₎¹⁰ CNOT(j, (j mod 10)+1)) · (∏₍ⱼ₌₂₎¹⁰ CNOT(1,j)) · CNOT(3,7) · CNOT(5,9).
    
    Note: In this implementation, 0-indexing is used. Thus, the ring entanglement connects qubit i to (i+1) mod 10,
          the hub is chosen as qubit 0 (corresponding to qubit 1 in 1-indexed notation), and the additional long-range
          CNOTs are applied from qubit 2 to 6 and from qubit 4 to 8.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Permutation-Enhanced Hybrid Dual-Axis Feature Map with Extended Connectivity.
        
        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            reps (int, optional): Number of layers/repetitions. Default is 2.
            input_dim (int, optional): Dimensionality of the input data. Default is 80.
                                        Must be divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = input_dim

        if self.input_dim % self.n_qubits != 0:
            raise ValueError(f"input_dim ({self.input_dim}) must be divisible by n_qubits ({self.n_qubits}).")

        # Number of features per qubit group
        self.group_size: int = self.input_dim // self.n_qubits

        # Generate a fixed permutation for each layer
        # Each permutation is an array of indices of length input_dim which reshuffles the feature assignment
        rng = np.random.default_rng(seed=42)
        self.permutations = [rng.permutation(self.input_dim) for _ in range(self.reps)]

    def _apply_hybrid_entanglement(self) -> None:
        """Apply the hybrid entanglement layer consisting of local, hub, and extra long-range CNOT gates.
        
        The entanglement layer includes:
          1. Local ring entanglement: CNOT gate from qubit i to (i+1) mod n_qubits for all qubits.
          2. Hub entanglement: CNOT gates from hub qubit (qubit 0) to all other qubits.
          3. Additional fixed long-range entanglement: CNOT from qubit 2 to qubit 6 and CNOT from qubit 4 to qubit 8.
        """
        # 1. Local ring entanglement
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # 2. Hub entanglement (using qubit 0 as the hub)
        hub = 0
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[hub, target])

        # 3. Additional fixed long-range entanglement
        # Mapping from 1-indexed: CNOT(3,7) -> 0-indexed: CNOT(2,6)
        qml.CNOT(wires=[2, 6])
        # Mapping from 1-indexed: CNOT(5,9) -> 0-indexed: CNOT(4,8)
        qml.CNOT(wires=[4, 8])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Permutation-Enhanced Hybrid Dual-Axis Feature Map with Extended Connectivity.
        
        The input, an 80-dimensional vector (normalized to [0, 1]), is reshuffled at each layer via a fixed permutation.
        For each qubit, a group of 8 (permuted) features is used to parameterize either an R_y followed by an R_z rotation
        (for odd-numbered layers) or an R_z followed by an R_y rotation (for even-numbered layers).
        After applying the local rotations for the layer, a hybrid entanglement layer is applied comprising a local
        ring, hub connectivity, and extra long-range CNOTs.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). Expected to be normalized in [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")

        # Iterate over the number of layers
        for layer in range(self.reps):
            # Get the fixed permutation for this layer
            perm = self.permutations[layer]
            
            # For each qubit, encode the corresponding group of features as per the permutation
            for qubit in range(self.n_qubits):
                for r in range(self.group_size):
                    # Determine the permuted index for the feature
                    idx = perm[qubit * self.group_size + r]
                    angle: float = 2 * np.pi * x[idx]

                    # For odd-numbered layers (1-indexed), apply R_y then R_z
                    if (layer + 1) % 2 == 1:
                        qml.RY(phi=angle, wires=[qubit])
                        qml.RZ(phi=angle, wires=[qubit])
                    # For even-numbered layers, apply R_z then R_y
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
                        qml.RY(phi=angle, wires=[qubit])
            
            # Apply the hybrid entanglement layer for this layer
            self._apply_hybrid_entanglement()
