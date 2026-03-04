import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveHierarchicalLadderFusionFeatureMapV2(BaseFeatureMap):
    """
    Adaptive Hierarchical Ladder Fusion Feature Map V2

    This feature map divides 80 PCA features into 8 layers implemented on a 10-qubit circuit,
    arranged into 4 super-blocks (each containing 2 consecutive layers). In each layer, if the
    layer index is odd, every qubit undergoes an RY rotation with an angle equal to π times its
    corresponding feature; if the layer is even, an RZ rotation with an angle equal to 2π times the
    corresponding feature is applied. Immediately after these rotations, a sequential CNOT ladder
    (from qubit 0 to qubit 9) is executed to capture local correlations.

    At the conclusion of each super-block, a global entanglement layer using all-to-all ControlledPhaseShift
    (CP) gates is applied. For super-blocks 1, 2, and 3, this is immediately followed by a cyclic SWAP
    sequence that permutes the qubit states, enhancing global mixing. For the 4th super-block, the SWAP
    operation acts as an identity. Additionally, a global CP entanglement layer is applied at the very
    beginning of the circuit to homogenize the quantum register.
    
    The overall unitary is:

      U(x) = (∏_{i<j}^{10} CP_{ij}) · ∏_{b=1}^{4} { [ ∏_{l=2b-1}^{2b} ( ⊗_{i=1}^{10} R_l(θ_{l,i}) · ∏_{i=1}^{9} CNOT_{i,i+1} ) ] · (∏_{i<j}^{10} CP_{ij}) · SWAP_b }

    where

      R_l = { RY,   if l is odd with θ_{l,i} = π · x_{10(l-1)+i} 
              RZ,   if l is even with θ_{l,i} = 2π · x_{10(l-1)+i} }

    Note:
      - Input x must be an 80-dimensional NumPy array.
      - Although the design does not strictly depend on the number of qubits, it is executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """
        Initialize the Adaptive Hierarchical Ladder Fusion Feature Map V2.

        Args:
            n_qubits (int): Number of qubits. The circuit is designed for a 10-qubit simulator.
            cp_phase (float, optional): The phase angle for ControlledPhaseShift gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = 8          # 8 layers (each layer uses 10 features, total 80 features)
        self.n_superblocks: int = 4       # 4 super-blocks, each with 2 consecutive layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Adaptive Hierarchical Ladder Fusion Feature Map V2.

        The circuit applies an initial global CP entanglement layer over all qubits, followed by 4 super-blocks.
        Each super-block consists of two layers. In each layer, qubits are rotated based on the input features:
          - If the layer index is odd: apply RY rotation with angle = π * (feature value).
          - If the layer index is even: apply RZ rotation with angle = 2π * (feature value).
        After the rotations in a layer, a sequential CNOT ladder (connecting qubits 0→1, 1→2, …, 8→9) is applied.
        At the end of each super-block, a global CP entanglement layer is enacted.
        For super-blocks 1, 2, and 3, a cyclic SWAP sequence (via adjacent SWAP gates) is executed to cyclically permute
        the qubit states; for super-block 4, the SWAP operation acts as the identity.

        Args:
            x (np.ndarray): Input data vector with shape (80,).

        Raises:
            ValueError: If the input data is not 80-dimensional.
        """
        expected_dim: int = self.n_layers * 10  # 8 layers * 10 qubits = 80 features
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")
        
        # Apply initial global CP entanglement over all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
        
        # Loop over each super-block (4 in total)
        for b in range(1, self.n_superblocks + 1):
            # Each super-block contains two layers: l = 2b-1 (odd) and l = 2b (even)
            for l in [2 * b - 1, 2 * b]:
                # For each qubit in the current layer, apply the corresponding rotation
                # Feature index for qubit i in layer l: 10*(l-1) + i, for i = 0,...,9
                for qubit in range(self.n_qubits):
                    feature_index: int = 10 * (l - 1) + qubit
                    feat_val: float = x[feature_index]
                    if l % 2 == 1:
                        # Odd layer: apply RY rotation with angle = π * (feature value)
                        angle: float = np.pi * feat_val
                        qml.RY(phi=angle, wires=[qubit])
                    else:
                        # Even layer: apply RZ rotation with angle = 2π * (feature value)
                        angle: float = 2 * np.pi * feat_val
                        qml.RZ(phi=angle, wires=[qubit])
                
                # After the rotations for this layer, apply a sequential CNOT ladder
                # Connecting qubit 0->1, 1->2, ..., 8->9
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
            
            # At the end of the super-block, apply a global CP entanglement layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
            
            # Apply a cyclic SWAP sequence for super-blocks 1, 2, and 3
            # For super-block 4, the SWAP acts as the identity (i.e., no operation)
            if b < self.n_superblocks:
                # Sequential adjacent SWAPs to perform a cyclic permutation
                for i in range(self.n_qubits - 1):
                    qml.SWAP(wires=[i, i + 1])
