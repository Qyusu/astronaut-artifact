import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalLadderFusionFeatureMap(BaseFeatureMap):
    """
    Hierarchical Ladder Fusion Feature Map
    
    This feature map divides an 80-dimensional PCA-reduced input vector into 8 distinct layers, where
    layers 1–4 form Block A and layers 5–8 form Block B. For each layer, the 10 features are encoded
    on 10 qubits. If the layer index is odd, each feature is encoded using an RY rotation with angle
    π * x, and if the layer index is even, an RZ rotation is applied with angle 2π * x. Immediately
    after the rotations in each layer, a linear chain of CNOT gates (from qubit 0 to qubit 9) is applied
    to form a ladder structure capturing local, ordered interactions.
    
    Between Block A and Block B, a cyclic SWAP operation is applied to exchange quantum states
    between specific qubit pairs, effectively fusing the two blocks. Global all‑to‑all ControlledPhaseShift
    (CP) entanglement layers are applied at both the beginning and end of the circuit to homogenize the
    quantum state, thus yielding a non-trainable kernel suitable for QSVM classification under NISQ constraints.
    
    The overall unitary is given by:
    
        U(x) = (∏_{i<j}^{10} CP_{ij}) · [∏_{r=1}^{4} ( (⊗_{i=1}^{10} R_r(θ_{r,i})) · (∏_{i=1}^{9} CNOT_{i,i+1}) )]
               · [∏_{i=1}^{5} SWAP_{2i-1,2i}]
               · [∏_{r=5}^{8} ( (⊗_{i=1}^{10} R_r(θ_{r,i})) · (∏_{i=1}^{9} CNOT_{i,i+1}) )]
               · (∏_{i<j}^{10} CP_{ij})
    
    where for each layer r (1-indexed):
        R_r = RY if r is odd (with θ_{r,i} = π * x_{10*(r-1)+i}),
              R_r = RZ if r is even (with θ_{r,i} = 2π * x_{10*(r-1)+i}).
    
    Note: The input x is expected to have 80 features (8 layers x 10 qubits per layer). The design is
    implemented for a fixed 10-qubit device, although the mapping does not inherently depend on the number
    of qubits.
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """Initialize the Hierarchical Ladder Fusion Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is general, the circuit is executed on 10 qubits.
            cp_phase (float, optional): Phase angle for ControlledPhaseShift gates used in global entanglement. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.cp_phase = cp_phase
        self.n_layers = 8  # Total number of layers (each layer encodes 10 features)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Ladder Fusion Feature Map.

        The input x should be an 80-dimensional array (8 layers * 10 features per layer).

        Circuit structure:
          1. Global CP entanglement layer (all-to-all ControlledPhaseShift) over all qubits.
          2. Block A (layers 1–4): For each layer r in 1 to 4:
                - Apply RY (if r odd) or RZ (if r even) rotations on each qubit using feature x[10*(r-1)+qubit].
                - Apply a linear chain of CNOT gates (from qubit 0 to qubit 9) to establish a ladder structure.
          3. Cyclic SWAP block: Apply SWAP operations on qubit pairs (0,1), (2,3), (4,5), (6,7), (8,9) to fuse the blocks.
          4. Block B (layers 5–8): For each layer r in 5 to 8:
                - Apply rotations analogously as in Block A using features x[10*(r-1)+qubit].
                - Apply a linear chain of CNOT gates (from qubit 0 to qubit 9).
          5. Final global CP entanglement layer (all-to-all ControlledPhaseShift) over all qubits.

        Args:
            x (np.ndarray): Input data of shape (80,).

        Raises:
            ValueError: If the input data is not 80-dimensional.
        """
        expected_dim = self.n_layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Step 1: Initial Global Entanglement (all-to-all CP gates)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

        # Block A: Layers 1 to 4
        for r in range(1, 5):
            start_idx = (r - 1) * self.n_qubits
            # Apply rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feat_val = x[start_idx + qubit]
                if r % 2 == 1:
                    # Odd layer: use RY rotation with angle = π * feature value
                    angle = np.pi * feat_val
                    qml.RY(phi=angle, wires=qubit)
                else:
                    # Even layer: use RZ rotation with angle = 2π * feature value
                    angle = 2 * np.pi * feat_val
                    qml.RZ(phi=angle, wires=qubit)
            
            # Apply a linear chain of CNOT gates to form a ladder structure
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Step 2: Cyclic SWAP operations between blocks
        # Swap qubit pairs: (0,1), (2,3), (4,5), (6,7), (8,9)
        for i in range(5):
            qml.SWAP(wires=[2 * i, 2 * i + 1])
        
        # Block B: Layers 5 to 8
        for r in range(5, 9):
            start_idx = (r - 1) * self.n_qubits
            # Apply rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feat_val = x[start_idx + qubit]
                if r % 2 == 1:
                    # Odd layer: use RY rotation with angle = π * feature value
                    angle = np.pi * feat_val
                    qml.RY(phi=angle, wires=qubit)
                else:
                    # Even layer: use RZ rotation with angle = 2π * feature value
                    angle = 2 * np.pi * feat_val
                    qml.RZ(phi=angle, wires=qubit)
            
            # Apply a linear chain of CNOT gates (ladder structure)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Step 3: Final Global Entanglement (all-to-all CP gates)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
