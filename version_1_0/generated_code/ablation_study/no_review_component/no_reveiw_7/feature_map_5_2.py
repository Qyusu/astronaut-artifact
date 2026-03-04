import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedSingleCycleMultiAxisEmbeddingFeatureMap(BaseFeatureMap):
    """
    Simplified Single-Cycle Multi-Axis Embedding with Optimized Entanglement

    This feature map encodes an 80-dimensional input (assumed normalized in [0, 1]) into a 10-qubit circuit using
    three fixed linear projections that map the input to rotation angles for R_z, R_y, and R_x gates. The circuit
    applies a Hadamard layer to generate a uniform superposition, then performs the following steps:
      1. R_z rotations with angles computed via the first fixed projection (F1), followed by a CNOT ladder entanglement (U_{CZ}^{(1)}).
      2. R_y rotations with angles computed via the second fixed projection (F2), interleaved with a butterfly-style CZ entanglement layer (U_{CZ}^{(2)}).
      3. R_x rotations with angles computed via the third fixed projection (F3), followed by a final global CZ entanglement layer (U_{CZ}^{(3)}).

    The overall operation can be expressed as:
      Φ(x) = U_{CZ}^{(3)} ( ⊗_{j=1}^{10} R_x(2π * (F^{(3)}_j · x))  • U_{CZ}^{(2)} [ ⊗_{j=1}^{10} R_y(2π * (F^{(2)}_j · x))  • U_{CZ}^{(1)} ( ⊗_{j=1}^{10} R_z(2π * (F^{(1)}_j · x)) H^{⊗10} ) ] )

    where F^{(1)}, F^{(2)}, and F^{(3)} are fixed 10×80 projection matrices.
    """
    
    def __init__(self, n_qubits: int, projection_seed: int = 123) -> None:
        """Initialize the Simplified Single-Cycle Multi-Axis Embedding feature map.
        
        Args:
            n_qubits (int): Number of qubits. This feature map is designed for 10 qubits.
            projection_seed (int, optional): Seed for generating fixed projection matrices. Defaults to 123.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        if self.n_qubits != 10:
            raise ValueError("SimplifiedSingleCycleMultiAxisEmbeddingFeatureMap is designed for 10 qubits.")
        
        # The input dimension is fixed to 80 (e.g., after PCA reduction)
        self.input_dim: int = 80
        
        # Initialize fixed projection matrices for generating rotation angles
        # F1 for R_z, F2 for R_y, and F3 for R_x rotations
        rng = np.random.default_rng(projection_seed)
        self.F1 = rng.uniform(-1, 1, size=(self.n_qubits, self.input_dim))
        self.F2 = rng.uniform(-1, 1, size=(self.n_qubits, self.input_dim))
        self.F3 = rng.uniform(-1, 1, size=(self.n_qubits, self.input_dim))
        
        # Define the entanglement patterns
        # U_{CZ}^{(1)}: CNOT ladder entanglement
        self.cnot_ladder = [(i, i + 1) for i in range(self.n_qubits - 1)]
        
        # U_{CZ}^{(2)}: Optimized butterfly-style CZ entanglement
        self.butterfly_cz = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        
        # U_{CZ}^{(3)}: Concluding global CZ entanglement
        self.global_cz = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The circuit proceeds with the following steps:
          1. Apply Hadamard gates on each qubit to generate a uniform superposition.
          2. Compute R_z rotation angles using the fixed projection F1 and apply R_z rotations.
          3. Use a CNOT ladder (U_{CZ}^{(1)}) to entangle adjacent qubits.
          4. Compute R_y rotation angles using the fixed projection F2 and apply R_y rotations.
          5. Apply a butterfly-style CZ entanglement layer (U_{CZ}^{(2)}).
          6. Compute R_x rotation angles using the fixed projection F3 and apply R_x rotations.
          7. Apply a global CZ entanglement layer (U_{CZ}^{(3)}) to finalize the encoding.
        
        Args:
            x (np.ndarray): Input feature vector with 80 features (shape: (80,)).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features (shape: (80,)), but got {x.shape[0]}.")
        
        # Step 1: Apply Hadamard gates to all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply R_z rotations with angles computed from F1
        for j in range(self.n_qubits):
            angle = 2 * np.pi * np.dot(self.F1[j], x)
            qml.RZ(phi=angle, wires=[j])
        
        # Step 3: Apply a CNOT ladder for local entanglement (U_{CZ}^{(1)})
        for ctrl, target in self.cnot_ladder:
            qml.CNOT(wires=[ctrl, target])
        
        # Step 4: Apply R_y rotations with angles computed from F2
        for j in range(self.n_qubits):
            angle = 2 * np.pi * np.dot(self.F2[j], x)
            qml.RY(phi=angle, wires=[j])
        
        # Step 5: Apply butterfly-style CZ entanglement (U_{CZ}^{(2)})
        for a, b in self.butterfly_cz:
            qml.CZ(wires=[a, b])
        
        # Step 6: Apply R_x rotations with angles computed from F3
        for j in range(self.n_qubits):
            angle = 2 * np.pi * np.dot(self.F3[j], x)
            qml.RX(phi=angle, wires=[j])
        
        # Step 7: Apply final global CZ entanglement (U_{CZ}^{(3)})
        for a, b in self.global_cz:
            qml.CZ(wires=[a, b])
