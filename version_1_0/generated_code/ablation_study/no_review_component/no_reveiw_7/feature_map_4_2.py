import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class IterativeMultiAxisPhaseEmbeddingFeatureMap(BaseFeatureMap):
    """
    Iterative Multi-Axis Phase Embedding with Repeated Entanglement Feature Map.

    This quantum feature map encodes an 80-dimensional input into a 10-qubit circuit. It begins by applying
    a Hadamard layer to all qubits to create a uniform superposition. Then, for two successive cycles, it performs a sequence
    of three projections followed by dedicated CZ entanglement layers:
      1. A fixed 10x80 projection computes rotation angles for Rz gates, followed by a CZ entanglement layer.
      2. A second fixed projection computes angles for Rx rotations, followed by a different CZ entanglement layer.
      3. A third projection computes angles for Ry rotations, followed by a third CZ entanglement layer.
    Each projection computes, for every qubit j, an angle given by:
            angle = 2π * (1/γ) * Σ_{i=1}^{80} F_{ji} * x_i
    where the F matrices and γ constants are fixed and non-trainable. 

    After completing both cycles, a final global entanglement layer (using a hardware-aware CZ connectivity pattern)
    is applied to aggregate the phase information across qubits.

    The overall circuit is defined as:
      Φ(x) = U_final ∏_{t=1}^{2} [ E_CZ^(3,t) · ( ⊗_{j=1}^{10} R_y(2π * (1/γ_{3,t}) Σ_{i=1}^{80} F^{(3,t)}_{ji} x_i) ) · E_CZ^(2,t) · ( ⊗_{j=1}^{10} R_x(2π * (1/γ_{2,t}) Σ_{i=1}^{80} F^{(2,t)}_{ji} x_i) ) · E_CZ^(1,t) · ( ⊗_{j=1}^{10} R_z(2π * (1/γ_{1,t}) Σ_{i=1}^{80} F^{(1,t)}_{ji} x_i) ) ] H^{⊗10} |0⟩^⊗10

    Note:
      - This feature map is designed for a 10-qubit simulator with 80 input features.
      - All matrices and normalization constants are fixed (non-trainable) hyperparameters.
    """
    
    def __init__(self, n_qubits: int, projection_seed: int = 42,
                 gamma_z: list = None, gamma_x: list = None, gamma_y: list = None) -> None:
        """Initialize the Iterative Multi-Axis Phase Embedding feature map.
        
        Args:
            n_qubits (int): Number of qubits. This feature map is designed for 10 qubits.
            projection_seed (int, optional): Seed for reproducible projection matrices. Defaults to 42.
            gamma_z (list, optional): Normalization constants for the Rz projections for each cycle. Defaults to [1.0, 1.0].
            gamma_x (list, optional): Normalization constants for the Rx projections for each cycle. Defaults to [1.0, 1.0].
            gamma_y (list, optional): Normalization constants for the Ry projections for each cycle. Defaults to [1.0, 1.0].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # This feature map is designed for 10 qubits and 80 input features.
        if self.n_qubits != 10:
            raise ValueError("IterativeMultiAxisPhaseEmbeddingFeatureMap is designed for 10 qubits.")
        
        self.input_dim: int = 80
        self.cycles: int = 2  # number of iterative cycles
        
        # Set normalization constants for each projection axis per cycle
        self.gamma_z = gamma_z if gamma_z is not None else [1.0, 1.0]
        self.gamma_x = gamma_x if gamma_x is not None else [1.0, 1.0]
        self.gamma_y = gamma_y if gamma_y is not None else [1.0, 1.0]
        
        if not (len(self.gamma_z) == len(self.gamma_x) == len(self.gamma_y) == self.cycles):
            raise ValueError("Normalization constant lists must have length equal to the number of cycles (2).")
        
        # Generate fixed projection matrices for each projection axis and each cycle.
        # Each projection matrix is of shape (n_qubits, input_dim) i.e., (10, 80).
        rng = np.random.default_rng(projection_seed)
        self.F_z = [rng.uniform(-1, 1, size=(self.n_qubits, self.input_dim)) for _ in range(self.cycles)]
        self.F_x = [rng.uniform(-1, 1, size=(self.n_qubits, self.input_dim)) for _ in range(self.cycles)]
        self.F_y = [rng.uniform(-1, 1, size=(self.n_qubits, self.input_dim)) for _ in range(self.cycles)]
        
        # Define CZ entanglement patterns for each projection layer within a cycle
        # First entanglement layer after Rz projections
        self.cz_layer1 = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
        
        # Second entanglement layer after Rx projections
        self.cz_layer2 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        
        # Third entanglement layer after Ry projections
        self.cz_layer3 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)]
        
        # Final global entanglement layer with a hardware-aware connectivity pattern
        self.final_cz = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The circuit proceeds as follows:
          1. Apply a Hadamard gate on all qubits to create a uniform superposition.
          2. For each of the 2 cycles:
             a. Compute rotation angles for Rz gates using a fixed 10x80 projection matrix and apply Rz rotations on each qubit.
             b. Apply a CZ entanglement layer (first CZ pattern).
             c. Compute rotation angles for Rx gates using a second fixed projection and apply Rx rotations.
             d. Apply a second CZ entanglement layer (second CZ pattern).
             e. Compute rotation angles for Ry gates using a third fixed projection and apply Ry rotations.
             f. Apply a third CZ entanglement layer (third CZ pattern).
          3. Finally, apply a global entanglement layer using a hardware-aware CZ connectivity pattern.
        
        Args:
            x (np.ndarray): Input data vector with 80 features (shape: (80,)).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features (shape: (80,)), but got {x.shape[0]}.")
        
        # Step 1: Apply Hadamard gate on all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Repeat the sequence for the defined number of cycles
        for t in range(self.cycles):
            # --- First Projection: Rz rotations ---
            for qubit in range(self.n_qubits):
                # Compute the projected value for Rz rotation
                proj_value = np.dot(self.F_z[t][qubit], x)
                angle = (2 * np.pi / self.gamma_z[t]) * proj_value
                qml.RZ(phi=angle, wires=[qubit])
            
            # Apply first entanglement layer with CZ gates
            for pair in self.cz_layer1:
                qml.CZ(wires=list(pair))
            
            # --- Second Projection: Rx rotations ---
            for qubit in range(self.n_qubits):
                proj_value = np.dot(self.F_x[t][qubit], x)
                angle = (2 * np.pi / self.gamma_x[t]) * proj_value
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply second entanglement layer with CZ gates
            for pair in self.cz_layer2:
                qml.CZ(wires=list(pair))
            
            # --- Third Projection: Ry rotations ---
            for qubit in range(self.n_qubits):
                proj_value = np.dot(self.F_y[t][qubit], x)
                angle = (2 * np.pi / self.gamma_y[t]) * proj_value
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply third entanglement layer with CZ gates
            for pair in self.cz_layer3:
                qml.CZ(wires=list(pair))
        
        # Step 3: Apply final global entanglement layer
        for pair in self.final_cz:
            qml.CZ(wires=list(pair))
