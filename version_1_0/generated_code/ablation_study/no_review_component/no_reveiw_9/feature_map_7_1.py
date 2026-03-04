import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Multi-Scale Quad-Split Reuploading with Integrated Adaptive Ladder and Cyclic Entanglement Feature Map.

    This feature map takes an 80-dimensional PCA-reduced input vector and assigns it to 10 qubits using non-overlapping blocks of 8 features.
    Each block is further divided into 4 sub-blocks (of 2 features each) to compute local rotation angles using fixed linear combinations:
      θ_{i,1} = dot(a^(1), x[8*i : 8*i+2])
      θ_{i,2} = dot(a^(2), x[8*i+2 : 8*i+4])
      θ_{i,3} = dot(a^(3), x[8*i+4 : 8*i+6])
      θ_{i,4} = dot(a^(4), x[8*i+6 : 8*i+8])
    In parallel, a global rotation angle is computed for each qubit as:
      φ_i = dot(W_global[i], x)
    with an optional fixed scaling factor β applied to φ_i in the final rotation.

    Each qubit then undergoes a sequence of rotations:
      R_y(θ_{i,1}) → R_z(θ_{i,2}) → R_y(θ_{i,3}) → R_z(θ_{i,4}) → R_y(β · φ_i).

    After the local rotations, entanglement is introduced via two layers:
      - Ladder entanglement: Implemented with CNOT gates between adjacent qubits (i and (i+1) mod n_qubits).
      - Cyclic entanglement: Implemented with CZ gates between qubits i and (i+5) mod n_qubits.

    This entire sequence may be repeated L times (controlled by the 'reps' parameter) to reupload and integrate multi-scale feature interactions.
    It is advisable to normalize the input data in advance to keep rotation angles within an effective operating range.
    """

    def __init__(self,
                 n_qubits: int,
                 reps: int = 1,
                 a1_coeffs: np.ndarray = None,
                 a2_coeffs: np.ndarray = None,
                 a3_coeffs: np.ndarray = None,
                 a4_coeffs: np.ndarray = None,
                 W_global: np.ndarray = None,
                 beta: float = 1.0) -> None:
        """
        Initialize the Multi-Scale Quad-Split feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            reps (int, optional): Number of layers (repetitions) for the reuploading structure. Defaults to 1.
            a1_coeffs (np.ndarray, optional): Coefficients for computing θ_{i,1} from the first 2 features of each block. Defaults to ones of length 2.
            a2_coeffs (np.ndarray, optional): Coefficients for computing θ_{i,2} from features 3-4 of each block. Defaults to ones of length 2.
            a3_coeffs (np.ndarray, optional): Coefficients for computing θ_{i,3} from features 5-6 of each block. Defaults to ones of length 2.
            a4_coeffs (np.ndarray, optional): Coefficients for computing θ_{i,4} from features 7-8 of each block. Defaults to ones of length 2.
            W_global (np.ndarray, optional): Global weight matrix for computing φ_i from the full input vector. Should have shape (n_qubits, n_qubits*8).
                                             Defaults to ones.
            beta (float, optional): Scaling factor applied to the global rotation angle φ_i. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        
        # For an 80-dimensional input with 10 qubits, each qubit gets a block of 8 features
        self.input_dim: int = self.n_qubits * 8

        # Set default coefficients for the four local rotation angles if not provided
        if a1_coeffs is None:
            self.a1_coeffs: np.ndarray = np.ones(2)
        else:
            if a1_coeffs.shape[0] != 2:
                raise ValueError("a1_coeffs must be a 1D array of length 2.")
            self.a1_coeffs = a1_coeffs

        if a2_coeffs is None:
            self.a2_coeffs: np.ndarray = np.ones(2)
        else:
            if a2_coeffs.shape[0] != 2:
                raise ValueError("a2_coeffs must be a 1D array of length 2.")
            self.a2_coeffs = a2_coeffs

        if a3_coeffs is None:
            self.a3_coeffs: np.ndarray = np.ones(2)
        else:
            if a3_coeffs.shape[0] != 2:
                raise ValueError("a3_coeffs must be a 1D array of length 2.")
            self.a3_coeffs = a3_coeffs

        if a4_coeffs is None:
            self.a4_coeffs: np.ndarray = np.ones(2)
        else:
            if a4_coeffs.shape[0] != 2:
                raise ValueError("a4_coeffs must be a 1D array of length 2.")
            self.a4_coeffs = a4_coeffs

        # Set default global weight matrix if not provided
        # Expected shape: (n_qubits, input_dim)
        if W_global is None:
            self.W_global: np.ndarray = np.ones((self.n_qubits, self.input_dim))
        else:
            if W_global.shape != (self.n_qubits, self.input_dim):
                raise ValueError(f"W_global must have shape ({self.n_qubits}, {self.input_dim}).")
            self.W_global = W_global

        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Multi-Scale Quad-Split Reuploading with Integrated Adaptive Ladder and Cyclic Entanglement feature map.

        For each layer (out of reps):
          1. For each qubit i:
             a. Extract 8 features corresponding to qubit i from the input vector.
             b. Split these 8 features into 4 sub-blocks (each of 2 features) and compute local rotation angles:
                  θ_{i,1} = dot(a1_coeffs, block[0:2])
                  θ_{i,2} = dot(a2_coeffs, block[2:4])
                  θ_{i,3} = dot(a3_coeffs, block[4:6])
                  θ_{i,4} = dot(a4_coeffs, block[6:8])
             c. Compute the global rotation angle:
                  φ_i = dot(W_global[i], x)
                and apply scaling β to obtain β·φ_i.
             d. Apply the rotation sequence on qubit i:
                  R_y(θ_{i,1}) → R_z(θ_{i,2}) → R_y(θ_{i,3}) → R_z(θ_{i,4}) → R_y(β·φ_i)
          2. Apply ladder entanglement: For each qubit i, apply a CNOT gate between qubit i and qubit (i+1) mod n_qubits.
          3. Apply cyclic entanglement: For each qubit i, apply a CZ gate between qubit i and qubit (i+5) mod n_qubits.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits*8,). For n_qubits=10, this is an 80-dimensional vector.
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")

        # Iterate over the number of layers (repetitions) to reupload the features
        for layer in range(self.reps):
            # Apply local rotations for each qubit
            for i in range(self.n_qubits):
                block_start = i * 8
                block_end = block_start + 8
                block = x[block_start:block_end]

                # Split block into 4 sub-blocks of 2 features each
                subblock1 = block[0:2]  # for θ_{i,1}
                subblock2 = block[2:4]  # for θ_{i,2}
                subblock3 = block[4:6]  # for θ_{i,3}
                subblock4 = block[6:8]  # for θ_{i,4}

                # Compute local rotation angles
                theta1 = float(np.dot(self.a1_coeffs, subblock1))
                theta2 = float(np.dot(self.a2_coeffs, subblock2))
                theta3 = float(np.dot(self.a3_coeffs, subblock3))
                theta4 = float(np.dot(self.a4_coeffs, subblock4))

                # Compute the global rotation angle for qubit i
                phi = float(np.dot(self.W_global[i], x))
                global_rotation = self.beta * phi

                # Apply the sequence of rotations on qubit i
                qml.RY(phi=theta1, wires=[i])
                qml.RZ(phi=theta2, wires=[i])
                qml.RY(phi=theta3, wires=[i])
                qml.RZ(phi=theta4, wires=[i])
                qml.RY(phi=global_rotation, wires=[i])
            
            # Apply ladder entanglement: CNOT between adjacent qubits (with periodic boundary conditions)
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # Apply cyclic entanglement: CZ between qubit i and qubit (i+5) mod n_qubits
            for i in range(self.n_qubits):
                target = (i + 5) % self.n_qubits
                qml.CZ(wires=[i, target])
