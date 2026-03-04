import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Entanglement with Overlapping Windows Encoding feature map.

    This feature map encodes an 80-dimensional input vector onto 10 qubits using overlapping windows.
    For each qubit q (indexed from 0 to 9), the primary features are taken from indices 8*q to 8*q+7, and the window is
    augmented with 2 additional features from the subsequent group. For qubits where the subsequent group exceeds
    the input range, modular arithmetic (wrap-around) is used. In total, each qubit is encoded with 10 features.

    On each qubit, a predetermined sequence of alternating R_y and R_z rotations is applied. For the j-th feature
    in the overlapping window for qubit q, the rotations are applied as follows:
        R_y(angle = α[q, j] * x[w(q, j)]) followed by R_z(angle = β[q, j] * x[w(q, j)]),
    where the scaling factors α and β are fixed and group-specific (with shape (n_qubits, 10)).

    After the local rotations, a hybrid entanglement block (E_hybrid) is applied, which is composed of three
    sequential sub-blocks:
      1. A cyclic ring entanglement connecting each qubit to its neighbor: CNOT(q, (q+1) mod n_qubits).
      2. An offset entanglement linking each qubit to the qubit (q+3) mod n_qubits.
      3. A diametrical entanglement connecting each qubit to the qubit (q+5) mod n_qubits.

    These operations are repeated for L layers, resulting in the overall circuit:

        |Φ(x)⟩ = (∏_{l=1}^{L} [ E_hybrid · ⨂_{q=1}^{10} ∏_{j=1}^{10} ( R_y(α[q,j]·x[w(q,j)]) R_z(β[q,j]·x[w(q,j)]) ) ]) |0⟩^(⊗10)

    where w(q,j) represents the j-th feature index in the overlapping window for qubit q.
    """
    def __init__(self, n_qubits: int = 10, n_layers: int = 1, 
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Hybrid Entanglement with Overlapping Windows Encoding feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers (repetitions) of the encoding and entanglement blocks. Default is 1.
            alpha (np.ndarray, optional): Scaling factor matrix for R_y rotations with shape (n_qubits, 10).
                                          If None, a default matrix with all entries set to π is used.
            beta (np.ndarray, optional): Scaling factor matrix for R_z rotations with shape (n_qubits, 10).
                                         If None, a default matrix with all entries set to π is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Each qubit uses an overlapping window of 10 features
        self.n_window = 10

        # Initialize scaling factor matrices with default values if not provided
        if alpha is None:
            self.alpha = np.pi * np.ones((n_qubits, self.n_window))
        else:
            if alpha.shape != (n_qubits, self.n_window):
                raise ValueError(f"alpha must have shape ({n_qubits}, {self.n_window}), got {alpha.shape}")
            self.alpha = alpha

        if beta is None:
            self.beta = np.pi * np.ones((n_qubits, self.n_window))
        else:
            if beta.shape != (n_qubits, self.n_window):
                raise ValueError(f"beta must have shape ({n_qubits}, {self.n_window}), got {beta.shape}")
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using overlapping windows encoding and a hybrid
        entanglement block.
        
        The input vector x must be 80-dimensional. For each qubit q (0-indexed), an overlapping window is defined as:
            primary indices: from 8*q to 8*q+7
            additional indices: [(8*q+8) mod 80, (8*q+9) mod 80]
        yielding a total of 10 features per qubit.
        For each feature in the window, an R_y rotation followed by an R_z rotation is applied using the scaling
        factors stored in alpha and beta. After processing all qubits, the hybrid entanglement block is applied:
          1. Cyclic ring entanglement: CNOT from qubit q to (q+1) mod n_qubits.
          2. Offset entanglement: CNOT from qubit q to (q+3) mod n_qubits.
          3. Diametrical entanglement: CNOT from qubit q to (q+5) mod n_qubits.
        These operations are repeated for the number of layers specified.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must have 80 features, but got {x.shape[0]}.")
        
        for layer in range(self.n_layers):
            # Local rotations with overlapping window encoding
            for q in range(self.n_qubits):
                # Define primary window: indices 8*q to 8*q+7
                primary_indices = list(range(8 * q, 8 * q + 8))
                # Define additional indices: next 2 features, using modulo 80 for wrap-around
                additional_indices = [ (8 * q + 8) % 80, (8 * q + 9) % 80 ]
                # Combine to form the full window (total 10 features)
                window_indices = primary_indices + additional_indices
                
                # Apply the sequence of rotations for each feature in the window
                for j in range(self.n_window):
                    idx = window_indices[j]
                    angle_ry = self.alpha[q, j] * x[idx]
                    angle_rz = self.beta[q, j] * x[idx]
                    qml.RY(phi=angle_ry, wires=[q])
                    qml.RZ(phi=angle_rz, wires=[q])
            
            # Hybrid entanglement block (E_hybrid)
            # 1. Cyclic ring entanglement: connect qubit q with (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # 2. Offset entanglement: connect qubit q with (q+3) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 3) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # 3. Diametrical entanglement: connect qubit q with (q+5) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 5) % self.n_qubits
                qml.CNOT(wires=[q, target])
