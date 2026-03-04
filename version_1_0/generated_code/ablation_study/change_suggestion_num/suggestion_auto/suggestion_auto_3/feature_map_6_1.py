import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    PCA Reoriented Hybrid Entanglement Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit by first applying Hadamard
    gates on all qubits to achieve a uniform superposition. A fixed PCA-derived reorientation unitary (computed offline)
    is then applied to align the state with the dominant axes of the classical feature space. 
    Subsequently, the circuit proceeds through L layers (default L=3) where each layer consists of:
      - A rotation block: For every qubit, a variable overlapping window of input features is selected (using a robust median
        as the representative value) and processed via a sequence of non-trainable rotations. The rotations are applied in a
        cyclic order and scaled by fixed factors: π/3 for RX, π for RY, and π/2 for RZ. The rotation order alternates
        between layers (e.g., [RX, RY, RZ] for even layers and [RZ, RY, RX] for odd layers).
      - A hybrid entanglement layer: Implements nearest-neighbor entanglement using CZ gates across consecutive qubits
        and supplements it with a selected long-range CZ gate (between the first and last qubits) to capture global correlations.

    The overall unitary transformation is given by:
      Φ(x) = ( ∏_(ℓ=1)^L U_HE^(ℓ) [ ⨂_(j=1)^10 ∏_(k ∈ O_j^(ℓ)) R_{σ^(ℓ)(1)}(π/3*x_k) R_{σ^(ℓ)(2)}(π*x_k) R_{σ^(ℓ)(3)}(π/2*x_k) ] )
             U_PCA H^(⊗10) |0⟩^(⊗10),
    where U_PCA is the PCA-derived reorientation unitary, and U_HE^(ℓ) represents the hybrid entanglement layer at layer ℓ.
    """

    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16, pca_unitary: np.ndarray = None) -> None:
        """
        Initialize the PCA Reoriented Hybrid Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            reps (int, optional): Number of rotation/entanglement layers (L). Default is 3.
            window_size (int, optional): Base size for the overlapping feature window. Default is 16.
            pca_unitary (np.ndarray, optional): Fixed PCA-derived reorientation unitary acting on the full register.
                If None, it defaults to the identity matrix of dimension 2^(n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80
        
        # If no PCA unitary is provided, default to the identity operator on the full state space
        if pca_unitary is None:
            self.pca_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.pca_unitary = pca_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the PCA Reoriented Hybrid Entanglement Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Step 1: Initialize all qubits in a uniform superposition using Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply the fixed PCA-derived reorientation unitary on the full register
        qml.QubitUnitary(U=self.pca_unitary, wires=list(range(self.n_qubits)))
        
        # Compute a base stride for the overlapping feature windows
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0
        
        # Define fixed scaling factors for the rotation gates
        scaling_factors = {
            'RX': np.pi / 3,
            'RY': np.pi,
            'RZ': np.pi / 2
        }
        
        # Loop over L layers
        for layer in range(self.reps):
            # Determine the rotation order based on the current layer (cyclic pattern)
            if layer % 2 == 0:
                rotation_order = [qml.RX, qml.RY, qml.RZ]
            else:
                rotation_order = [qml.RZ, qml.RY, qml.RX]
            
            # For each qubit, process its assigned overlapping feature window
            for qubit in range(self.n_qubits):
                # Introduce a layer-dependent offset to vary the window selection
                start_idx = int(min(qubit * stride + layer, self.feature_dim - self.window_size))
                end_idx = start_idx + self.window_size
                window = x[start_idx:end_idx]

                # Compute a robust representative value using the median of the selected window
                robust_val: float = float(np.median(window))

                # Apply the rotation block in the determined cyclic order
                for gate in rotation_order:
                    if gate == qml.RX:
                        angle = scaling_factors['RX'] * robust_val
                    elif gate == qml.RY:
                        angle = scaling_factors['RY'] * robust_val
                    elif gate == qml.RZ:
                        angle = scaling_factors['RZ'] * robust_val
                    else:
                        angle = 0.0
                    gate(phi=angle, wires=[qubit])
            
            # Hybrid entanglement layer
            # (i) Nearest-neighbor controlled-Z entanglement
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])
            
            # (ii) Selective long-range entanglement: connect the first and last qubits to capture global correlations
            qml.CZ(wires=[0, self.n_qubits - 1])
        
        # End of the feature map circuit. Note: No measurement operations are included in this circuit.
