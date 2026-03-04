import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Robust PCA-Hadamard Hybrid Map with Multi-Qubit Interaction Feature Map.

    This feature map processes an 80-dimensional PCA-reduced input using a robust median-based estimator
    to determine overlapping windows for qubit encoding. First, the qubit register is put into a balanced
    superposition via Hadamard gates and then reoriented using a fixed PCA-derived rotation (U_PCA).
    For each of L layers (default L = 3), the following operations are performed on each qubit:
      1. A cyclic rotation block is applied using the sequence {RX, RY, RZ} with fixed scaling factors
         (π/3, π, π/2) where the rotation angle is modulated by the median of the qubit's overlapping input window.
      2. A hybrid entanglement layer is implemented that fuses nearest-neighbor CZ gates with select long-range
         CZ connections.
      3. A fixed multi-qubit interaction block is applied via non-parametric three-qubit (Toffoli) gates on
         clusters of qubits, enhancing global feature mixing.

    The overall circuit is given by:
      Φ(x) = (∏ₗ₌₁ᴸ U_interaction^(ℓ) · U_hybrid^(ℓ) · [ ⊗ⱼ ∏ₖ∈Oⱼ^(ℓ) U_rot^(j,k,π/3,π,π/2) ]) · U_PCA · (H^(⊗10)) |0⟩^(⊗10).

    This nonadaptive design is robust and well-suited for NISQ devices.
    """

    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16,
                 pca_phi: float = np.pi/4, pca_theta: float = np.pi/3, pca_omega: float = np.pi/6) -> None:
        """Initialize the Robust PCA-Hadamard Hybrid Map with Multi-Qubit Interaction feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of circuit layers. Default is 3.
            window_size (int, optional): Base size for the overlapping window in qubit encoding. Default is 16.
            pca_phi (float, optional): Fixed angle phi for the PCA-derived preconditioning rotation.
            pca_theta (float, optional): Fixed angle theta for the PCA-derived preconditioning rotation.
            pca_omega (float, optional): Fixed angle omega for the PCA-derived preconditioning rotation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        
        # The dimension of the classical input (PCA-reduced to 80 features)
        self.feature_dim: int = 80
        
        # Fixed PCA-derived rotation angles for the preconditioning unitary U_PCA
        self.pca_phi: float = pca_phi
        self.pca_theta: float = pca_theta
        self.pca_omega: float = pca_omega

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Robust PCA-Hadamard Hybrid Map with Multi-Qubit Interaction feature map.
        
        The circuit follows these steps:
          1. Apply Hadamard gates on all qubits to initialize a balanced superposition.
          2. Apply a fixed PCA-derived preconditioning unitary (U_PCA) via single-qubit Rot gates.
          3. For each of L layers:
             a. For each qubit, compute an overlapping window from the input using a robust median estimator.
             b. Apply a cyclic rotation block on each qubit using the order RX, RY, RZ with fixed scaling factors
                (π/3, π, π/2) multiplied by the window's median value. The window size varies between layers to simulate
                robust covariance-based optimization (even layers use the base window size, odd layers use an expanded window).
             c. Apply a hybrid entanglement layer consisting of nearest-neighbor CZ gates and fixed long-range CZ connections.
             d. Apply a fixed multi-qubit interaction block by grouping qubits and applying Toffoli gates.
          
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Step 1: Initialize all qubits in a balanced superposition via Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply the fixed PCA-derived preconditioning unitary (U_PCA) using a Rot gate on each qubit
        for qubit in range(self.n_qubits):
            qml.Rot(phi=self.pca_phi, theta=self.pca_theta, omega=self.pca_omega, wires=[qubit])
        
        # Step 3: Apply L layers of rotations, hybrid entanglement, and multi-qubit interaction blocks
        for layer in range(self.reps):
            # Determine the current window size and stride based on layer parity to simulate variable overlapping
            if layer % 2 == 0:
                current_window = self.window_size
            else:
                # For odd layers, use an expanded window to mimic robust covariance-based grouping
                current_window = self.window_size + 2
            
            # Compute stride to cover the feature vector with overlapping windows
            stride = int(np.floor((self.feature_dim - current_window) / (self.n_qubits - 1))) if self.n_qubits > 1 else 0
            
            # 3.a & 3.b: For each qubit, encode its corresponding window via a cyclic rotation block
            for qubit in range(self.n_qubits):
                # Calculate the starting index ensuring the window fits within the feature vector
                start_idx = qubit * stride
                start_idx = int(min(start_idx, self.feature_dim - current_window))
                end_idx = start_idx + current_window
                
                # Extract the window from the input and compute its median (robust estimator)
                window_values = x[start_idx:end_idx]
                window_median: float = float(np.median(window_values))
                
                # Apply a cyclic rotation block on the qubit for each element in the window
                # The rotation order is: RX, then RY, then RZ, repeating cyclically
                for idx in range(len(window_values)):
                    mod = idx % 3
                    # Determine the fixed scaling factor based on the rotation type
                    if mod == 0:
                        angle = (np.pi / 3) * window_median
                        qml.RX(phi=angle, wires=[qubit])
                    elif mod == 1:
                        angle = (np.pi) * window_median
                        qml.RY(phi=angle, wires=[qubit])
                    else:  # mod == 2
                        angle = (np.pi / 2) * window_median
                        qml.RZ(phi=angle, wires=[qubit])
            
            # 3.c: Apply a hybrid entanglement layer
            # First, nearest-neighbor entanglement
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])
            # Then, fixed long-range CZ connections (e.g., connecting qubit pairs: (0,5), (1,6), (2,7), (3,8), (4,9))
            fixed_long_range = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
            for (q1, q2) in fixed_long_range:
                if q1 < self.n_qubits and q2 < self.n_qubits:
                    qml.CZ(wires=[q1, q2])
            
            # 3.d: Apply a fixed multi-qubit interaction block using non-parametric three-qubit (Toffoli) gates
            # Group qubits into clusters of three; for a 10-qubit register, process groups: [0,1,2], [3,4,5], [6,7,8]
            clusters = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
            for group in clusters:
                # Ensure the group is within available qubits
                if max(group) < self.n_qubits:
                    qml.Toffoli(wires=[group[0], group[1], group[2]])
        
        # The circuit does not include measurement operations.