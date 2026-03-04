import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """PCA Preconditioned Fully-Connected Systematic Map feature map.

    This feature map implements a fixed PCA-derived preconditioning unitary that reorients the quantum state
    so that dominant classical features are emphasized. Overlapping windows for qubit encoding are determined
    using robust median-based estimators. The circuit is organized into L layers (default L = 3), where each layer
    applies a rotation block with a cyclic permutation of rotation orders and fixed linear scaling factors, and
    is interleaved with fully-connected entanglement layers. The entanglement is achieved via controlled-Z gates
    connecting every pair of qubits, thereby capturing both local and global correlations.

    The overall circuit structure is as follows:
      1. Apply a PCA-derived unitary (U_PCA) on every qubit using a Rot gate with fixed angles.
      2. For each layer ℓ (with ℓ = 0,...,L-1):
         a. For each qubit, determine an overlapping feature window (from the 80-dimensional input) and compute
            its median as a robust estimator.
         b. Apply a cyclic rotation block on each qubit. The rotation order cycles as follows:
              - Layer mod 3 == 0: [RX, RY, RZ]
              - Layer mod 3 == 1: [RY, RZ, RX]
              - Layer mod 3 == 2: [RZ, RX, RY]
            The corresponding fixed scaling factors for the rotations are π/4 for the first gate, π for the second gate,
            and π/2 for the third gate (multiplied by the computed median).
         c. Apply a fully-connected entanglement layer via CZ gates between every pair of qubits.

    Note:
      - The overlapping window for each qubit is computed using a sliding window approach with a stride calculated to
        cover the 80 features.
      - This implementation relies solely on fixed, non-trainable parameters, making it suitable for NISQ devices.
    """

    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16,
                 pca_phi: float = np.pi/4, pca_theta: float = np.pi/3, pca_omega: float = np.pi/6) -> None:
        """Initialize the PCA Preconditioned Fully-Connected Systematic Map feature map.

        Args:
            n_qubits (int): Number of qubits (the circuit will run on a 10-qubit simulator).
            reps (int, optional): Number of layers in the circuit. Default is 3.
            window_size (int, optional): Size of the overlapping feature window for encoding. Default is 16.
            pca_phi (float, optional): Fixed angle phi for the PCA-derived preconditioning unitary.
            pca_theta (float, optional): Fixed angle theta for the PCA-derived preconditioning unitary.
            pca_omega (float, optional): Fixed angle omega for the PCA-derived preconditioning unitary.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80  # The input is an 80-dimensional PCA-reduced vector
        self.pca_phi: float = pca_phi
        self.pca_theta: float = pca_theta
        self.pca_omega: float = pca_omega

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the PCA Preconditioned Fully-Connected Systematic Map.

        The circuit applies a fixed PCA-derived preconditioning unitary followed by L layers, each containing:
          - A rotation block that cycles the order of rotations (with orders varying among [RX, RY, RZ], [RY, RZ, RX],
            [RZ, RX, RY]) using fixed scaling factors (π/4, π, π/2) multiplied by a median computed from
            an overlapping feature window.
          - A fully-connected entanglement layer implementing controlled-Z gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Step 1: Apply the fixed PCA-derived preconditioning unitary (U_PCA) on each qubit
        for qubit in range(self.n_qubits):
            qml.Rot(phi=self.pca_phi, theta=self.pca_theta, omega=self.pca_omega, wires=[qubit])

        # Step 2: Process L layers of rotation blocks followed by fully-connected entanglement layers
        for layer in range(self.reps):
            # Determine the cyclic rotation order based on the layer index
            if layer % 3 == 0:
                rotation_order = [qml.RX, qml.RY, qml.RZ]
            elif layer % 3 == 1:
                rotation_order = [qml.RY, qml.RZ, qml.RX]
            else:
                rotation_order = [qml.RZ, qml.RX, qml.RY]
            
            # Fixed scaling factors for the rotations: first -> π/4, second -> π, third -> π/2
            scaling_factors = [np.pi/4, np.pi, np.pi/2]
            
            # Calculate stride to form overlapping windows along the 80 features
            if self.n_qubits > 1:
                stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
            else:
                stride = 0
            
            # For each qubit, apply the rotation block based on its corresponding overlapping window
            for qubit in range(self.n_qubits):
                # Determine the window boundaries; ensure we do not exceed the feature dimension
                start_idx = qubit * stride
                start_idx = int(min(start_idx, self.feature_dim - self.window_size))
                end_idx = start_idx + self.window_size
                window = x[start_idx:end_idx]
                
                # Compute the median of the window as a robust estimator
                median_val: float = float(np.median(window))

                # Apply a sequence of rotations over the window elements
                for idx in range(len(window)):
                    mod = idx % 3
                    angle = scaling_factors[mod] * median_val
                    # Apply the rotation from the cyclic order for this layer
                    rotation_order[mod](phi=angle, wires=[qubit])
            
            # Apply a fully-connected entanglement layer with CZ gates connecting every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

        # Note: The circuit does not include measurement operations.
