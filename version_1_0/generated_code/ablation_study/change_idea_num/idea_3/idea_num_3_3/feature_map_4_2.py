import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformAlternatingWithSparseRXAndGlobalBridgeFeatureMap(BaseFeatureMap):
    """Uniform Alternating with Sparse R_X and Global Bridge feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced input by dividing it into 10 blocks such that each qubit
    is assigned 8 features. For each qubit, an 8-gate rotation sequence is applied in the following order:
      R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y.
    All rotations except the fifth R_X use a uniform scaling factor, alpha, while the R_X rotation uses an
    enhanced scaling factor (alpha + delta) where delta is a small positive constant. This alternating pattern
    preserves a simple, linear (non-trainable) encoding of the input data.
    
    After local encoding, the circuit applies a hybrid entanglement layer consisting of two stages:
      1. A ring entanglement (U_ring) is implemented by applying CNOT gates between adjacent qubits in a ring topology.
      2. A global bridging layer (U_global_bridge) is then applied by identifying the qubit corresponding to the
         highest variance block (as determined by PCA) and connecting it via CNOT gates to every other qubit.
    
    The overall circuit can be expressed as:
      |Φ(x)⟩ = U_global_bridge · U_ring · [ ⨂₍ⱼ₌₁₎¹⁰ ( R_Y(α·x₍8(j-1)+1₎) R_Z(α·x₍8(j-1)+2₎) R_Y(α·x₍8(j-1)+3₎)
                               R_Z(α·x₍8(j-1)+4₎) R_X((α+Δ)·x₍8(j-1)+5₎) R_Y(α·x₍8(j-1)+6₎) R_Z(α·x₍8(j-1)+7₎)
                               R_Y(α·x₍8(j-1)+8₎) ) ] |0⟩^(⊗10).
    
    Attributes:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        alpha (float): Uniform scaling factor for rotation angles (default is 1.0).
        delta (float): Additional scaling added to the R_X rotation (default is 0.1).
        pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variances for each qubit.
            These values are used to determine the qubit with the highest variance for global bridging.
            If not provided, a default descending linear array from 1.0 to 0.1 is used.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, delta: float = 0.1, pca_variances: np.ndarray = None) -> None:
        """Initialize the Uniform Alternating with Sparse R_X and Global Bridge feature map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha (float): Uniform scaling factor for rotations (default is 1.0).
            delta (float): Additional scaling for the R_X rotation (default is 0.1).
            pca_variances (np.ndarray, optional): A 1D array of length n_qubits representing PCA variances.
                If None, defaults to a linear spacing from 1.0 down to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.delta: float = delta
        self.features_per_qubit: int = 8  # 80 features divided equally among qubits

        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, self.n_qubits)
        else:
            if pca_variances.shape[0] != self.n_qubits:
                raise ValueError(f"pca_variances must have length {self.n_qubits}, but got {pca_variances.shape[0]}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Alternating with Sparse R_X and Global Bridge feature map.
        
        The circuit is built in three stages:
          1. Local encoding: The 80-dimensional input is split into 10 blocks of 8 features. For each qubit, an 8-gate
             rotation sequence is applied in the following order:
               R_Y(α * x₍8j+1₎), R_Z(α * x₍8j+2₎), R_Y(α * x₍8j+3₎), R_Z(α * x₍8j+4₎),
               R_X((α+Δ) * x₍8j+5₎), R_Y(α * x₍8j+6₎), R_Z(α * x₍8j+7₎), R_Y(α * x₍8j+8₎).
          2. Ring entanglement (U_ring): A CNOT gate is applied between each qubit and its nearest neighbor in a ring topology.
          3. Global bridging (U_global_bridge): The qubit with the highest PCA variance is identified as the hub and
             connected via CNOT gates to all other qubits.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # Stage 1: Local encoding with alternating rotations
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            # Rotation 1: R_Y with angle = alpha * x[base + 0]
            qml.RY(phi=self.alpha * x[base + 0], wires=[j])
            # Rotation 2: R_Z with angle = alpha * x[base + 1]
            qml.RZ(phi=self.alpha * x[base + 1], wires=[j])
            # Rotation 3: R_Y with angle = alpha * x[base + 2]
            qml.RY(phi=self.alpha * x[base + 2], wires=[j])
            # Rotation 4: R_Z with angle = alpha * x[base + 3]
            qml.RZ(phi=self.alpha * x[base + 3], wires=[j])
            # Rotation 5: R_X with angle = (alpha + delta) * x[base + 4]
            qml.RX(phi=(self.alpha + self.delta) * x[base + 4], wires=[j])
            # Rotation 6: R_Y with angle = alpha * x[base + 5]
            qml.RY(phi=self.alpha * x[base + 5], wires=[j])
            # Rotation 7: R_Z with angle = alpha * x[base + 6]
            qml.RZ(phi=self.alpha * x[base + 6], wires=[j])
            # Rotation 8: R_Y with angle = alpha * x[base + 7]
            qml.RY(phi=self.alpha * x[base + 7], wires=[j])

        # Stage 2: Ring entanglement (U_ring) - connect each qubit to its nearest neighbor
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Stage 3: Global bridging (U_global_bridge)
        # Identify the qubit (hub) corresponding to the highest PCA variance
        hub = int(np.argmax(self.pca_variances))
        # Connect the hub to all other qubits
        for j in range(self.n_qubits):
            if j != hub:
                qml.CNOT(wires=[hub, j])
