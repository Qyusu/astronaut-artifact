import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Overlapping Block Encoding with Dual Entanglement Layers feature map.

    This feature map uses an 80-dimensional input that is encoded using overlapping windows across 10 qubits.
    Each qubit processes 16 consecutive features with an 8-feature overlap shared with its neighbor. For each qubit,
    sequential RZ and RY rotations are applied, where each rotation angle is computed as gamma multiplied by the
    corresponding (PCA-normalized) feature value. The overlapping window for qubit q is defined as the set of indices
    { (q*8 + j) mod 80 for j in 0,...,15 }.

    After the local rotations on all qubits, two entanglement layers are applied:
      1. A cyclic ring entanglement layer (E_ring) applying CNOT gates between each qubit and its neighbor: q -> (q+1) mod n_qubits.
      2. A global entanglement layer (E_global) connecting each qubit to its diametrically opposite partner: q -> (q+5) mod n_qubits.

    These operations can be repeated for L layers (n_layers) to enhance the circuit's expressivity.

    The overall circuit is given by:

      |Φ(x)> = (∏_{l=1}^{L} [ E_global · E_ring · (⊗_{q=1}^{10} ∏_{j=1}^{16} RZ(γ * x_{w(q,j)}) RY(γ * x_{w(q,j)}) ) ]) |0>^{⊗10}

    Note: The scaling constant γ is a fixed parameter (default π/2) that can be calibrated based on hardware noise profiles.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 1, gamma: float = np.pi / 2) -> None:
        """Initialize the Overlapping Block Encoding with Dual Entanglement Layers feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, 10 is expected. Default is 10.
            n_layers (int, optional): Number of repetitions (layers) of the encoding and entanglement blocks. Default is 1.
            gamma (float, optional): Scaling constant for computing rotation angles. Default is π/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.gamma: float = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The input vector x is assumed to be of length 80. For each layer, the procedure is as follows:
          1. For each qubit q (0 ≤ q < n_qubits):
               - Define an overlapping window of 16 features starting at index q*8 (mod 80).
               - For each feature in the window, apply an RZ rotation followed by an RY rotation with angle = gamma * feature_value.
          2. Apply the cyclic ring entanglement (E_ring): for each qubit q, apply a CNOT gate from q to (q+1) mod n_qubits.
          3. Apply the global entanglement (E_global): for each qubit q, apply a CNOT gate from q to (q+5) mod n_qubits.
        
        These operations may be repeated for multiple layers (n_layers).
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # Check that the input vector has 80 features
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must have 80 features, but got {x.shape[0]}.")
        
        # Repeat the encoding for the specified number of layers
        for layer in range(self.n_layers):
            # Apply local overlapping block encoding for each qubit
            for q in range(self.n_qubits):
                start_idx: int = (q * 8)  # starting index for qubit q
                # Each qubit processes 16 features in its overlapping window, using modular arithmetic for wrap-around
                for j in range(16):
                    feature_index: int = (start_idx + j) % 80
                    feature_value: float = x[feature_index]
                    angle: float = self.gamma * feature_value
                    # Apply RZ followed by RY rotations with the computed angle on qubit q
                    qml.RZ(phi=angle, wires=[q])
                    qml.RY(phi=angle, wires=[q])
            
            # First entanglement layer: cyclic ring entanglement (E_ring)
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Second entanglement layer: global entanglement connecting diametrically opposite qubits (E_global)
            for q in range(self.n_qubits):
                partner: int = (q + 5) % self.n_qubits
                qml.CNOT(wires=[q, partner])

        # Note: Optional error mitigation strategies, such as Bit Flip Tolerance (BFT), can be incorporated during measurement
        # steps in the overall quantum kernel estimation process, if needed.