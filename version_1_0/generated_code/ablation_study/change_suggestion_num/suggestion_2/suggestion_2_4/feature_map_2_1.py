import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class.

    This feature map implements a Dual-Topology Reuploading Feature Map with alternating rotations.
    It uses 8 sequential reuploading layers arranged in 4 groups. In each group:
      - The first (odd) encoding layer applies RY rotations with angles equal to π times the input feature values.
      - A chain entanglement layer (using CNOT gates) follows the odd encoding.
      - The second (even) encoding layer applies RZ rotations with angles equal to 2π times the input feature values.
      - Another chain entanglement layer follows the even encoding.
      - Finally, a star entanglement layer is applied where the hub qubit (qubit 0) is entangled via CZ gates with all other qubits.

    The 80-dimensional input feature vector is divided into 8 blocks of 10 features each; two blocks per group.
    This structure does not depend on the number of qubits, but for this implementation the circuit is executed on a 10-qubit simulator.
    
    The overall circuit is given by:
      |Φ(x)⟩ = ∏[ U_star · U_chain · U_enc^(odd) · U_chain · U_enc^(even) ] |0⟩^(⊗10),
    where the encoding unitaries U_enc^(odd) and U_enc^(even) apply RY and RZ rotations respectively.
    
    Args:
        BaseFeatureMap: The base feature map class.
    """
    
    def __init__(self, n_qubits: int, num_groups: int = 4, ry_scale: float = np.pi, rz_scale: float = 2 * np.pi) -> None:
        """Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits.
            num_groups (int, optional): Number of groups (each group contains 2 layers). Default is 4.
            ry_scale (float, optional): Scaling factor for RY rotations. Default is π.
            rz_scale (float, optional): Scaling factor for RZ rotations. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_groups: int = num_groups
        self.ry_scale: float = ry_scale
        self.rz_scale: float = rz_scale
    
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.

        The input data is a sample of MNIST image data, decomposed into 80 features by PCA.
        This function applies alternating RY and RZ rotations with corresponding entanglement layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Validate the input feature vector length
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 elements.")
        
        # There are num_groups groups (4 groups by default), each with 2 encoding layers (odd & even).
        # Each encoding layer uses a block of 'n_qubits' (10) features.
        for group in range(self.num_groups):
            # Calculate starting indices for the current group's feature blocks
            # Odd encoding block: indices [20*group, 20*group + n_qubits - 1]
            odd_start = group * 20
            
            # Odd Encoding Layer: Apply RY rotations with angle = π * feature_value
            for wire in range(self.n_qubits):
                angle = self.ry_scale * x[odd_start + wire]
                qml.RY(phi=angle, wires=[wire])
            
            # Chain Entanglement Layer after odd encoding: Apply CNOT between adjacent qubits
            for wire in range(self.n_qubits - 1):
                qml.CNOT(wires=[wire, wire + 1])
            
            # Even encoding block: indices [20*group + n_qubits, 20*group + 2*n_qubits - 1]
            even_start = group * 20 + self.n_qubits
            
            # Even Encoding Layer: Apply RZ rotations with angle = 2π * feature_value
            for wire in range(self.n_qubits):
                angle = self.rz_scale * x[even_start + wire]
                qml.RZ(phi=angle, wires=[wire])
            
            # Chain Entanglement Layer after even encoding: Apply CNOT between adjacent qubits
            for wire in range(self.n_qubits - 1):
                qml.CNOT(wires=[wire, wire + 1])
            
            # Star Entanglement Layer: Designate qubit 0 as the hub and apply CZ gates with all other qubits
            hub = 0
            for wire in range(1, self.n_qubits):
                qml.CZ(wires=[hub, wire])
