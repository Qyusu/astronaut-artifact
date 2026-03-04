import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingPCADualAxisMapWith3to1EntanglementRatio(BaseFeatureMap):
    """
    Overlapping PCA Dual-Axis Map with 3:1 Entanglement Ratio feature map.

    This feature map first reorders the 80-dimensional input using a static PCA-derived permutation,
    which arranges features based on their variance. An overlapping sliding window is then applied to
    segment the input so that boundary features are redundantly encoded in adjacent layers.
    Each qubit encodes two features via sequential R_z and R_y rotations with angles set to 2π times
    the corresponding normalized input value. The entanglement schedule follows a fixed 2:1 ratio: for
    every two local layers that employ ring entanglement (cyclic CNOT networks), one global entanglement
    layer (using a fully-connected CNOT network) is inserted to integrate non-local correlations.

    The overall circuit structure for each block b is given by:

      |Φ(x)⟩ = ∏_{b=1}^{B} [ (∏_{l=1}^{2} ( U_ring ⨂_{q=1}^{n} [ R_z(2π·x_{π(slide(q,b,l))})
                                                    R_y(2π·x_{π(slide(q,b,l)+1)}) ] ) ) U_global ] |0⟩,

    where the overlapping index for a given block b (0-indexed), local layer l (0 or 1), and qubit q is computed as:
      index = b * (3 * n_qubits) + l * n_qubits + 2*q
    and the global entanglement layer is applied after each block of 2 local layers.
    By default, for a 10-qubit simulator and an 80-dimensional input, the default number of blocks is set to 2.
    If an index falls outside the input range, a default value of 0.0 is used.
    """

    def __init__(self, n_qubits: int = 10, blocks: int = 2, permutation: np.ndarray = None) -> None:
        """
        Initialize the Overlapping PCA Dual-Axis Map with 3:1 Entanglement Ratio feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            blocks (int): Number of blocks. Each block consists of 2 local layers (with ring entanglement) followed
                          by 1 global entanglement layer. Default is 2.
            permutation (np.ndarray, optional): A permutation array of length 80 for statically reordering the input
                                                  features based on PCA. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks

        # Set the number of local layers per block to 2 (as per the 2:1 entanglement schedule).
        self.local_layers: int = 2

        # Define sliding window parameters:
        # Each dual-axis encoding uses 2 features per qubit, so a single local layer consumes 2*n_qubits features.
        # The sliding window overlaps by shifting by n_qubits between consecutive local layers.
        self.window_size: int = 2 * n_qubits  
        self.stride: int = n_qubits

        # Set the static permutation based on PCA-derived ordering; default to identity if not provided
        if permutation is None:
            self.permutation: np.ndarray = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Overlapping PCA Dual-Axis Map with 3:1 Entanglement Ratio feature map.

        The 80-dimensional input vector x is first reordered using the provided permutation. It is then segmented using an
        overlapping sliding window technique. For each block b and for each of the 2 local layers (l = 0, 1) in that block,
        every qubit q undergoes dual-axis encoding: an R_z rotation with angle 2π * x_value and an R_y rotation with angle
        2π * x_value, where the feature indices are computed as follows:
            index = b * (3 * n_qubits) + l * n_qubits + 2*q
        After each local layer, a ring entanglement (cyclic CNOT connectivity) is applied. Following the 2 local layers in
        each block, a global entanglement layer (fully-connected CNOT network) is executed to integrate non-local correlations.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]

        # Reorder the input using the static PCA-derived permutation
        x_reordered: np.ndarray = x[self.permutation]

        # Process each block
        for b in range(self.blocks):
            # Process 2 local layers within the current block
            for l in range(self.local_layers):
                # Compute the offset for the current local layer in block b
                # For block b, the first local layer (l=0) uses features starting at b*(3*n_qubits),
                # and the second local layer (l=1) uses features starting at b*(3*n_qubits) + n_qubits (overlap by stride).
                local_offset: int = b * (3 * self.n_qubits) + l * self.stride
                
                # Dual-axis encoding for each qubit in the local layer
                for q in range(self.n_qubits):
                    idx: int = local_offset + 2 * q  # index for R_z rotation
                    # R_z rotation angle
                    angle_rz: float = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                    # R_y rotation angle uses the next feature
                    angle_ry: float = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                    qml.RZ(phi=angle_rz, wires=[q])
                    qml.RY(phi=angle_ry, wires=[q])
                
                # Apply ring entanglement: cyclic CNOT connectivity
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # After the two local layers in the block, apply a global entanglement layer
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CNOT(wires=[control, target])
