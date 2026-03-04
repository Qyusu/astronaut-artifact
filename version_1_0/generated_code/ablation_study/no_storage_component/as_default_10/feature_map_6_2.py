import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class UniformDenseProjectionWithIncrementalCyclicGateShiftFeatureMap(BaseFeatureMap):
    """
    Uniform Dense Projection with Incremental Cyclic Gate Shift Feature Map.

    This feature map partitions an 80-dimensional normalized input into 10 segments of 8 features each, assigning each
    segment to a dedicated qubit. Each segment is transformed by a fixed dense mapping matrix W (size 8×8),
    chosen from a structured orthogonal ensemble to preserve feature norms and intrinsic correlations.
    The transformed vector (y = W · x_segment) is then encoded using a base rotation sequence:
      [RZ, RX, RZ, RY, RZ, RX, RY, RZ].
    A layer-dependent cyclic shift τ(l) = l mod 8 is applied to this rotation sequence, cyclically permuting the
    order of gates for each layer. This incremental shift subtly alters the encoding basis while maintaining a
    linear, non-trainable mapping (each rotation angle is π multiplied by the corresponding transformed feature).
    After the rotations, an all-to-all controlled-phase entanglement layer (U_CP) uniformly couples all qubits to
    capture global correlations. Furthermore, a cyclic permutation of feature segments across layers ensures
    that every qubit eventually processes a balanced mixture of the entire feature set.

    Overall, the circuit is constructed as:
      |Φ(x)⟩ = ∏ₗ [ ⨂ⱼ U_rot^(τ(l))( W · x_{σₗ(8(j-1)+1:8(j-1)+8)} ) ⋅ U_CP ] |0¹⁰⟩,
    where U_rot^(τ(l)) is the cyclically shifted rotation sequence for layer l, and U_CP denotes the all-to-all
    controlled-phase entanglement.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi/2,
                 W: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the Uniform Dense Projection with Incremental Cyclic Gate Shift feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer.
                                          Defaults to π/2.
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): If True, input features are normalized from [0, 1] to [-1, 1].
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize
        
        # Initialize the fixed dense mapping matrix W (8x8)
        if W is None:
            rng = np.random.RandomState(0)
            Q, _ = np.linalg.qr(rng.randn(8, 8))
            self.W = Q
        else:
            self.W = np.array(W, dtype=float)
            if self.W.shape != (8, 8):
                raise ValueError(f"Projection matrix W must be of shape (8,8), got {self.W.shape}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Dense Projection with Incremental Cyclic Gate Shift feature map.

        The 80-dimensional input is divided into 10 segments of 8 features. For each encoding layer l,
        a cyclic permutation σ(l) assigns the feature segment to each qubit as segment_index = (j + l) mod 10.
        Each segment is transformed via the dense mapping y = W · x_segment. A layer-dependent cyclic shift
        τ(l) = l mod 8 is applied to the base rotation sequence [RZ, RX, RZ, RY, RZ, RX, RY, RZ] so that the
        rotation gates are cyclically permuted. The rotation angles are computed as π multiplied by the corresponding
        component of y. After the rotations on all qubits, an all-to-all controlled-phase entanglement layer is applied
        using ControlledPhaseShift gates with phase cp_angle between every distinct pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}")
        
        # Optionally normalize input features from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x
        
        # Define the fixed base rotation sequence
        base_sequence = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        seq_length = len(base_sequence)
        
        # Loop over each encoding layer
        for l in range(self.reps):
            # Determine the cyclic shift for the rotation gates: shift = l mod 8
            shift = l % seq_length
            # Perform cyclic shift on the base sequence
            rotation_sequence = base_sequence[shift:] + base_sequence[:shift]
            
            # For each qubit, assign the feature segment via cyclic permutation
            for j in range(self.n_qubits):
                segment_index = (j + l) % self.n_qubits
                start_idx = segment_index * 8
                end_idx = start_idx + 8
                feature_block = x_proc[start_idx:end_idx]
                
                # Transform the feature block using the dense mapping: y = W * feature_block
                y = np.dot(self.W, feature_block)
                
                # Apply the rotated sequence of rotation gates to qubit j
                for m, gate in enumerate(rotation_sequence):
                    angle = np.pi * y[m]
                    if gate == "RZ":
                        qml.RZ(phi=angle, wires=j)
                    elif gate == "RX":
                        qml.RX(phi=angle, wires=j)
                    elif gate == "RY":
                        qml.RY(phi=angle, wires=j)
                    else:
                        raise ValueError(f"Unsupported gate {gate} encountered in rotation sequence.")
            
            # Apply the all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
