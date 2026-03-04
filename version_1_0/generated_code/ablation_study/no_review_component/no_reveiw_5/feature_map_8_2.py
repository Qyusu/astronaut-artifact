import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingSubspaceInterwovenFeatureMap(BaseFeatureMap):
    """
    Overlapping Subspace Interwoven Feature Map

    This feature map partitions an 80-dimensional PCA-reduced input into 15 overlapping windows.
    Each window covers 10 features with a 5-feature overlap with the previous window,
    ensuring that every feature is represented in at least two distinct quantum subspaces.
    Each window is encoded on a 10-qubit module. For odd-indexed windows (1-indexed),
    fixed RY rotations are applied with rotation angles set to π times the adaptively normalized feature value;
    for even-indexed windows, fixed RZ rotations are used with angles equal to 2π times the normalized feature value.
    An adaptive normalization (using precomputed training data statistics) is applied to the feature values
    to prevent saturation and loss of nonlinearity. Immediately after the rotation encoding of each window,
    a local ring entanglement layer is applied by means of cyclic, nearest-neighbor controlled-phase (CP) gates.
    Finally, global CP entanglement layers (applied at the beginning and at the end of the circuit)
    integrate the overlapping encodings to capture both global and local feature interactions.

    The overall unitary is given by:
        U(x) = (∏_{i<j}^{10} CP_{ij})  ·  ∏_{w=1}^{15} { (⊗_{i=1}^{10} R_w(θ_{w,i})) · (∏_{i=1}^{10} CP_{i,i+1}) }  ·  (∏_{i<j}^{10} CP_{ij})
    where for each window w we have:
        R_w = RY, with θ_{w,i} = π * norm(x_{5(w-1)+i})  if w is odd,
        R_w = RZ, with θ_{w,i} = 2π * norm(x_{5(w-1)+i}) if w is even.

    Note: The adaptive normalization is based on training data statistics. Here we include default parameters
          (norm_mean and norm_std) which can be adjusted as needed.
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4, n_windows: int = 15,
                 window_size: int = 10, window_stride: int = 5,
                 norm_mean: float = 0.5, norm_std: float = 0.25) -> None:
        """Initialize the Overlapping Subspace Interwoven Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is general, it is executed on a 10-qubit device.
            cp_phase (float, optional): Phase angle used for all ControlledPhaseShift gates. Default is π/4.
            n_windows (int, optional): Number of overlapping windows. Default is 15.
            window_size (int, optional): Number of features per window. Default is 10.
            window_stride (int, optional): Stride between consecutive windows (overlap = window_size - window_stride). Default is 5.
            norm_mean (float, optional): Mean used for adaptive normalization of features. Default is 0.5.
            norm_std (float, optional): Standard deviation used for adaptive normalization. Default is 0.25.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.cp_phase = cp_phase
        self.n_windows = n_windows
        self.window_size = window_size
        self.window_stride = window_stride
        self.norm_mean = norm_mean
        self.norm_std = norm_std

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Overlapping Subspace Interwoven Feature Map.

        The input data x should be an array of dimension equal to:
            window_stride * (n_windows - 1) + window_size
        For the default parameters, this value is 5 * (15 - 1) + 10 = 80.

        The circuit consists of:
          1. A global CP entanglement layer over all 10 qubits.
          2. A series of 15 overlapping windows, each applying:
             - Data encoding via fixed RY (for odd windows) or RZ (for even windows) rotations,
               with rotation angles determined by the adaptively normalized feature values.
             - A local ring entanglement layer using cyclic nearest-neighbor ControlledPhaseShift gates.
          3. A final global CP entanglement layer over all 10 qubits to integrate the encodings.

        Args:
            x (np.ndarray): Input data of shape (window_stride*(n_windows-1) + window_size,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.window_stride * (self.n_windows - 1) + self.window_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Step 1: Initial Global Entanglement using all-to-all ControlledPhaseShift gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

        # Step 2: Process each overlapping window
        for w in range(1, self.n_windows + 1):
            start_idx = self.window_stride * (w - 1)

            # Data encoding: apply rotations for each qubit based on window index parity
            for qubit in range(self.n_qubits):
                feat_idx = start_idx + qubit
                feature_value = x[feat_idx]
                # Adaptive normalization of feature value
                norm_feature = (feature_value - self.norm_mean) / self.norm_std
                
                if w % 2 == 1:  
                    # Odd-indexed window: use RY rotation with angle = π * normalized_feature
                    angle = np.pi * norm_feature
                    qml.RY(phi=angle, wires=qubit)
                else:
                    # Even-indexed window: use RZ rotation with angle = 2π * normalized_feature
                    angle = 2 * np.pi * norm_feature
                    qml.RZ(phi=angle, wires=qubit)

            # Local ring entanglement within the window via cyclic nearest-neighbor CP gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[qubit, next_qubit])

        # Step 3: Final Global Entanglement using all-to-all ControlledPhaseShift gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
