import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from scipy.fft import dct  # Import DCT from SciPy for classical preprocessing


class DCTEnhancedLocalMixerEncodingMap(BaseFeatureMap):
    """
    DCT-Enhanced Local Mixer Encoding Map feature map.

    In this feature map, the 80-dimensional PCA-reduced input is first transformed using a fixed Discrete Cosine Transform (DCT)
    to convert spatial information into frequency-domain coefficients. An overall normalization (with optional clipping) is applied
    to mitigate extreme outlier values. The 80 coefficients are then partitioned into 10 groups of 8. Within each group, an
    intra-group normalization is performed (scaling to zero mean and unit variance) to ensure balanced features per qubit.

    For each normalized coefficient, an RY rotation with an angle of (π/4 * coefficient) is applied, immediately followed by
    an RZ rotation with an angle of (π/6 * coefficient), thereby encoding the frequency information into the quantum state.

    Following the encoding, a localized entanglement layer is implemented using controlled-Z (CZ) gates between adjacent qubits
    arranged in a ring topology. Optionally, a fixed SWAP (permutation) layer (W_swap) can be applied to further intermix
    the information globally.

    Hyperparameters:
        ry_scale (float): Scaling factor for the RY rotations. Defaults to π/4.
        rz_scale (float): Scaling factor for the RZ rotations. Defaults to π/6.
        group_size (int): Number of coefficients per qubit. Defaults to 8 (for 10 qubits and 80 features).
        clip_value (float): Absolute clipping threshold for the overall normalized DCT coefficients. Defaults to 3.0.
        use_swap (bool): Flag to activate the optional SWAP (permutation) layer. Defaults to False.

    Note:
        - The input x must be a NumPy array of shape (80,).
        - The qubit connectivity assumes a ring topology for the CZ gates (qubit 10 connecting back to qubit 1).
    """

    def __init__(self, n_qubits: int, ry_scale: float = np.pi/4, rz_scale: float = np.pi/6,
                 group_size: int = 8, clip_value: float = 3.0, use_swap: bool = False) -> None:
        """Initialize the DCT-Enhanced Local Mixer Encoding Map feature map.

        Args:
            n_qubits (int): Number of qubits; should be 10 to match the 80-dimensional input.
            ry_scale (float, optional): Scaling factor for the RY rotations. Defaults to π/4.
            rz_scale (float, optional): Scaling factor for the RZ rotations. Defaults to π/6.
            group_size (int, optional): Number of coefficients per qubit. Defaults to 8.
            clip_value (float, optional): Clipping threshold for overall DCT coefficients. Defaults to 3.0.
            use_swap (bool, optional): Whether to apply the optional SWAP (permutation) layer. Defaults to False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.ry_scale: float = ry_scale
        self.rz_scale: float = rz_scale
        self.group_size: int = group_size
        self.clip_value: float = clip_value
        self.use_swap: bool = use_swap
        
        # Total features expected in the input vector
        self.total_features: int = self.n_qubits * self.group_size

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the DCT-Enhanced Local Mixer Encoding Map.

        Steps:
          1. Apply a fixed Discrete Cosine Transform (DCT) to the input vector to obtain frequency-domain coefficients.
          2. Apply an overall normalization with optional clipping to mitigate the effect of outliers.
          3. Partition the normalized coefficients into groups (one group per qubit) and perform intra-group normalization
             (zero mean, unit variance) on each group.
          4. For each qubit, encode its corresponding group of 8 features by applying an RY rotation followed by an RZ rotation
             using the normalized coefficient values scaled by ry_scale and rz_scale respectively.
          5. Implement a local entanglement layer by applying controlled-Z (CZ) gates between adjacent qubits in a ring topology.
          6. Optionally, apply a fixed SWAP (permutation) layer (W_swap) to intermix information globally.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Validate input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")
        
        # Step 1: Apply a fixed Discrete Cosine Transform (DCT) to x
        x_dct = dct(x, norm='ortho')
        
        # Step 2: Overall normalization with optional clipping to reduce outlier effects
        # Clip the DCT coefficients to the range [-clip_value, clip_value]
        x_clipped = np.clip(x_dct, -self.clip_value, self.clip_value)
        
        # Prepare an array to hold the intra-group normalized features
        normalized_features = np.zeros_like(x_clipped)
        
        # Step 3: Partition the coefficients into groups and perform intra-group normalization
        for group in range(self.n_qubits):
            start = group * self.group_size
            end = start + self.group_size
            group_data = x_clipped[start:end]
            group_mean = np.mean(group_data)
            group_std = np.std(group_data)
            if group_std == 0:
                group_std = 1.0
            normalized_features[start:end] = (group_data - group_mean) / group_std
        
        # Step 4: Feature encoding on each qubit
        # Each qubit j is assigned group j (of size group_size) and each coefficient is encoded via rotations:
        # First, an RY rotation with angle = ry_scale * coefficient, followed by an RZ rotation with angle = rz_scale * coefficient.
        for qubit in range(self.n_qubits):
            # Extract the 8 features corresponding to the current qubit
            start = qubit * self.group_size
            end = start + self.group_size
            group_features = normalized_features[start:end]
            
            for feature in group_features:
                # Apply RY rotation
                qml.RY(phi=self.ry_scale * feature, wires=[qubit])
                # Immediately apply RZ rotation
                qml.RZ(phi=self.rz_scale * feature, wires=[qubit])
        
        # Step 5: Localized entanglement layer using CZ gates in a ring topology
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Step 6: Optional SWAP (permutation) layer to further intermingle the qubit information
        if self.use_swap:
            # Here, we apply SWAP gates between qubits in two halves of the register
            half = self.n_qubits // 2
            for i in range(half):
                qml.SWAP(wires=[i, i + half])
