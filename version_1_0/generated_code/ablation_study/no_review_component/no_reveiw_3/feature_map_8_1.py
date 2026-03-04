import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from scipy.fft import dct  


class HybridHadamardFourierOverlapMap(BaseFeatureMap):
    """
    Hybrid Hadamard-Fourier Overlap Map feature map.

    This feature map first initializes each qubit in an equal superposition using the Hadamard gate. The 80-dimensional
    input is processed by two parallel channels:
      1. Spatial Domain Channel:
         Each qubit is assigned an overlapping block of 16 raw features extracted using a cyclic modulo indexing:
           x_raw(j, k) = x[((j-1)*8 + k) mod 80] for k = 1,...,16 (with j = 1,...,10).
         These features are encoded sequentially by applying an RY rotation with angle π * x and then an RZ rotation with
         angle (π/2) * x.

      2. Frequency Domain Channel:
         The input undergoes a fixed Discrete Cosine Transform (DCT) to produce 80 frequency coefficients. These are then
         partitioned into 10 disjoint groups of 8 coefficients each. Each coefficient is encoded by applying an RY rotation
         with angle (π/4) * (coefficient) and an RZ rotation with angle (π/3) * (coefficient).

    After the encoding in both channels, a full mixer entanglement layer is applied, consisting of all-to-all controlled-phase
    (CP) gates with a phase of π/10, fusing the qubit states to capture global correlations.

    Hyperparameters:
        spatial_ry_scale (float): Scaling factor for spatial RY rotations. Default is π.
        spatial_rz_scale (float): Scaling factor for spatial RZ rotations. Default is π/2.
        freq_ry_scale (float): Scaling factor for frequency RY rotations. Default is π/4.
        freq_rz_scale (float): Scaling factor for frequency RZ rotations. Default is π/3.
        cp_phase (float): Phase used in the all-to-all controlled-phase entanglement. Default is π/10.

    Note:
        - The input x must be a NumPy array of shape (80,).
        - The circuit is designed for a 10-qubit simulator, where the spatial channel uses overlapping blocks and the frequency
          channel uses disjoint groups of features.
    """

    def __init__(self, n_qubits: int, 
                 spatial_ry_scale: float = np.pi, 
                 spatial_rz_scale: float = np.pi/2,
                 freq_ry_scale: float = np.pi/4, 
                 freq_rz_scale: float = np.pi/3, 
                 cp_phase: float = np.pi/10) -> None:
        """Initialize the Hybrid Hadamard-Fourier Overlap Map feature map.

        Args:
            n_qubits (int): Number of qubits; expected to be 10 for an 80-dimensional input.
            spatial_ry_scale (float, optional): Scaling factor for spatial RY rotations. Defaults to π.
            spatial_rz_scale (float, optional): Scaling factor for spatial RZ rotations. Defaults to π/2.
            freq_ry_scale (float, optional): Scaling factor for frequency RY rotations. Defaults to π/4.
            freq_rz_scale (float, optional): Scaling factor for frequency RZ rotations. Defaults to π/3.
            cp_phase (float, optional): Phase for the all-to-all controlled-phase gates. Defaults to π/10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.spatial_ry_scale: float = spatial_ry_scale
        self.spatial_rz_scale: float = spatial_rz_scale
        self.freq_ry_scale: float = freq_ry_scale
        self.freq_rz_scale: float = freq_rz_scale
        self.cp_phase: float = cp_phase
        
        # Hyperparameters for feature grouping
        self.total_features: int = 80  # total input dimensions
        self.spatial_features_per_qubit: int = 16  # overlapping raw features per qubit
        self.freq_features_per_qubit: int = 8      # disjoint frequency features per qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Hadamard-Fourier Overlap Map.

        The circuit applies the following steps:
          1. Apply a Hadamard gate to each qubit to create an equal superposition.
          2. Spatial domain encoding: For each qubit j (indexed 1 to 10), sequentially encode 16 overlapping raw features:
             x_raw(j, k) = x[((j-1)*8 + k) mod 80] for k = 1,...,16. Each raw feature is encoded via an RY rotation
             with angle (π * value) followed by an RZ rotation with angle ((π/2) * value).
          3. Frequency domain encoding: Compute the DCT of x to obtain frequency coefficients and partition them into 10
             disjoint groups of 8 coefficients. For each qubit j, encode its group by applying an RY rotation with angle
             ((π/4) * coefficient) followed by an RZ rotation with angle ((π/3) * coefficient).
          4. Apply a full mixer entanglement layer using all-to-all controlled-phase gates (CP) with phase cp_phase.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        
        # Validate input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")
        
        # Step 1: Apply Hadamard gate to all qubits to initialize in equal superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Spatial Domain Encoding
        # For each qubit j, encode 16 overlapping raw features using modulo indexing.
        # x_raw(j, k) = x[((j)*8 + (k-1)) mod 80] for j = 0,...,9 and k = 1,...,16
        for j in range(self.n_qubits):
            for k in range(1, self.spatial_features_per_qubit + 1):
                index = ((j * 8) + (k - 1)) % self.total_features
                value = x[index]
                # Encode the raw feature: first RY rotation then RZ rotation
                qml.RY(phi=self.spatial_ry_scale * value, wires=[j])
                qml.RZ(phi=self.spatial_rz_scale * value, wires=[j])
        
        # Step 3: Frequency Domain Encoding
        # Compute the fixed DCT of the input to obtain frequency coefficients
        dct_coeffs = dct(x, norm='ortho')
        # Partition into 10 disjoint groups of 8 coefficients and encode each
        for j in range(self.n_qubits):
            start = j * self.freq_features_per_qubit
            end = start + self.freq_features_per_qubit
            for coeff in dct_coeffs[start:end]:
                qml.RY(phi=self.freq_ry_scale * coeff, wires=[j])
                qml.RZ(phi=self.freq_rz_scale * coeff, wires=[j])
        
        # Step 4: Full Mixer Entanglement Layer
        # Apply all-to-all controlled-phase (CP) gates with phase cp_phase
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
