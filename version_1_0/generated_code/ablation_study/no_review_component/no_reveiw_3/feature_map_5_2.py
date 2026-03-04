import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FourierEnhancedGlobalEntanglementMap(BaseFeatureMap):
    """
    Fourier-Enhanced Global Entanglement Map feature map.

    In this feature map, an 80-dimensional PCA-reduced input vector is first transformed
    using a fixed 80x80 Discrete Fourier Transform (DFT) via np.fft.fft, yielding complex Fourier
    coefficients. These coefficients are normalized using a constant so that the real and imaginary
    parts lie within a suitable range (e.g., [-1, 1]). The normalized coefficients are then partitioned
    into disjoint groups (one group per qubit). For each qubit, the encoding is performed by applying
    an R_y rotation with an angle proportional to the normalized real part of the corresponding
    Fourier coefficient, followed by an R_z rotation with an angle proportional to the normalized
    imaginary part.

    Finally, a full mixer entanglement layer is applied by using controlled-phase gates between
    every pair of qubits, thereby facilitating a comprehensive exchange of frequency information
    throughout the qubit register.

    Hyperparameters:
      normalization_constant (float): The normalization constant N that scales the Fourier coefficients.
                                        Defaults to 80.0.
      full_entanglement_phase (float): The phase angle (in radians) used in the global entanglement (controlled-phase)
                                       layer. Defaults to π/4.
    
    Note: This circuit is designed to work with an 80-dimensional input and distributes the data
    among the available qubits. When executed on a 10-qubit simulator, each qubit encodes 8 Fourier coefficients.
    """

    def __init__(self, n_qubits: int, normalization_constant: float = 80.0, full_entanglement_phase: float = np.pi/4) -> None:
        """Initialize the Fourier-Enhanced Global Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, a typical value is 10 (with each qubit encoding 8 coefficients).
            normalization_constant (float, optional): Normalization constant to scale the Fourier coefficients. Defaults to 80.0.
            full_entanglement_phase (float, optional): Phase angle for the global entanglement's controlled-phase gates. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.normalization_constant: float = normalization_constant
        self.full_entanglement_phase: float = full_entanglement_phase
        
        # The input is expected to be 80-dimensional
        self.total_features: int = 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fourier-Enhanced Global Entanglement Map.

        The circuit performs the following steps:
          1. Compute the Discrete Fourier Transform (DFT) of the input vector x using np.fft.fft.
          2. Normalize the Fourier coefficients by dividing by the normalization constant.
          3. Partition the normalized coefficients into n_qubits disjoint groups; each group has group_size = total_features / n_qubits elements.
          4. For each qubit, apply a sequence of rotations:
             - An R_y rotation with angle = π * (normalized real part of the coefficient),
             - Followed by an R_z rotation with angle = (π/2) * (normalized imaginary part of the coefficient).
          5. Apply a global entanglement layer by using ControlledPhaseShift gates between every pair of qubits with the specified phase.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Ensure the input has the expected dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")
        
        # Compute the Fourier coefficients using the Discrete Fourier Transform
        # np.fft.fft returns an array of complex numbers of shape (80,)
        fourier_coeffs = np.fft.fft(x)
        
        # Determine the group size for partitioning the coefficients among qubits
        group_size: int = self.total_features // self.n_qubits
        
        # For each qubit, apply rotations based on its allocated Fourier coefficients
        for qubit in range(self.n_qubits):
            # Process each coefficient in the group assigned to this qubit
            for k in range(group_size):
                # Calculate the index in the Fourier coefficients vector
                index: int = qubit * group_size + k
                coeff: complex = fourier_coeffs[index]
                
                # Normalize the real and imaginary parts
                normalized_real: float = np.real(coeff) / self.normalization_constant
                normalized_imag: float = np.imag(coeff) / self.normalization_constant
                
                # Apply R_y rotation with angle π * (normalized real part)
                qml.RY(phi=np.pi * normalized_real, wires=[qubit])
                
                # Apply R_z rotation with angle (π/2) * (normalized imaginary part)
                qml.RZ(phi=(np.pi / 2) * normalized_imag, wires=[qubit])
        
        # Global Entanglement Layer:
        # Apply ControlledPhaseShift gates between every pair of qubits to enable full connectivity.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.full_entanglement_phase, wires=[i, j])
