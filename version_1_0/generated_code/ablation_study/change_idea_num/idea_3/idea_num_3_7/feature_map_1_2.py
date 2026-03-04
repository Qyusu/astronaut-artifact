import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class SplitAxisRotationalFeatureMap(BaseFeatureMap):
    """Split-Axis Rotational Feature Map.

    This feature map splits the 80-dimensional input vector into 4 layers. Each layer is divided into two sub-blocks corresponding to 10 qubits each:
    
    - In the first sub-block, 10 features are encoded using single-qubit RX rotations with an angle computed as αₗ times the feature value (default αₗ = π).
    - A controlled-Z (CZ) entangling layer is then applied, consisting of two parts:
         1. A ring of CZ gates connecting each qubit to its neighbor.
         2. Selective second-neighbor CZ interactions connecting qubits (0,3), (1,4), (2,5), (3,6), and (4,7).
    - In the second sub-block, the next 10 features are encoded using single-qubit RZ rotations with an angle computed as βₗ times the feature value (default βₗ = 2π).
    - The same CZ entangling layer is applied again after the second sub-block.
    
    The overall unitary transformation for a given layer l is described by:
    
    U(x) = [∏₍i=1₎¹⁰ RX(αₗ·x[20(l-1)+i]) · U_CZ^(l) · ∏₍i=1₎¹⁰ RZ(βₗ·x[20(l-1)+10+i]) · U_CZ^(l)]
    
    where U_CZ^(l) consists of a CZ ring (nearest-neighbor interactions) combined with selective second-neighbor CZ gates.
    
    Note: The circuit is executed on a 10-qubit simulator. Thus, each sub-block encodes 10 features and the full input vector must have 4*20 = 80 features.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 4, alphas: np.ndarray = None, betas: np.ndarray = None) -> None:
        """Initialize the Split-Axis Rotational Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits; each sub-block uses n_qubits features. Default is 10.
            num_layers (int, optional): Number of layers. Default is 4 (total features = 4 * 2 * 10 = 80).
            alphas (np.ndarray, optional): Array of rotation scale factors for RX gates for each layer. Defaults to an array of π for each layer.
            betas (np.ndarray, optional): Array of rotation scale factors for RZ gates for each layer. Defaults to an array of 2π for each layer.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers

        # Set default rotation scale factors if not provided
        if alphas is None:
            self.alphas = np.full(self.num_layers, np.pi)
        else:
            if len(alphas) != self.num_layers:
                raise ValueError(f"alphas must be an array of length {self.num_layers}")
            self.alphas = np.array(alphas)

        if betas is None:
            self.betas = np.full(self.num_layers, 2 * np.pi)
        else:
            if len(betas) != self.num_layers:
                raise ValueError(f"betas must be an array of length {self.num_layers}")
            self.betas = np.array(betas)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The input vector x (of shape (80,)) is partitioned into 4 layers. In each layer:
         - The first 10 features are used to drive RX rotations on the 10 qubits with angles = αₗ * feature_value.
         - A CZ entangling layer, U_CZ^(l), is applied to promote correlations among qubits.
         - The next 10 features are used to drive RZ rotations on the 10 qubits with angles = βₗ * feature_value.
         - The CZ entangling layer U_CZ^(l) is applied again.

        Args:
            x (np.ndarray): Input data array with shape (n_qubits * 2 * num_layers, i.e., 80).
        """
        expected_features = self.num_layers * 2 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features (got {x.shape[0]})")

        # Loop over each layer
        for layer in range(self.num_layers):
            base_idx = layer * 2 * self.n_qubits
            # First sub-block: apply RX rotations with angles = alphas[layer] * feature
            for qubit in range(self.n_qubits):
                angle = self.alphas[layer] * x[base_idx + qubit]
                qml.RX(phi=angle, wires=[qubit])

            # Apply the first CZ entangling layer
            self.apply_entangler()

            # Second sub-block: apply RZ rotations with angles = betas[layer] * feature
            for qubit in range(self.n_qubits):
                angle = self.betas[layer] * x[base_idx + self.n_qubits + qubit]
                qml.RZ(phi=angle, wires=[qubit])

            # Apply the second CZ entangling layer
            self.apply_entangler()

    def apply_entangler(self) -> None:
        """Apply a CZ entangler comprising a nearest-neighbor ring and selective second-neighbor interactions.

        The entangler U_CZ^(l) is defined as the product of:
         1. A ring of CZ gates connecting each qubit i to qubit (i+1) mod n_qubits.
         2. Selective second-neighbor CZ gates connecting qubits based on the following connections (in 0-indexed form):
            (0, 3), (1, 4), (2, 5), (3, 6), and (4, 7).
        """
        # Nearest-neighbor CZ ring
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, target])

        # Selective second-neighbor CZ interactions (using 1-indexed logic converted to 0-indexed)
        for i in range(1, 6):
            control = i - 1
            target = (i + 2) % self.n_qubits
            qml.CZ(wires=[control, target])
