import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridPermutationCrossLayerMap(BaseFeatureMap):
    """Hybrid Permutation Cross-Layer Map feature map.

    This feature map divides the 80 normalized PCA features into 8 sequential groups (layers) of 10 features each,
    which are mapped onto a 10-qubit circuit. For each layer, every qubit is encoded by applying, in sequence, an RY
    rotation with an angle of 0.92π times its respective feature value followed by an RZ rotation with an angle of
    0.58π times the same feature value. This dual-axis encoding preserves the individual feature information.

    After the rotations, a local cyclic entanglement layer is created by applying controlled-Z (CZ) gates between
    adjacent qubits in a ring topology. Next, a hybrid cross-layer entanglement is applied: even-numbered layers
    (0-indexed even) use a standard pairing (pairing qubits 0–4 with qubits 5–9), while odd-numbered layers use a
    shifted pairing (pairing qubits (0,6), (1,7), (2,8), (3,9), (4,5)).

    After every two layers a fixed permutation operator P is inserted via a series of SWAP gates to redistribute the
    qubit roles according to a predetermined pattern (e.g., mapping the order (0,1,...,9) to (0,2,4,6,8,1,3,5,7,9)).

    Finally, a global entanglement stage is applied using selective controlled-phase (CP) gates that pair complementary
    qubits (i and i+5 for i = 0,...,4), consolidating higher-order correlations.

    The overall unitary is given by:

       U(x) = ∏ₘ₌₀³ [ P · ∏ₗ₌₂ₘ^(2ₘ₊₁) ( ⨂ᵢ₌₁¹⁰ ( R_Y(0.92π x₍10l+i₎) R_Z(0.58π x₍10l+i₎) ) · ∏ᵢ₌₁¹⁰ CZ_{i,((i mod 10)+1)} · Eₗ ) ] · ∏ᵢ₌₁⁵ CP_{i,i+5}

    where for each layer l, the cross-layer entanglement Eₗ is defined as:
      - Eₗ = ∏ᵢ₌₁⁵ CZ_{i,i+5} if l is even,
      - Eₗ = ∏ᵢ₌₁⁵ CZ_{p(i)} if l is odd, with the shifted pairing given by p(1)=7, p(2)=8, p(3)=9, p(4)=10, p(5)=6.

    Note: In this implementation, indices are converted to 0-indexing.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Hybrid Permutation Cross-Layer Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Total number of layers. Defaults to 8 (corresponding to 80 features).
            ry_multiplier (float, optional): Multiplier for RY rotations. Defaults to 0.92π.
            rz_multiplier (float, optional): Multiplier for RZ rotations. Defaults to 0.58π.
            cp_phase (float, optional): Phase angle for CP gates in the global entanglement stage. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers  # Expecting layers * n_qubits = 80 features
        self.ry_multiplier = ry_multiplier if ry_multiplier is not None else 0.92 * np.pi
        self.rz_multiplier = rz_multiplier if rz_multiplier is not None else 0.58 * np.pi
        self.cp_phase = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Permutation Cross-Layer Map.

        Args:
            x (np.ndarray): Input feature vector of length (layers * n_qubits), typically 80.
        """
        expected_length = self.layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")

        groups = self.layers // 2  # Each group contains 2 layers
        for m in range(groups):
            # Process two consecutive layers: l = 2*m and l = 2*m + 1
            for l in [2 * m, 2 * m + 1]:
                # Dual-axis encoding: RY followed by RZ for each qubit in layer l
                for q in range(self.n_qubits):
                    feature_index = l * self.n_qubits + q
                    qml.RY(phi=self.ry_multiplier * x[feature_index], wires=[q])
                    qml.RZ(phi=self.rz_multiplier * x[feature_index], wires=[q])

                # Local cyclic entanglement: apply CZ gates in a ring
                for q in range(self.n_qubits):
                    next_q = (q + 1) % self.n_qubits
                    qml.CZ(wires=[q, next_q])

                # Hybrid cross-layer entanglement:
                if l % 2 == 0:
                    # Even layer: standard pairing: pair qubits 0-4 with 5-9
                    for i in range(self.n_qubits // 2):
                        qml.CZ(wires=[i, i + self.n_qubits // 2])
                else:
                    # Odd layer: shifted pairing: pairs (0,6), (1,7), (2,8), (3,9), (4,5)
                    shifted_pairs = [(0, 6), (1, 7), (2, 8), (3, 9), (4, 5)]
                    for (q1, q2) in shifted_pairs:
                        qml.CZ(wires=[q1, q2])
            
            # Insert fixed permutation layer P after every 2 layers
            self._apply_permutation()
        
        # Final global entanglement: apply CP gates between complementary qubits (0 with 5, 1 with 6, etc.)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])

    def _apply_permutation(self) -> None:
        """Apply the fixed permutation operator P via a sequence of SWAP gates.

        This permutation reorders the qubits from (0,1,2,3,4,5,6,7,8,9) to (0,2,4,6,8,1,3,5,7,9),
        effectively redistributing the qubit roles.
        """
        qml.SWAP(wires=[1, 2])
        qml.SWAP(wires=[2, 4])
        qml.SWAP(wires=[3, 6])
        qml.SWAP(wires=[4, 8])
        qml.SWAP(wires=[5, 8])
        qml.SWAP(wires=[7, 8])
