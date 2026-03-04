import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    PCA-Weighted Block Map with Simplified Global Entanglement

    In this design, an 80-dimensional normalized input is partitioned into 8 distinct blocks of 10 features each.
    For each block, a predetermined diagonal weighting matrix W^(k) (simulated here by a block-dependent weight vector)
    scales each feature, enhancing its discriminative power during encoding. The weighted features are encoded onto the
    corresponding qubits using dual-axis rotations:
      - An RY rotation with an angle equal to 2π multiplied by the weighted feature value
      - An RZ rotation with a fixed qubit-dependent phase offset, given by: φ(j) = π/4 + (j)* (π/8) [with j starting at 0]
    A fixed intra-block CNOT ladder captures local correlations. Subsequently, global correlations are introduced via
    a two-tier strategy: a cyclic CZ ring network for cyclic inter-qubit entanglement, followed by a CNOT star configuration
    (using a designated hub qubit) to further entangle the system. 
    
    Note: Although the design formula considers 80 qubits (organized as 8 registers of 10 qubits each), here the circuit
          is implemented on a 10-qubit simulator by sequentially encoding the 8 blocks onto the same register.
    
    Optional provisions for adaptive tuning (e.g., CNOT calibration) are included via the 'adaptive' and 'global_scale'
    parameters. In a real hardware scenario, these parameters may be dynamically adjusted to mitigate noise effects.
    
    The overall unitary transformation is given by:

      Φ(x) = E_{CNOT}^{star} · E_{CZ}^{global} · ∏_{k=1}^{8} [ E_{CNOT}^{(k)} · ⨂_{j=1}^{10} ( R_z(π/4 + j·(π/8)) · R_y(2π·(W^(k)x^(k))_j) ) ] |0⟩^(⊗80)
    
    where W^(k) is the fixed block weighting matrix and the circuit re-uses the 10-qubit register sequentially.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, offset: float = np.pi / 4, 
                 phase_stride: float = np.pi / 8, hub: int = 0, adaptive: bool = False, 
                 global_scale: float = 1.0) -> None:
        """
        Initialize the PCA-Weighted Block Map feature map.

        Args:
            n_qubits (int): Number of qubits in the register (should correspond to the block size, e.g., 10).
            scaling (float, optional): Scaling factor for the RY rotations (default: 2π).
            offset (float, optional): Base phase offset for the RZ rotations (default: π/4).
            phase_stride (float, optional): Increment of phase per qubit for the RZ rotations (default: π/8).
            hub (int, optional): Designated hub qubit for the CNOT star configuration (default: 0).
            adaptive (bool, optional): Flag to enable adaptive tuning of global entanglement layers (default: False).
            global_scale (float, optional): Scaling factor used in adaptive global entanglement calibration (default: 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.offset: float = offset
        self.phase_stride: float = phase_stride
        self.hub: int = hub
        self.adaptive: bool = adaptive
        self.global_scale: float = global_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the PCA-Weighted Block Map feature map.

        Procedure:
          1. Partition the 80-dimensional input into blocks of length equal to the number of qubits (n_qubits).
             (For n_qubits = 10, there will be 8 blocks.)
          2. For each block k:
             a. Derive a fixed diagonal weighting matrix W^(k) (simulated via a block-dependent weight vector) to scale the block features.
             b. Compute the weighted features: (W^(k)x^(k)) by element-wise multiplication.
             c. For each qubit j in the block:
                - Apply an RY rotation with angle = 2π · (weighted feature value).
                - Apply an RZ rotation with phase = π/4 + j·(π/8).
             d. Apply an intra-block CNOT ladder to entangle adjacent qubits locally.
          3. After processing all blocks (sequentially on the same 10-qubit register), apply global entanglement:
             a. A cyclic CZ ring network to enforce inter-qubit cyclic entanglement.
             b. A CNOT star configuration using the hub qubit to further entangle the register.
             c. Optionally, if adaptive tuning is enabled, a pre- and post-calibration via RZ rotations is applied around the CNOT star layer.

        Args:
            x (np.ndarray): Input data of shape (80,). The total number of features must be divisible by n_qubits.
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} must be divisible by the number of qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits

        # Process each block sequentially
        for block in range(num_blocks):
            start_idx: int = block * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            block_features: np.ndarray = x[start_idx:end_idx]

            # Derive a block-specific diagonal weighting matrix W^(k) via a predetermined weight vector.
            # For simulation, we use a linear interpolation that shifts with the block index.
            weight_vector: np.ndarray = np.linspace(0.9 + 0.05 * block, 1.1 + 0.05 * block, self.n_qubits)
            weighted_features: np.ndarray = block_features * weight_vector

            # Encode the weighted features onto the qubits using dual-axis rotations
            for qubit in range(self.n_qubits):
                # Apply RY rotation: angle = 2π * (weighted feature value)
                angle_ry: float = self.scaling * weighted_features[qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

                # Apply RZ rotation: angle = π/4 + (qubit)*(π/8)
                angle_rz: float = self.offset + qubit * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])

            # Intra-block entanglement: Apply a CNOT ladder connecting adjacent qubits within the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage (applied on the same register after all block encodings)

        # 1. Apply a cyclic CZ ring network across the qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 2. Apply a CNOT star configuration to integrate global correlations
        # If adaptive tuning is enabled, perform a calibration routine via additional RZ rotations
        if self.adaptive:
            # Pre-calibration: Apply a small RZ rotation based on the global_scale factor
            for qubit in range(self.n_qubits):
                qml.RZ(phi=self.global_scale * 0.05, wires=[qubit])

            # Apply the CNOT star configuration using the hub qubit
            for qubit in range(self.n_qubits):
                if qubit != self.hub:
                    qml.CNOT(wires=[self.hub, qubit])

            # Post-calibration: Invert the pre-calibration rotations
            for qubit in range(self.n_qubits):
                qml.RZ(phi=-self.global_scale * 0.05, wires=[qubit])
        else:
            # Direct CNOT star configuration without adaptive calibration
            for qubit in range(self.n_qubits):
                if qubit != self.hub:
                    qml.CNOT(wires=[self.hub, qubit])

        # End of feature map circuit construction
