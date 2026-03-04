import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Overlapping Block Refinement Feature Map.
    
    This feature map embeds an 80-dimensional normalized input into a 10-qubit quantum circuit by using
    overlapping blocks with a sliding window (block size = 10 features, 50% overlap i.e. step size = 5).
    For each overlapping block, a fixed function f computes a scaling factor by combining the block's
    variance and median absolute deviation (MAD), followed by a normalization across all blocks.
    This scaling factor (αₖ) is then used to modulate RY rotations on each qubit with the block's features.
    An intra‑block CNOT ladder is applied to establish local entanglement. 
    In the global stage, a tailored controlled‑phase entanglement operator is applied, using a phase computed
    from the average of the normalized scaling factors, followed by a final lightweight global RY rotation
    to further blend the entangled features.

    Formula:
      Φ(x) = R_y^(final)(γ) · V_CZ^(normalized) · ∏ₖ [ E_CNOT^(k) ( ⨂ⱼ R_y(αₖ · xₖ,ⱼ) ) ] |0⟩^⊗10
      where αₖ = f(Var(xₖ), MAD(xₖ)) with normalization across blocks, and V_CZ^(normalized) is
      realized via controlled-phase shifts determined by the global metric.
    
    Args:
        n_qubits (int): Number of qubits. Although the design is independent of qubit count, it is executed on a 10‑qubit simulator.
        gamma (float, optional): Final global RY rotation angle. Default is 0.2.
        window_size (int, optional): Block size for overlapping window. Default is 10.
        step_size (int, optional): Step size for sliding window (50% overlap means step_size = window_size/2). Default is 5.
    """
    def __init__(self, n_qubits: int, gamma: float = 0.2, window_size: int = 10, step_size: int = 5) -> None:
        """Initialize the Overlapping Block Refinement Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            gamma (float, optional): Final global RY rotation angle.
            window_size (int, optional): Size of each overlapping block.
            step_size (int, optional): Step size for the sliding window.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.window_size: int = window_size
        self.step_size: int = step_size
        self.input_dim: int = 80
        self.num_blocks: int = (self.input_dim - self.window_size) // self.step_size + 1

        if self.n_qubits != 10:
            print(f"Warning: The Overlapping Block Refinement Feature Map is designed with a 10-qubit simulator in mind, but got {self.n_qubits} qubits.")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Overlapping Block Refinement Feature Map.
        
        This method divides the input into overlapping blocks using a sliding window with 50% overlap.
        For each block, it computes a scaling factor αₖ based on the block's variance and median absolute deviation (MAD),
        normalized across all blocks. The block's features are then encoded via single-qubit RY rotations multiplied by αₖ,
        followed by an intra‑block CNOT ladder for local entanglement. After processing all blocks, a global entanglement
        stage is applied using controlled‑phase shifts whose phase is determined by the average of the normalized α's.
        Finally, a global RY rotation is applied to blend the entangled features.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")

        # Compute scaling factors for each overlapping block
        raw_alphas = []
        for k in range(self.num_blocks):
            start = k * self.step_size
            block = x[start:start + self.window_size]
            # Compute variance of the block
            variance = np.var(block)
            # Compute median absolute deviation (MAD)
            median_val = np.median(block)
            mad = np.median(np.abs(block - median_val))
            # Fixed function: f(Var, MAD) = Var + MAD
            raw_alpha = variance + mad
            raw_alphas.append(raw_alpha)

        raw_alphas = np.array(raw_alphas)
        # Normalize the raw scaling factors across blocks (using max normalization)
        max_val = np.max(raw_alphas) if np.max(raw_alphas) != 0 else 1.0
        normalized_alphas = raw_alphas / max_val

        # Process each overlapping block
        for k in range(self.num_blocks):
            start = k * self.step_size
            # Apply RY rotations for features in the block with the computed scaling factor αₖ
            for j in range(self.window_size):
                angle = normalized_alphas[k] * x[start + j]
                qml.RY(phi=angle, wires=[j])
            
            # Intra-block entanglement: CNOT ladder across all qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Global entanglement stage
        # Compute a global metric as the average of the normalized scaling factors
        global_metric = np.mean(normalized_alphas)
        # Use controlled-phase shifts to entangle qubits based on the global metric
        half = self.n_qubits // 2
        for i in range(half):
            qml.ControlledPhaseShift(phi=global_metric * np.pi, wires=[i, i + half])

        # Final lightweight global RY rotation applied to all qubits
        for i in range(self.n_qubits):
            qml.RY(phi=self.gamma, wires=[i])
