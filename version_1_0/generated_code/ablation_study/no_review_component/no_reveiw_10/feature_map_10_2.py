import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StaggeredEnhancedResidualFusionMapV6(BaseFeatureMap):
    """
    Staggered Enhanced Residual Fusion Map v6

    This feature map encodes an 80-dimensional input vector onto a 10-qubit system by dividing the input
    into 8 layers (each of 10 features) and applying a series of rotations and entanglement operations in a
    staggered and residual architecture. The operations in each layer are applied in the following order:

    1. Pre-skip Injection: For each qubit, apply RX(ξ ⋅ δ ⋅ x) to encode the raw input data.
    2. First Mini Rotation Block: For each qubit, apply RX(ξ ⋅ α ⋅ x) followed by RZ(ξ ⋅ β ⋅ x).
    3. Local Entanglement Block (U_local): Apply a CZ ring connecting each qubit with its neighbor (wrap-around).
    4. Mid-skip Injection: For each qubit, apply RX(ξ ⋅ κ ⋅ x) to reintroduce the signal.
    5. Second Mini Rotation Block: For each qubit, apply RY(ξ ⋅ θ ⋅ x) followed by a phase rotation Rφ, implemented here as
       PhaseShift(ξ ⋅ λ ⋅ x), to encode higher-order interactions.
    6. Staggered Local Entanglement Block (U_local2): Apply a reversed connectivity CZ ring (each qubit with its predecessor).
    7. Global Entanglement Block (U_global): Apply all-to-all CZ gates between every pair of qubits to mix long-range correlations.
    8. Terminal Skip Injection: For each qubit, apply RX(ξ ⋅ μ ⋅ x) to finalize the encoding while preserving the original signal.

    An optional global scaling factor ξ (default 1.0) is applied to all rotation angles to mitigate signal attenuation
    and hardware noise.

    The expected input dimension is reps * n_qubits (default 8 * 10 = 80).
    """

    def __init__(self, n_qubits: int, xi: float = 1.0, delta: float = 0.5, alpha: float = 0.5, beta: float = 0.5,
                 kappa: float = 0.5, theta: float = 0.5, lam: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Staggered Enhanced Residual Fusion Map v6.

        Args:
            n_qubits (int): Number of qubits. For a 10-qubit simulator, n_qubits should be set to 10.
            xi (float, optional): Global scaling factor applied to all rotation angles. Default is 1.0.
            delta (float, optional): Scaling factor for the pre-skip RX rotation. Default is 0.5.
            alpha (float, optional): Scaling factor for the RX rotation in the first mini rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ rotation in the first mini rotation block. Default is 0.5.
            kappa (float, optional): Scaling factor for the mid-skip RX injection. Default is 0.5.
            theta (float, optional): Scaling factor for the RY rotation in the second mini rotation block. Default is 0.5.
            lam (float, optional): Scaling factor for the phase rotation (Rφ) in the second mini rotation block. Default is 0.5.
            mu (float, optional): Scaling factor for the terminal RX skip rotation. Default is 0.5.
            reps (int, optional): Number of layers. The input dimension must be reps * n_qubits (default 8 * 10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.xi: float = xi
        self.delta: float = delta
        self.alpha: float = alpha
        self.beta: float = beta
        self.kappa: float = kappa
        self.theta: float = theta
        self.lam: float = lam
        self.mu: float = mu
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Staggered Enhanced Residual Fusion Map v6.

        The input vector of shape (reps * n_qubits,) is partitioned into layers. In each layer, the following operations
        are applied sequentially:
          1. Pre-skip Injection: For each qubit, apply RX(ξ ⋅ δ ⋅ x) to encode the raw data.
          2. First Mini Rotation Block: For each qubit, apply RX(ξ ⋅ α ⋅ x) and then RZ(ξ ⋅ β ⋅ x).
          3. Local Entanglement (U_local): Apply a CZ ring connecting each qubit with its neighbor (with wrap-around).
          4. Mid-skip Injection: For each qubit, apply RX(ξ ⋅ κ ⋅ x) to mitigate information loss.
          5. Second Mini Rotation Block: For each qubit, apply RY(ξ ⋅ θ ⋅ x) and then a phase rotation via PhaseShift(ξ ⋅ lam ⋅ x).
          6. Staggered Local Entanglement (U_local2): Apply a reversed CZ ring (each qubit with its preceding neighbor).
          7. Global Entanglement (U_global): Apply all-to-all CZ gates between every pair of qubits.
          8. Terminal Skip Injection: For each qubit, apply RX(ξ ⋅ μ ⋅ x) to finalize the encoding.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each feature should be normalized to the range [0.0, 1.0].
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        # Process each layer sequentially
        for layer in range(self.reps):
            start = layer * self.n_qubits

            # 1. Pre-skip Injection: Apply RX(ξ * δ * x) on each qubit
            for qubit in range(self.n_qubits):
                angle = self.xi * self.delta * x[start + qubit]
                qml.RX(phi=angle, wires=[qubit])

            # 2. First Mini Rotation Block: Apply RX(ξ * α * x) then RZ(ξ * β * x) on each qubit
            for qubit in range(self.n_qubits):
                angle_rx = self.xi * self.alpha * x[start + qubit]
                angle_rz = self.xi * self.beta * x[start + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
                qml.RZ(phi=angle_rz, wires=[qubit])

            # 3. Local Entanglement Block (U_local): Create a CZ ring connecting each qubit to its neighbor (wrap-around)
            for qubit in range(self.n_qubits):
                partner = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, partner])

            # 4. Mid-skip Injection: Apply RX(ξ * κ * x) on each qubit
            for qubit in range(self.n_qubits):
                angle = self.xi * self.kappa * x[start + qubit]
                qml.RX(phi=angle, wires=[qubit])

            # 5. Second Mini Rotation Block: Apply RY(ξ * θ * x) then PhaseShift (as Rφ) with (ξ * lam * x) on each qubit
            for qubit in range(self.n_qubits):
                angle_ry = self.xi * self.theta * x[start + qubit]
                angle_phase = self.xi * self.lam * x[start + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
                qml.PhaseShift(phi=angle_phase, wires=[qubit])

            # 6. Staggered Local Entanglement Block (U_local2): Apply a reversed CZ ring (each qubit with its preceding neighbor)
            for qubit in range(self.n_qubits):
                partner = (qubit - 1) % self.n_qubits
                qml.CZ(wires=[partner, qubit])

            # 7. Global Entanglement Block (U_global): Apply all-to-all CZ gates between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 8. Terminal Skip Injection: Apply RX(ξ * μ * x) on each qubit
            for qubit in range(self.n_qubits):
                angle = self.xi * self.mu * x[start + qubit]
                qml.RX(phi=angle, wires=[qubit])
