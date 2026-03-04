import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleSkipInterleavedGlobalFusionMapV6(BaseFeatureMap):
    """
    Triple Skip Interleaved Global Fusion Map v6

    This feature map encodes an 80-dimensional input vector onto a 10-qubit system by splitting the input into 8 layers, each processing 10 features.
    In each layer, the following sequence of operations is applied:
      1. Pre-skip Stage: Apply RX(δ * x) on each qubit to immediately inject the raw input data.
      2. First Mini Rotation Block: Apply RX(α * x) followed by RZ(β * x) on each qubit to start fixed, linear feature encoding.
      3. First Mid-Skip Injection: Apply RX(κ * x) on each qubit to reinforce the initial signal.
      4. Local Entanglement Block: Create a CZ ring connecting neighboring qubits (with wrap-around) to capture short-range correlations.
      5. Second Mini Rotation Block: Apply RY(θ * x) and a phase rotation Rφ implemented as PhaseShift(λ * x) on each qubit to encode higher-order interactions.
      6. Second Mid-Skip Injection: Apply RX(κ' * x) on each qubit to further reinforce the raw data before global coupling.
      7. Global Entanglement Block: Apply all-to-all CZ gates between every pair of qubits to aggregate long-range correlations.
      8. Terminal RX Skip: Apply RX(μ * x) on each qubit to reintroduce the original data and consolidate the encoding.

    The overall unitary for each layer is defined as:
      U_layer = [⊗ RX(μ * x)] · U_global · [⊗ RX(κ' * x)] · [⊗ (RY(θ * x) · Rφ(λ * x))] · [⊗ RX(κ * x)] · [⊗ (RZ(β * x) · RX(α * x))] · [⊗ RX(δ * x)]
    with U_global being an all-to-all CZ entanglement and U_local (embedded in the sequence as a CZ ring) capturing local interactions.

    Expected input dimension: reps * n_qubits (default 8 * 10 = 80).
    """

    def __init__(self, n_qubits: int, delta: float = 0.5, alpha: float = 0.5, beta: float = 0.5,
                 kappa: float = 0.5, theta: float = 0.5, lam: float = 0.5,
                 kappa_prime: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Triple Skip Interleaved Global Fusion Map v6.

        Args:
            n_qubits (int): Number of qubits. For execution on a 10-qubit simulator, n_qubits should be 10.
            delta (float, optional): Scaling factor for the pre-skip RX rotation. Default is 0.5.
            alpha (float, optional): Scaling factor for the RX rotation in the first mini rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ rotation in the first mini rotation block. Default is 0.5.
            kappa (float, optional): Scaling factor for the first mid-skip RX injection. Default is 0.5.
            theta (float, optional): Scaling factor for the RY rotation in the second mini rotation block. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift (Rφ rotation) in the second mini rotation block. Default is 0.5.
            kappa_prime (float, optional): Scaling factor for the second mid-skip RX injection. Default is 0.5.
            mu (float, optional): Scaling factor for the terminal RX skip rotation. Default is 0.5.
            reps (int, optional): Number of layers. The input dimension must be reps * n_qubits (default 8 * 10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta
        self.alpha: float = alpha
        self.beta: float = beta
        self.kappa: float = kappa
        self.theta: float = theta
        self.lam: float = lam
        self.kappa_prime: float = kappa_prime
        self.mu: float = mu
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Triple Skip Interleaved Global Fusion Map v6.

        The input vector of shape (reps * n_qubits,) is divided into layers. In each layer, the following operations are applied sequentially:
          1. Pre-skip Injection: For each qubit, apply RX(δ * x) to immediately inject the raw data.
          2. First Mini Rotation Block: For each qubit, apply RX(α * x) followed by RZ(β * x) for initial feature encoding.
          3. First Mid-Skip Injection: For each qubit, apply RX(κ * x) to reinforce the signal.
          4. Local Entanglement: Create a CZ ring by applying CZ between each qubit and its adjacent neighbor (with wrap-around) to capture short-range correlations.
          5. Second Mini Rotation Block: For each qubit, apply RY(θ * x) and then a PhaseShift(λ * x) (serving as Rφ) to encode higher-order interactions.
          6. Second Mid-Skip Injection: For each qubit, apply RX(κ' * x) to further reintroduce the raw data before long-range coupling.
          7. Global Entanglement: Apply all-to-all CZ gates between every pair of qubits to capture long-range correlations.
          8. Terminal Skip Injection: For each qubit, apply RX(μ * x) to conclusively reinforce the initial data.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each feature should be normalized to the range [0.0, 1.0].
        """
        # Check that the input dimension matches the expected dimensions
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        # Process each of the layers sequentially
        for layer in range(self.reps):
            start = layer * self.n_qubits

            # 1. Pre-skip Injection: RX(δ * x) on each qubit
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.delta * x[start + qubit], wires=[qubit])

            # 2. First Mini Rotation Block: RX(α * x) then RZ(β * x) on each qubit
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.alpha * x[start + qubit], wires=[qubit])
                qml.RZ(phi=self.beta * x[start + qubit], wires=[qubit])

            # 3. First Mid-Skip Injection: RX(κ * x) on each qubit
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.kappa * x[start + qubit], wires=[qubit])

            # 4. Local Entanglement Block: CZ ring (each qubit with its neighbor, with wrap-around)
            for qubit in range(self.n_qubits):
                partner = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, partner])

            # 5. Second Mini Rotation Block: RY(θ * x) then PhaseShift(λ * x) on each qubit
            for qubit in range(self.n_qubits):
                qml.RY(phi=self.theta * x[start + qubit], wires=[qubit])
                qml.PhaseShift(phi=self.lam * x[start + qubit], wires=[qubit])

            # 6. Second Mid-Skip Injection: RX(κ' * x) on each qubit
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.kappa_prime * x[start + qubit], wires=[qubit])

            # 7. Global Entanglement Block: Apply all-to-all CZ gates between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 8. Terminal Skip Injection: RX(μ * x) on each qubit
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.mu * x[start + qubit], wires=[qubit])
