import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, List


class HPMTv6RobustFeatureMap(BaseFeatureMap):
    """HPMT‑v6‑Robust: Canonical HIS with deterministic offsets and mixed U_M structure.

    Key elements implemented (logical, simulator-friendly):
    - Linear encoding with fixed strength kappa and multi-tone scalings s_b.
    - Deterministic canonical index permutation Π and fixed offset permutation P_offset.
    - Two motion patterns for U_M: even blocks use brickwork CNOTs; odd blocks use butterfly‑lite strides.
    - Entangling layer E_b via CZ brickwork with parity-dependent offset.

    Defaults target high accuracy for Q=10 on noiseless simulators.

    Args:
        n_qubits (int): number of qubits Q.
        B (Optional[int], optional): number of encoding blocks. If None, computed from coverage_C.
            Defaults to None.
        coverage_C (float, optional): coverage constant for automatic B: B = ceil(C*80/(3Q)).
            Defaults to 2.0.
        kappa (Optional[float], optional): base encoding strength. If None, uses pi/2.
            Defaults to None.
        schedule_mode (str, optional): 'canonical' (fixed permutation offsets) or 'lcg'.
            Defaults to 'canonical'.
    """

    def __init__(
        self,
        n_qubits: int,
        B: Optional[int] = None,
        coverage_C: float = 2.0,
        kappa: Optional[float] = None,
        schedule_mode: str = "canonical",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage_C: float = float(coverage_C)
        self.schedule_mode: str = str(schedule_mode).lower()
        self.kappa: float = float(np.pi / 2.0 if kappa is None else kappa)

        # logical feature-space size after PCA
        self._F: int = 80

        # block count
        if B is None:
            # B = ceil(C * 80 / (3Q))
            self.B: int = int(np.ceil(self.coverage_C * self._F / (3.0 * max(1, self.n_qubits))))
        else:
            self.B = int(B)
        if self.B < 1:
            self.B = 1

        # multi-tone scalings (cycled)
        phi_const = (1.0 + np.sqrt(5.0)) / 2.0
        self._s_cycle = np.array([1.0, 1.0 / np.sqrt(2.0), 0.5, 1.0 / phi_const, 1.0 / np.pi], dtype=float)

        # canonical virtual base permutation Π and fixed offset permutation P_offset
        self._pi_seed = 20250101
        self._po_seed = 20250202
        self._Pi: np.ndarray = self._fisher_yates_perm(n=self._F, seed=self._pi_seed)
        self._P_offset: np.ndarray = self._fisher_yates_perm(n=self._F, seed=self._po_seed)

        # LCG fallback parameters (full-period mod 80)
        self._lcg_m: int = 80
        self._lcg_a: int = 21
        self._lcg_c: int = 1
        self._lcg_seed1: int = 7
        self._lcg_seed2: int = 37

    # ----------------------------- core circuit ----------------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        F = self._F

        # normalize features to [-1, 1] for stable angle ranges
        x = np.asarray(x, dtype=float)
        x = 2.0 * x - 1.0

        for b in range(1, self.B + 1):
            s_b = float(self._s_cycle[(b - 1) % len(self._s_cycle)])
            d1_b, d2_b = self._offsets(b)
            o_b = (11 * b) % F

            # Rightmost part: A_{b,q}(kappa*s_b*x_sigma) then RZ(kappa*s_b*x_tau)
            for q in range(Q):
                # A_b(q) = Π((o_b + 7q) mod 80)
                a_idx = self._Pi[(o_b + 7 * q) % F]
                sigma_idx = int(a_idx)
                tau_idx = int((a_idx + d1_b) % F)
                phi_sigma = self.kappa * s_b * float(x[sigma_idx])
                phi_tau = self.kappa * s_b * float(x[tau_idx])

                if ((b + q) % 2) == 0:
                    qml.RX(phi=phi_sigma, wires=q)
                else:
                    qml.RY(phi=phi_sigma, wires=q)
                qml.RZ(phi=phi_tau, wires=q)

            # U_M^{(b)} then RZ_tau2 then U_M^{(b)†}
            self._U_M_forward(b=b)
            for q in range(Q):
                a_idx = self._Pi[(o_b + 7 * q) % F]
                tau2_idx = int((a_idx + d2_b) % F)
                phi_tau2 = self.kappa * s_b * float(x[tau2_idx])
                qml.RZ(phi=phi_tau2, wires=q)
            self._U_M_inverse(b=b)

            # H^⊗Q, E_b (CZ brickwork), H^⊗Q
            for q in range(Q):
                qml.H(wires=q)
            self._E_b_cz(b=b)
            for q in range(Q):
                qml.H(wires=q)

    # --------------------------- building blocks --------------------------- #
    def _U_M_forward(self, b: int) -> None:
        """Apply U_M^{(b)} forward: even b -> brickwork; odd b -> butterfly‑lite."""
        if (b % 2) == 0:
            self._um_brickwork_forward()
        else:
            self._um_butterfly_forward()

    def _U_M_inverse(self, b: int) -> None:
        """Apply U_M^{(b)†} by reversing the corresponding gate order."""
        if (b % 2) == 0:
            self._um_brickwork_inverse()
        else:
            self._um_butterfly_inverse()

    def _um_brickwork_forward(self) -> None:
        Q = self.n_qubits
        # layer 1: even -> next
        for i in range(0, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        # layer 2: odd -> next
        for i in range(1, Q - 1, 2):
            qml.CNOT(wires=[i, i + 1])

    def _um_brickwork_inverse(self) -> None:
        Q = self.n_qubits
        # inverse applies layers in reverse order
        for i in range(Q - 2 - (Q + 1) % 2, 0, -2):  # reverse of odd layer indices
            qml.CNOT(wires=[i, i + 1])
        for i in range(Q - 3 - Q % 2, -1, -2):  # reverse of even layer indices
            qml.CNOT(wires=[i, i + 1])

    def _um_butterfly_forward(self) -> None:
        Q = self.n_qubits
        # stride-2 fanout
        for i in range(0, Q - 2):
            qml.CNOT(wires=[i, i + 2])
        # stride-4 fanout
        for i in range(0, Q - 4):
            qml.CNOT(wires=[i, i + 4])

    def _um_butterfly_inverse(self) -> None:
        Q = self.n_qubits
        # inverse: reverse second layer then first layer
        for i in range(Q - 5, -1, -1):
            qml.CNOT(wires=[i, i + 4])
        for i in range(Q - 3, -1, -1):
            qml.CNOT(wires=[i, i + 2])

    def _E_b_cz(self, b: int) -> None:
        """Parity-shifted CZ brickwork on a ring (wrap-around included)."""
        Q = self.n_qubits
        if Q <= 1:
            return
        offset = b % 2
        # nearest-neighbor pairs with offset, include ring wrap
        starts: List[int] = list(range(offset, Q - 1, 2))
        for i in starts:
            qml.CZ(wires=[i, i + 1])
        # optional wrap if parity leaves last edge uncovered
        if (Q % 2 == 1) and (offset == 1):
            qml.CZ(wires=[Q - 1, 0])

    # ----------------------------- scheduling ------------------------------ #
    def _offsets(self, b: int) -> Tuple[int, int]:
        F = self._F
        if self.schedule_mode == "lcg":
            # full-period LCG mod 80 for d1 and independent stream for d2
            x1 = self._lcg_advance(self._lcg_seed1, steps=b)
            x2 = self._lcg_advance(self._lcg_seed2, steps=b)
            d1 = int(x1 % F)
            d2 = int(x2 % F)
        else:
            # canonical fixed permutation offsets
            d1 = int(self._P_offset[b % F])
            # decorrelated second offset via shifted index in the same permutation
            d2 = int(self._P_offset[(b + 37) % F])
        return d1, d2

    # ------------------------- deterministic helpers ----------------------- #
    @staticmethod
    def _fisher_yates_perm(n: int, seed: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        arr = np.arange(n, dtype=int)
        for i in range(n - 1, 0, -1):
            j = int(rng.randint(0, i + 1))
            arr[i], arr[j] = arr[j], arr[i]
        return arr

    def _lcg_advance(self, x0: int, steps: int) -> int:
        # advance 'steps' times: X_{k+1} = (a X_k + c) mod m
        a, c, m = self._lcg_a, self._lcg_c, self._lcg_m
        x = x0 % m
        for _ in range(steps):
            x = (a * x + c) % m
        return int(x)
