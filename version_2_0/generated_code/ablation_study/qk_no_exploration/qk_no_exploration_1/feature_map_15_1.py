import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class XORTriadHDCTEC3FeatureMap(BaseFeatureMap):
    """XOR-Triad H/DCT + Single-Pass EC3 feature map.

    Implements a deterministic, width-agnostic feature map with:
      - Orthonormalized Walsh (polar factor) projection C in R^{80x80}
      - Round-robin Latin fill to balance per-qubit coverage across axes
      - Per-qubit deterministic low-5 representative permutation (triad-preserving)
      - Variance-invariant scaling: theta0(n) and beta(n) scale as sqrt(n/n_ref)
      - EC3 single-pass commuting entanglers per layer and an optional bus phase

    Args:
        n_qubits (int): number of qubits
        rho (float, optional): coverage multiplier controlling depth (L = ceil(rho*80/(3n))). Defaults to 1.2.
        theta_ref (float, optional): base encoding amplitude at n_ref. Defaults to np.pi/56.
        beta_ref (float, optional): bus-phase amplitude at n_ref. Defaults to 0.08*np.pi.
        n_ref (int, optional): reference qubit count for variance-invariant scaling. Defaults to 64.
        axis_weights (Tuple[float, float, float], optional): per-axis weights (Z, X, Y). Defaults to (1.0, 1.0, 1.0).
        use_input_hadamards (bool, optional): apply an initial layer of Hadamards. Defaults to True.
        include_bus (bool, optional): include small global bus phase per layer. Defaults to True.

    Note:
        - Input x must be shape (80,) with values in [0, 1].
        - The circuit contains no measurements; it only defines the state preparation feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        rho: float = 1.2,
        theta_ref: float = float(np.pi / 56.0),
        beta_ref: float = float(0.08 * np.pi),
        n_ref: int = 64,
        axis_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        use_input_hadamards: bool = True,
        include_bus: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.rho: float = float(rho)
        self.theta_ref: float = float(theta_ref)
        self.beta_ref: float = float(beta_ref)
        self.n_ref: int = int(n_ref)
        self.axis_weights: Tuple[float, float, float] = tuple(axis_weights)
        self.use_input_hadamards: bool = bool(use_input_hadamards)
        self.include_bus: bool = bool(include_bus)

        # derived parameters
        self.L: int = max(1, int(np.ceil(self.rho * 80.0 / (3.0 * max(1, self.n_qubits)))))
        self._axis_labels: Tuple[str, str, str] = ("Z", "X", "Y")

        # deterministic low-5 representatives (20 values)
        self._low5_reps: np.ndarray = np.arange(20, dtype=np.uint8)  # 0..19
        # build S_cols (80 indices) as triad orbits over two high bits (32, 64)
        self._triplets: List[Tuple[int, int, int]] = []  # tuples of (low5_rep_idx, b, c)
        S_cols_list: List[int] = []
        for i in range(20):
            for b in (0, 1):
                for c in (0, 1):
                    low5_val = int(self._low5_reps[i])
                    idx7 = (low5_val | (b << 5) | (c << 6))  # XOR == OR since disjoint bit-planes
                    S_cols_list.append(idx7)
                    self._triplets.append((i, b, c))
        self._S_cols: np.ndarray = np.array(S_cols_list, dtype=np.uint8)  # length 80

        # build orthonormal C in R^{80x80} via polar factor of restricted Walsh rows/cols
        self._C: np.ndarray = self._build_orthonormal_C(self._S_cols)

        # build round-robin Latin schedule over layers x axes x qubits, using 80 triplets
        self._schedule: List[List[List[Tuple[int, int, int]]]] = self._build_round_robin_schedule()

        # per-qubit deterministic permutation (low-5 rep index shift mod 20)
        # Using a 5-bit scramble constant and then mod 20 to stay within representatives.
        scramble_const: int = 0b10101  # 21
        self._mask_shifts: np.ndarray = np.array(
            [(((q % 32) ^ scramble_const) % 20) for q in range(self.n_qubits)], dtype=np.int64
        )

        # normalized bus vector (not used in C rows): choose DC vector
        self._v_bus: np.ndarray = np.ones(80, dtype=np.float64) / np.sqrt(80.0)

    def _build_orthonormal_C(self, S_cols: np.ndarray) -> np.ndarray:
        """Construct C = R_raw (R_raw^T R_raw)^{-1/2} using restricted Walsh rows/cols.

        Args:
            S_cols (np.ndarray): length-80 array of 7-bit indices used for columns and rows.
        Returns:
            np.ndarray: 80x80 orthonormal matrix C (rows orthonormal; C @ C.T = I).
        """
        # Parity LUT for 0..127 (7-bit)
        parity_lut = np.array([bin(v).count("1") & 1 for v in range(128)], dtype=np.uint8)

        def hadamard_row(i: int, cols: np.ndarray) -> np.ndarray:
            vals = parity_lut[np.bitwise_and(np.uint8(i), cols)]
            # (-1)^{parity}
            return 1.0 - 2.0 * vals.astype(np.float64)

        # Build R_raw (80x80), rows indexed by S_cols (deterministic), columns S_cols
        H_rows = np.stack([hadamard_row(int(r), S_cols) for r in S_cols], axis=0).astype(np.float64)
        R_raw = H_rows / np.sqrt(80.0)  # row norm == 1

        # Polar factor (right polar) for exact row-orthonormality: C = R (R^T R)^{-1/2}
        G = R_raw.T @ R_raw  # SPD 80x80
        # Eigen-decomposition for inverse square root
        evals, evecs = np.linalg.eigh(G)
        # numerical stability
        eps = 1e-12
        evals = np.clip(evals, eps, None)
        inv_sqrt = (evecs @ np.diag(evals ** (-0.5)) @ evecs.T)
        C = R_raw @ inv_sqrt
        return C.astype(np.float64)

    def _build_round_robin_schedule(self) -> List[List[List[Tuple[int, int, int]]]]:
        """Create round-robin Latin fill schedule mapping (layer, axis, qubit) -> triplet (i,b,c).

        Returns:
            List[List[List[Tuple[int,int,int]]]]: schedule[L][3][n_qubits] of triplets.
        """
        total_slots = 3 * self.n_qubits * self.L
        U = list(self._triplets)  # 80 unique triplets
        # repeat to fill slots deterministically
        V: List[Tuple[int, int, int]] = [U[k % len(U)] for k in range(total_slots)]

        schedule: List[List[List[Tuple[int, int, int]]]] = [
            [[None for _ in range(self.n_qubits)] for _ in range(3)] for _ in range(self.L)
        ]
        for k in range(total_slots):
            axis_idx = k % 3
            q = (k // 3) % self.n_qubits
            layer = k // (3 * self.n_qubits)
            schedule[layer][axis_idx][q] = V[k]
        return schedule

    def _theta0(self) -> float:
        return float(self.theta_ref * np.sqrt(self.n_qubits / max(1, self.n_ref)))

    def _beta(self) -> float:
        return float(self.beta_ref * np.sqrt(self.n_qubits / max(1, self.n_ref)))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center and linearly project
        xbar = (x.astype(np.float64) - 0.5).reshape(-1)
        # safety for unexpected shapes; only first 80 are used if longer
        if xbar.shape[0] != 80:
            xbar = xbar[:80] if xbar.shape[0] > 80 else np.pad(xbar, (0, 80 - xbar.shape[0]))
        y = self._C @ xbar  # 80-dim

        theta0 = self._theta0()
        beta = self._beta()
        wz, wx, wy = self.axis_weights

        # optional input Hadamards
        if self.use_input_hadamards:
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)

        # layers
        for ell in range(self.L):
            # data-dependent single-qubit rotations (Z, X, Y) per layer
            for q in range(self.n_qubits):
                mask_shift = int(self._mask_shifts[q])
                # Z, X, Y axes
                # axis 0: Z
                i0, b0, c0 = self._schedule[ell][0][q]
                low5_idx0 = (i0 + mask_shift) % 20
                row_idx0 = 4 * low5_idx0 + (b0 << 1) + c0
                angle_z = theta0 * wz * float(y[row_idx0])
                qml.RZ(phi=angle_z, wires=q)

                # axis 1: X
                i1, b1, c1 = self._schedule[ell][1][q]
                low5_idx1 = (i1 + mask_shift) % 20
                row_idx1 = 4 * low5_idx1 + (b1 << 1) + c1
                angle_x = theta0 * wx * float(y[row_idx1])
                qml.RX(phi=angle_x, wires=q)

                # axis 2: Y
                i2, b2, c2 = self._schedule[ell][2][q]
                low5_idx2 = (i2 + mask_shift) % 20
                row_idx2 = 4 * low5_idx2 + (b2 << 1) + c2
                angle_y = theta0 * wy * float(y[row_idx2])
                qml.RY(phi=angle_y, wires=q)

            # optional small global bus phase (use DC bus vector)
            if self.include_bus:
                phi_bus = beta * float(np.dot(self._v_bus, xbar))
                qml.RZ(phi=phi_bus, wires=0)

            # Single-pass EC3 entanglers (3 colored commuting CZ sublayers over a line)
            for color in range(3):
                for q in range(self.n_qubits - 1):
                    if (q % 3) == color:
                        qml.CZ(wires=[q, q + 1])
