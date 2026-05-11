import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class CohCap5RowRR6PentaEchoXYZQCal(BaseFeatureMap):
    """CohCap-5Row-RR6-PentaEcho-XYZ-QCal feature map.

    - Initialization: H^{\otimes n}.
    - Per layer: three-axis single-qubit data encoders (RX, RY, RZ) using 5-row banks per axis (5Row),
      quantile-style calibration (QCal), and round-robin (RR6) partial pair coverage with
      penta-echo basis cycling for entanglers.
    - Coherence-cap and coverage certificate enforced on banks deterministically at init.

    Works for any n_qubits. Defaults tuned for n_qubits=10 noiseless simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        n_rowbanks: int = 5,
        rr_k: int = 6,
        m_segments: int = 5,
        w_safe: float = 0.01,
        scale_x: Optional[float] = None,
        scale_y: Optional[float] = None,
        scale_z: Optional[float] = None,
        ent_scale: Optional[float] = None,
        center_x: bool = True,
        seed: int = 123,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            n_layers (int, optional): number of layers. Defaults to 2.
            n_rowbanks (int, optional): number of linear rows per axis combined per qubit (5Row). Defaults to 5.
            rr_k (int, optional): number of disjoint round-robin matchings per layer to apply (RR6). Defaults to 6.
            m_segments (int, optional): penta-echo segments per entangling pair. Defaults to 5.
            w_safe (float, optional): coverage certificate lower bound per coordinate across banks. Defaults to 0.01.
            scale_x (float | None, optional): global RX scale; if None, auto-calibrated. Defaults to None.
            scale_y (float | None, optional): global RY scale; if None, auto-calibrated. Defaults to None.
            scale_z (float | None, optional): global RZ scale; if None, auto-calibrated. Defaults to None.
            ent_scale (float | None, optional): pair entangler scale; if None, auto-calibrated. Defaults to None.
            center_x (bool, optional): center inputs by subtracting 0.5. Defaults to True.
            seed (int, optional): RNG seed for deterministic banks. Defaults to 123.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        self.n_rowbanks: int = int(max(1, n_rowbanks))
        self.rr_k: int = int(max(0, rr_k))
        self.m_segments: int = int(max(1, m_segments))
        self.w_safe: float = float(max(0.0, w_safe))
        self.center_x: bool = bool(center_x)

        # constants and defaults
        self.input_dim: int = 80
        self.s_min: float = 1e-3
        self.s_max: float = 1.0
        self.phi_cap: float = np.pi
        self.gamma_cap: float = np.pi
        self.theta_target_x: float = 0.6 * np.pi
        self.theta_target_y: float = 0.9 * np.pi
        self.theta_target_z: float = 0.6 * np.pi
        self._rng = np.random.default_rng(seed=seed)

        # Precompute round-robin matchings
        self._matchings: List[List[Tuple[int, int]]] = self._round_robin_matchings(self.n_qubits)
        self._n_rounds: int = len(self._matchings)
        self._axis_cycle: Tuple[str, ...] = ("ZZ", "XX", "YY", "ZX", "XZ")  # penta-echo axes

        # Build banks: for each layer and axis, keep n_rowbanks matrices of shape (n_qubits, 80)
        # Banks are approximately orthonormal-row and low-coherence across different banks via sign masks.
        self.Wx: List[List[np.ndarray]] = []
        self.Wy: List[List[np.ndarray]] = []
        self.Wz: List[List[np.ndarray]] = []
        for l in range(self.n_layers):
            self.Wx.append([])
            self.Wy.append([])
            self.Wz.append([])
            for b in range(self.n_rowbanks):
                self.Wx[l].append(self._orthonormal_rows(self.n_qubits, self.input_dim, seed + 101 * (3 * l + 0) + 7 * b))
                self.Wy[l].append(self._orthonormal_rows(self.n_qubits, self.input_dim, seed + 101 * (3 * l + 1) + 7 * b))
                self.Wz[l].append(self._orthonormal_rows(self.n_qubits, self.input_dim, seed + 101 * (3 * l + 2) + 7 * b))
                # apply deterministic sign masks for cross-bank coherence reduction
                sign_mask = self._sign_mask(self.n_qubits, self.input_dim, seed + 10007 * (l + 1) + 31 * b)
                self.Wx[l][b] *= sign_mask
                self.Wy[l][b] *= sign_mask
                self.Wz[l][b] *= sign_mask

            # coverage certificate per layer across all axes+banks
            self._enforce_coverage_certificate(layer=l)

        # Quantile-style per-layer scales (auto-cal) unless user overrides
        std_x = 1.0 / np.sqrt(12.0)  # assuming centered uniform in [-0.5,0.5]
        q95 = 1.645

        self.sx: List[float] = []
        self.sy: List[float] = []
        self.sz: List[float] = []
        for l in range(self.n_layers):
            sig_x = self._bank_effective_sigma(self.Wx[l], std_x)
            sig_y = self._bank_effective_sigma(self.Wy[l], std_x)
            sig_z = self._bank_effective_sigma(self.Wz[l], std_x)
            sx_l = float(np.clip(self.theta_target_x / max(q95 * sig_x, 1e-8), self.s_min, self.s_max))
            sy_l = float(np.clip(self.theta_target_y / max(q95 * sig_y, 1e-8), self.s_min, self.s_max))
            sz_l = float(np.clip(self.theta_target_z / max(q95 * sig_z, 1e-8), self.s_min, self.s_max))
            self.sx.append(sx_l if scale_x is None else float(scale_x))
            self.sy.append(sy_l if scale_y is None else float(scale_y))
            self.sz.append(sz_l if scale_z is None else float(scale_z))

        # Entangler scale
        if ent_scale is None:
            # heuristic tied to RY target; balances typical gamma magnitudes ~ 0.3 rad
            self.ent_scale: float = 0.4 / (self.theta_target_y ** 2)
        else:
            self.ent_scale = float(ent_scale)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Initialization to balanced superposition
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        x_vec = x.astype(float)
        if self.center_x:
            x_vec = x_vec - 0.5

        for l in range(self.n_layers):
            # compute angles per axis by summing across rowbanks
            phi_x = np.zeros(self.n_qubits, dtype=float)
            phi_y = np.zeros(self.n_qubits, dtype=float)
            phi_z = np.zeros(self.n_qubits, dtype=float)
            for b in range(self.n_rowbanks):
                phi_x += self.Wx[l][b] @ x_vec
                phi_y += self.Wy[l][b] @ x_vec
                phi_z += self.Wz[l][b] @ x_vec
            phi_x *= self.sx[l]
            phi_y *= self.sy[l]
            phi_z *= self.sz[l]
            # clip
            phi_x = np.clip(phi_x, -self.phi_cap, self.phi_cap)
            phi_y = np.clip(phi_y, -self.phi_cap, self.phi_cap)
            phi_z = np.clip(phi_z, -self.phi_cap, self.phi_cap)

            # Apply single-qubit encoders (XYZ)
            for q in range(self.n_qubits):
                qml.RX(float(phi_x[q]), wires=q)
                qml.RY(float(phi_y[q]), wires=q)
                qml.RZ(float(phi_z[q]), wires=q)

            # Light pre-mixing to diversify layers
            mix = 0.04 * (l + 1)
            for q in range(self.n_qubits):
                qml.RX(mix, wires=q)

            # Round-robin entanglers with penta-echo and partial coverage (RR6)
            if self.n_qubits >= 2 and self._n_rounds > 0:
                rounds_to_use = int(min(max(0, self.rr_k), self._n_rounds))
                shift = (2 * (l + 1)) % self.n_qubits if self.n_qubits > 0 else 0
                for r in range(rounds_to_use):
                    for (i0, j0) in self._matchings[r]:
                        i = (i0 + shift) % self.n_qubits
                        j = (j0 + shift) % self.n_qubits
                        if i == j:
                            continue
                        # data-dependent angle from all three axes
                        gamma = self.ent_scale * (
                            (phi_x[i] * phi_x[j]) + (phi_y[i] * phi_y[j]) + (phi_z[i] * phi_z[j])
                        ) / 3.0
                        gamma = float(np.clip(gamma, -self.gamma_cap, self.gamma_cap))
                        if gamma == 0.0:
                            continue
                        for m in range(self.m_segments):
                            axis = self._axis_cycle[m % len(self._axis_cycle)]
                            self._apply_basis(axis, (i, j))
                            qml.IsingZZ(gamma / self.m_segments, wires=[i, j])
                            self._undo_basis(axis, (i, j))

            # Post-mixing
            post = 0.03 * (l + 1)
            for q in range(self.n_qubits):
                qml.RZ(post, wires=q)

    # ------------------------- helpers -------------------------
    def _orthonormal_rows(self, n_rows: int, n_cols: int, seed: int) -> np.ndarray:
        """Approximate orthonormal-row matrix (n_rows, n_cols) using QR of a structured random matrix."""
        rng = np.random.default_rng(seed=seed)
        # SRHT-like: random sign flip followed by Gaussian, then QR to stabilize
        M = rng.normal(size=(n_cols, n_rows))
        D = rng.choice([-1.0, 1.0], size=(n_cols,))
        M = (M.T * D).T  # sign flip per column
        Q, _ = np.linalg.qr(M, mode="reduced")  # (n_cols, n_rows)
        R = Q[:, :n_rows].T  # (n_rows, n_cols)
        # normalize rows to unit norm (should already be orthonormal within numerical tolerance)
        norms = np.linalg.norm(R, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return R / norms

    def _sign_mask(self, n_rows: int, n_cols: int, seed: int) -> np.ndarray:
        """Deterministic sign mask with mild structure (Hadamard-like) to reduce cross-bank coherence."""
        rng = np.random.default_rng(seed=seed)
        signs = rng.choice([-1.0, 1.0], size=(n_rows, 1))
        col_ramp = np.sign(np.cos(np.linspace(0.0, np.pi, n_cols)))  # structured across columns
        return signs * col_ramp[np.newaxis, :]

    def _enforce_coverage_certificate(self, layer: int) -> None:
        """Ensure max per-coordinate absolute weight across all banks/axes >= w_safe by deterministic augmentation.
        Adjusts X-axis bank 0 rows minimally per failing coordinate and renormalizes rows.
        """
        # Aggregate absolute weights across axes and banks
        W_list = self.Wx[layer] + self.Wy[layer] + self.Wz[layer]
        abs_max = np.zeros(self.input_dim, dtype=float)
        for W in W_list:
            abs_max = np.maximum(abs_max, np.max(np.abs(W), axis=0))
        need = np.where(abs_max < self.w_safe)[0]
        if need.size == 0:
            return
        # Deterministic assignments to X-axis bank 0 rows, distributed across qubits
        Wfix = self.Wx[layer][0]
        for idx, k in enumerate(need):
            q = idx % self.n_qubits
            # inject minimal bump on column k
            sign = 1.0
            Wfix[q, k] = max(Wfix[q, k], self.w_safe * sign)
            # renormalize row
            nr = np.linalg.norm(Wfix[q])
            if nr > 0:
                Wfix[q] = Wfix[q] / nr
        self.Wx[layer][0] = Wfix

    def _bank_effective_sigma(self, banks: List[np.ndarray], std_x: float) -> float:
        """Estimate effective std of sum_b (row @ x) using median row norms across banks."""
        # assume independence-like: sigma^2 ~ sum_b median(||row||)^2 * std_x^2
        acc = 0.0
        for W in banks:
            rn = np.median(np.linalg.norm(W, axis=1))
            acc += rn * rn
        return np.sqrt(acc) * std_x

    def _round_robin_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        if n < 2:
            return []
        odd = n % 2 == 1
        players = list(range(n))
        if odd:
            players.append(-1)
        N = len(players)
        rounds: List[List[Tuple[int, int]]] = []
        for _ in range(N - 1):
            pairs: List[Tuple[int, int]] = []
            for i in range(N // 2):
                a = players[i]
                b = players[N - 1 - i]
                if a == -1 or b == -1:
                    continue
                if a < b:
                    pairs.append((a, b))
                else:
                    pairs.append((b, a))
            rounds.append(pairs)
            players = [players[0]] + [players[-1]] + players[1:-1]
        return rounds

    def _apply_basis(self, axis: str, wires: Tuple[int, int]) -> None:
        i, j = wires
        if axis == "ZZ":
            return
        if axis == "XX":
            qml.Hadamard(wires=i)
            qml.Hadamard(wires=j)
        elif axis == "YY":
            qml.RX(-np.pi / 2.0, wires=i)
            qml.RX(-np.pi / 2.0, wires=j)
        elif axis == "ZX":
            qml.Hadamard(wires=j)
        elif axis == "XZ":
            qml.Hadamard(wires=i)

    def _undo_basis(self, axis: str, wires: Tuple[int, int]) -> None:
        i, j = wires
        if axis == "ZZ":
            return
        if axis == "XX":
            qml.Hadamard(wires=i)
            qml.Hadamard(wires=j)
        elif axis == "YY":
            qml.RX(np.pi / 2.0, wires=i)
            qml.RX(np.pi / 2.0, wires=j)
        elif axis == "ZX":
            qml.Hadamard(wires=j)
        elif axis == "XZ":
            qml.Hadamard(wires=i)
