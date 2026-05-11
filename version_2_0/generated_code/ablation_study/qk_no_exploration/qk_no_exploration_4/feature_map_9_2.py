import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence, List, Tuple, Dict
import math


class IPQBL2GPMCZZv2FeatureMap(BaseFeatureMap):
    """IPQ-BL2-GP-MCZZ v2.0 (Finite-M Certified & Projector-Hardened).

    Interleaved single-qubit phase quadrature banks (Z/Y) with Golomb-permuted indexing
    and multi-scale ZZ data-driven couplings. Deterministic Box∩L2 calibration via
    clip-then-scale (fast) with exact bisection solver available.

    Args:
        n_qubits (int): number of qubits
        theta_rms_target (float, optional): target RMS per-qubit rotation (rad). Defaults to 0.25.
        theta_max (float, optional): per-row hard angle cap used in box constraint (rad). Defaults to 3.6.
        delta_cert (float, optional): failure prob used in alpha_Q cap. Defaults to 1e-3.
        use_exact_projector (bool, optional): exact Box∩L2 via bisection if True, else clip-then-scale. Defaults to False.
        k_list (Sequence[int], optional): ZZ supports. Defaults to (2, 8, 20).
        eta_zz_scale (float, optional): relative ZZ strength vs. singles (0..1). Defaults to 0.6.
        gamma_x (float, optional): constant RX entangler per layer (rad). Defaults to 0.08.
        gamma_y (float, optional): constant RY entangler per layer (rad). Defaults to 0.08.
        use_cz_ring (bool, optional): add a static CZ ring per layer. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        theta_rms_target: float = 0.25,
        theta_max: float = 3.6,
        delta_cert: float = 1e-3,
        use_exact_projector: bool = False,
        k_list: Optional[Sequence[int]] = None,
        eta_zz_scale: float = 0.6,
        gamma_x: float = 0.08,
        gamma_y: float = 0.08,
        use_cz_ring: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.M: int = 80  # data dimension after PCA
        self.theta_rms_target: float = float(theta_rms_target)
        self.theta_max: float = float(theta_max)
        self.delta_cert: float = float(delta_cert)
        self.use_exact_projector: bool = bool(use_exact_projector)
        self.k_list: Sequence[int] = tuple(k_list) if k_list is not None else (2, 8, 20)
        self.eta_zz_scale: float = float(eta_zz_scale)
        self.gamma_x: float = float(gamma_x)
        self.gamma_y: float = float(gamma_y)
        self.use_cz_ring: bool = bool(use_cz_ring)

        # Encoding depth: N_enc = 2 * L0 with L0 = ceil(M / n)
        self.L0: int = int(np.ceil(self.M / max(1, self.n_qubits)))
        self.N_enc: int = 2 * self.L0

        # Hadamard bank (Sylvester) and sign patterns; use size >= 80
        self._H_dim: int = 1 << int(np.ceil(np.log2(max(self.M, 128))))  # 128
        self._H: np.ndarray = self._hadamard(self._H_dim)
        self._bank_rows: np.ndarray = self._H[:, : self.M] / np.sqrt(self.M)  # unit L2 rows in R^80

        # Row norms for box caps
        self._row_L1: float = float(np.sum(np.abs(self._bank_rows[0])))  # equals sqrt(M) for WH

        # Stride sequence: units modulo M (phi(80)=32). Deterministic list.
        self._strides: List[int] = self._units_mod(self.M)

        # Golomb-like offsets (greedy) length N_enc
        self._golomb_offsets: List[int] = self._greedy_golomb(self.N_enc)

        # Sign masks per layer from Hadamard rows (deterministic). Each is length M with +/-1.
        self._sigma_rows: List[np.ndarray] = [
            np.sign(self._bank_rows[(17 * l + 31) % self._H_dim]).astype(np.float64) for l in range(self.N_enc)
        ]

        # Calibration: alpha_Q and per-row box
        # alpha_Q = 1/(2*sqrt(2)*sqrt(-ln(delta/2)))
        self._alpha_Q: float = float(1.0 / (2.0 * np.sqrt(2.0) * np.sqrt(-np.log(max(1e-18, self.delta_cert / 2.0)))))
        self._alpha_L1_cap: float = float(self.theta_max / (np.pi * max(1e-12, self._row_L1)))
        self._alpha_box: float = float(min(self._alpha_L1_cap, self._alpha_Q))

        # Target RMS calibration -> alpha_avg and per-layer L2 radius R_target
        # theta_RMS ~ 2*pi*alpha*sqrt(1/12) = 1.8138 * alpha
        self._alpha_avg: float = float(self.theta_rms_target / 1.8138)
        self._R_target: float = float(self._alpha_avg * np.sqrt(self.n_qubits))  # per-layer/channel radius

        # Final per-qubit alpha after Box∩L2 projector (deterministic)
        hat_vec = np.full(self.n_qubits, self._alpha_box, dtype=np.float64)
        self._alpha_vec: np.ndarray = self._project_box_l2(
            hat=hat_vec, u_box=self._alpha_box, R=self._R_target, exact=self.use_exact_projector
        )

        # ZZ coefficients per support k (deterministic): base from singles scaled by eta_zz_scale, box per k
        self._beta_by_k: Dict[int, float] = {}
        for k in self.k_list:
            beta_box_k = float(min(self.theta_max / (np.pi * np.sqrt(k)), self._alpha_Q))
            beta_target = float(self.eta_zz_scale * self._alpha_avg)
            hat_beta = np.full(self.n_qubits, min(beta_box_k, beta_target), dtype=np.float64)
            beta_vec = self._project_box_l2(
                hat=hat_beta, u_box=beta_box_k, R=self._R_target * self.eta_zz_scale, exact=self.use_exact_projector
            )
            # use per-qubit-uniform value (all entries equal by symmetry)
            self._beta_by_k[int(k)] = float(beta_vec[0])

    # -------- helpers --------
    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1.0]], dtype=np.float64)
        H = IPQBL2GPMCZZv2FeatureMap._hadamard(n // 2)
        top = np.concatenate([H, H], axis=1)
        bot = np.concatenate([H, -H], axis=1)
        return np.concatenate([top, bot], axis=0)

    @staticmethod
    def _units_mod(m: int) -> List[int]:
        return [a for a in range(1, m) if math.gcd(a, m) == 1]

    @staticmethod
    def _greedy_golomb(L: int) -> List[int]:
        # Simple greedy Golomb-like construction (sufficient for small L)
        marks = [0]
        diffs = set()
        candidate = 1
        while len(marks) < L:
            ok = True
            for t in marks:
                d = abs(candidate - t)
                if d in diffs or d == 0:
                    ok = False
                    break
            if ok:
                for t in marks:
                    diffs.add(abs(candidate - t))
                marks.append(candidate)
            candidate += 1
        return marks

    def _row_vector(self, l: int, q: int, bank_shift: int) -> np.ndarray:
        # Deterministic index with stride and Golomb offset; decorrelate banks by shift
        stride = self._strides[l % len(self._strides)]
        offset = self._golomb_offsets[l] % self._H_dim
        idx = (stride * (q + offset) + bank_shift) % self._H_dim
        base = self._bank_rows[idx].copy()  # shape (M,)
        # sign flip modulation
        sigma = self._sigma_rows[l]
        vec = sigma * base
        # ensure unit L2
        return vec / np.linalg.norm(vec)

    def _matching_edges(self, l: int) -> List[Tuple[int, int]]:
        # Edge-colored ring matching: alternate pairing offsets
        edges: List[Tuple[int, int]] = []
        n = self.n_qubits
        if n < 2:
            return edges
        start = l % 2
        for a in range(start, n - 1, 2):
            edges.append((a, a + 1))
        if (n % 2 == 0) and start == 1:
            # even n, odd start leaves last wire unmatched; wrap with (n-1,0)
            edges[-1] = (n - 1, 0)
        elif (n % 2 == 1) and start == 1:
            # odd n, add wrap edge
            edges.append((n - 1, 0))
        return edges

    def _build_h_vec(self, l: int, edge_id: int, k: int) -> np.ndarray:
        # k-sparse vector with +/-1/sqrt(k) on selected coordinates (deterministic)
        h = np.zeros(self.M, dtype=np.float64)
        stride = self._strides[(l + edge_id) % len(self._strides)]
        offset = (self._golomb_offsets[l] + 7 * edge_id) % self.M
        sigma = self._sigma_rows[l]
        idx = offset
        count = 0
        visited = set()
        while count < k:
            if idx not in visited:
                s = 1.0 if sigma[idx] >= 0.0 else -1.0
                h[idx] = s / np.sqrt(k)
                visited.add(idx)
                count += 1
            idx = (idx + stride) % self.M
        return h  # unit L2 by construction

    @staticmethod
    def _project_box_l2(hat: np.ndarray, u_box: float, R: float, exact: bool) -> np.ndarray:
        # Nonnegative Box∩L2 projection: a = argmin ||a-hat|| s.t. 0<=a<=u_box, ||a||_2<=R
        v = np.minimum(hat, u_box)
        nv = float(np.linalg.norm(v))
        if nv <= R + 1e-12:
            return v
        if not exact:
            return (R / max(1e-12, nv)) * v
        # exact via bisection on lambda for scaled-and-clipped vector
        lam_lo, lam_hi = 0.0, 1e6
        for _ in range(60):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            cand = np.minimum(u_box, hat / (1.0 + lam_mid))
            nrm = float(np.linalg.norm(cand))
            if nrm > R:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
        cand = np.minimum(u_box, hat / (1.0 + lam_hi))
        return cand

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the IPQ-BL2-GP-MCZZ v2.0 feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare centered feature vector x' in [-0.5, 0.5]
        x_arr = x.astype(np.float64) if isinstance(x, np.ndarray) else np.array(x, dtype=np.float64)
        x_c = x_arr - 0.5

        # Initial global Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Interleaved encoding layers
        for l in range(self.N_enc):
            is_z_bank = (l % 2 == 0)
            # Bank shift to decorrelate Z/Y (use quarter-period shifts in Hadamard index space)
            bank_shift = 0 if is_z_bank else (self._H_dim // 4)

            # Single-qubit encoders
            for q in range(self.n_qubits):
                r_vec = self._row_vector(l=l, q=q, bank_shift=bank_shift)
                dot = float(np.dot(r_vec, x_c))
                angle = 2.0 * np.pi * float(self._alpha_vec[q]) * dot
                if is_z_bank:
                    qml.RZ(phi=angle, wires=q)
                else:
                    qml.RY(phi=angle, wires=q)

            # Multi-scale ZZ couplings on a disjoint matching
            edges = self._matching_edges(l)
            for k in self.k_list:
                beta_k = self._beta_by_k[int(k)]
                if beta_k == 0.0:
                    continue
                for eid, (i, j) in enumerate(edges):
                    h_vec = self._build_h_vec(l=l, edge_id=eid, k=int(k))
                    phi = 2.0 * np.pi * beta_k * float(np.dot(h_vec, x_c))
                    qml.IsingZZ(phi=phi, wires=[i, j])

            # Optional static CZ ring
            if self.use_cz_ring and self.n_qubits > 1:
                for q in range(self.n_qubits):
                    qml.CZ(wires=[q, (q + 1) % self.n_qubits])

            # Small constant entanglers per wire
            for q in range(self.n_qubits):
                qml.RX(phi=self.gamma_x, wires=q)
                qml.RY(phi=self.gamma_y, wires=q)

        # Final global Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
