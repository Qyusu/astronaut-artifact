import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class RIGRACEDEV3FeatureMap(BaseFeatureMap):
    """RI‑GRACE‑DE v3: Coverage‑Guaranteed, Symmetric‑Rotation Enhanced Orthogonal Bank.

    This feature map implements:
      - Coverage-guaranteed logical ring projection with deterministic patching
      - Expanded global Clifford basis for conjugated Z-encodings
      - Symmetric multi-qubit RX rotations
      - Hybrid circulant filter bank with deterministic per-channel scaling
      - Deterministic entangler hops (CZ rings)

    Works for any number of qubits; designed for n_qubits=10 and d=80 features.
    """

    def __init__(
        self,
        n_qubits: int,
        L_init: int | None = None,
        a: int = 1,
        theta_y: float = float(np.pi / 2),
        theta_z: float = float(np.pi / 2),
        theta_e: float = float(np.pi / 3),
        theta_sym: float = float(np.pi / 6),
        symmetric_period: int = 2,
        include_symmetric: bool = True,
    ) -> None:
        """Initialize RI‑GRACE‑DE v3.

        Args:
            n_qubits (int): number of qubits
            L_init (int | None, optional): initial number of layers before patching.
                Default ensures full coverage, ceil(d / n_qubits).
            a (int, optional): affine slope used in logical projection (must be coprime to d). Defaults to 1.
            theta_y (float, optional): base angle scale for RY channel. Defaults to pi/2.
            theta_z (float, optional): base angle scale for conjugated RZ channel. Defaults to pi/2.
            theta_e (float, optional): base angle scale for echo rotations. Defaults to pi/3.
            theta_sym (float, optional): base angle scale for symmetric RX. Defaults to pi/6.
            symmetric_period (int, optional): period for inserting symmetric rotations. Defaults to 2.
            include_symmetric (bool, optional): whether to include symmetric RX layers. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = n_qubits
        self.d: int = 80  # logical ring dimension (PCA-compressed inputs)

        # projection parameters
        self.a: int = a if math.gcd(a, self.d) == 1 else 1
        self.L_init: int = L_init if L_init is not None else int(math.ceil(self.d / max(1, n_qubits)))

        # angle caps / scales
        self.theta_y: float = float(theta_y)
        self.theta_z: float = float(theta_z)
        self.theta_e: float = float(theta_e)
        self.theta_sym: float = float(theta_sym)
        self.include_symmetric: bool = bool(include_symmetric)
        self.symmetric_period: int = max(1, int(symmetric_period))

        # deterministic global Clifford pool for basis changes
        self._basis_pool: List[str] = [
            "I",
            "H",
            "S",
            "Sdg",
            "HS",
            "HSdg",
            "Rx90",
            "Rxm90",
        ]

        # build hybrid circulant filter banks (deterministic)
        (
            self.z_bank,
            self.y_bank,
            self.e_bank,
            self.w_sym,
            self.z_scales,
            self.y_scales,
            self.e_scales,
            self.s_sym,
        ) = self._build_banks_and_scales()

        # layer multipliers (deterministic; can be tuned if needed)
        self.m_l: List[float] = [1.0 for _ in range(self.L_init)]

        # compute coverage-guaranteed offsets with deterministic patching
        self.offsets: List[int] = self._compute_layer_offsets()

        # primes for secondary entangler hop schedule (deterministic)
        self._prime_hops: List[int] = [3, 5, 7, 11, 13, 17, 19, 23, 29]

    # ------------------------ bank construction and scaling ------------------------
    def _build_banks_and_scales(
        self,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray, List[float], List[float], List[float], float]:
        d = self.d
        t = np.arange(d)

        # Fourier low+mid frequency modes (real cos/sin pairs)
        Kf = 8  # number of frequency indices (1..Kf)
        fourier: List[np.ndarray] = []
        for k in range(1, Kf + 1):
            c = np.cos(2.0 * np.pi * k * t / d)
            s = np.sin(2.0 * np.pi * k * t / d)
            if np.linalg.norm(c) > 0:
                fourier.append(c / np.linalg.norm(c))
            if np.linalg.norm(s) > 0:
                fourier.append(s / np.linalg.norm(s))

        # Stride-based Laplacian motifs (s in {1..5})
        laplacians: List[np.ndarray] = []
        for s in range(1, 6):
            v = np.zeros(d)
            v[0] = 2.0
            v[s % d] = -1.0
            v[(-s) % d] = -1.0
            nrm = np.linalg.norm(v)
            laplacians.append(v / (nrm if nrm > 0 else 1.0))

        # PCA proxies: uniform and first few DCT-like cosines
        Kp = 4
        pca_rows: List[np.ndarray] = []
        # uniform
        uni = np.ones(d)
        pca_rows.append(uni / np.linalg.norm(uni))
        # DCT-like (k=1..Kp-1)
        for k in range(1, Kp):
            v = np.cos(np.pi * (t + 0.5) * k / d)
            if np.linalg.norm(v) > 0:
                pca_rows.append(v / np.linalg.norm(v))

        # Boxcar windows (additional circulants)
        widths = [3, 5, 7]
        boxcars: List[np.ndarray] = []
        for w in widths:
            v = np.zeros(d)
            half = w // 2
            for off in range(-half, half + 1):
                v[off % d] = 1.0
            # zero-mean to avoid saturation; then normalize
            v = v - (np.sum(v) / d)
            nrm = np.linalg.norm(v)
            boxcars.append(v / (nrm if nrm > 0 else 1.0))

        # hybrid bank (order fixed, deterministic)
        hybrid_bank: List[np.ndarray] = fourier + laplacians + pca_rows + boxcars

        # choose per-channel banks (can overlap; deterministic selection)
        z_bank = hybrid_bank
        y_bank = laplacians + fourier  # emphasize differences + spectral
        e_bank = laplacians  # compact echo bank

        # symmetric global weight vector (deterministic): normalized uniform
        w_sym = np.ones(d)
        w_sym = w_sym / np.linalg.norm(w_sym)

        # deterministic per-channel scaling toward target median angle
        theta_target = 0.6 * np.pi
        z_scales = [self._channel_scale(u, self.theta_z, theta_target) for u in z_bank]
        y_scales = [self._channel_scale(u, self.theta_y, theta_target) for u in y_bank]
        e_scales = [self._channel_scale(u, self.theta_e, theta_target) for u in e_bank]
        s_sym = self._channel_scale(w_sym, self.theta_sym, theta_target)

        return z_bank, y_bank, e_bank, w_sym, z_scales, y_scales, e_scales, s_sym

    @staticmethod
    def _channel_scale(u: np.ndarray, theta_c: float, theta_target: float) -> float:
        # robust sigma estimate for u·x, x ~ i.i.d. U[0,1]
        l2 = float(np.linalg.norm(u))
        s_u = float(np.sum(u))
        var = (l2 ** 2) / 12.0
        mean = 0.5 * s_u
        sigma = math.sqrt(var + mean * mean)
        med_est = 0.6745 * sigma
        med_est = max(med_est, 1e-8)
        s = theta_target / (float(theta_c) * med_est)
        # clip to safe interval
        return float(min(2.0, max(0.5, s)))

    # ------------------------ coverage policy ------------------------
    def _compute_layer_offsets(self) -> List[int]:
        n = self.n_qubits
        d = self.d
        a = self.a
        L = self.L_init

        offsets: List[int] = []
        used: set[int] = set()

        # constructive choice b_l = (l * n) mod d
        for l in range(L):
            b = (l * n) % d
            offsets.append(b)
            for q in range(n):
                j = (a * q + b) % d
                used.add(j)

        if len(used) < d:
            missing = [j for j in range(d) if j not in used]
            # deterministic patching: append layers that start at blocks of missing indices
            r = 0
            while r < len(missing):
                b = missing[r]
                offsets.append(b)
                for q in range(n):
                    j = (a * q + b) % d
                    used.add(j)
                r += n

        return offsets

    # ------------------------ basis change utilities ------------------------
    def _apply_global_basis(self, tag: str) -> None:
        for w in range(self.n_qubits):
            if tag == "I":
                continue
            elif tag == "H":
                qml.Hadamard(wires=w)
            elif tag == "S":
                qml.S(wires=w)
            elif tag == "Sdg":
                qml.adjoint(qml.S)(wires=w)
            elif tag == "HS":
                qml.Hadamard(wires=w)
                qml.S(wires=w)
            elif tag == "HSdg":
                qml.Hadamard(wires=w)
                qml.adjoint(qml.S)(wires=w)
            elif tag == "Rx90":
                qml.RX(phi=float(np.pi / 2), wires=w)
            elif tag == "Rxm90":
                qml.RX(phi=float(-np.pi / 2), wires=w)

    def _undo_global_basis(self, tag: str) -> None:
        for w in range(self.n_qubits):
            if tag == "I":
                continue
            elif tag == "H":
                qml.Hadamard(wires=w)
            elif tag == "S":
                qml.S(wires=w)  # undo of Sdg
            elif tag == "Sdg":
                qml.adjoint(qml.S)(wires=w)  # undo of S
            elif tag == "HS":
                qml.adjoint(qml.S)(wires=w)
                qml.Hadamard(wires=w)
            elif tag == "HSdg":
                qml.S(wires=w)
                qml.Hadamard(wires=w)
            elif tag == "Rx90":
                qml.RX(phi=float(-np.pi / 2), wires=w)
            elif tag == "Rxm90":
                qml.RX(phi=float(np.pi / 2), wires=w)

    # ------------------------ entanglers ------------------------
    def _cz_ring(self, hop: int) -> None:
        n = self.n_qubits
        hop = int(hop) % n
        if hop == 0:
            hop = 1
        # avoid duplicate CZ application
        seen = set()
        for i in range(n):
            j = (i + hop) % n
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            qml.CZ(wires=[a, b])

    def _hop_for_layer(self, l: int) -> int:
        if self.n_qubits <= 2:
            return 1
        h = self._prime_hops[l % len(self._prime_hops)] % self.n_qubits
        return h if h != 0 else 1

    # ------------------------ angle helpers ------------------------
    @staticmethod
    def _rolled_dot(u: np.ndarray, shift: int, x: np.ndarray) -> float:
        return float(np.dot(np.roll(u, int(shift)), x))

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # defensively ensure correct size; clipping to [0,1] as per spec (no-op if already normalized)
        x = np.asarray(x, dtype=float)
        if x.size != self.d:
            raise ValueError(f"Expected input of length {self.d}, got {x.size}.")
        x = np.clip(x, 0.0, 1.0)

        n = self.n_qubits
        d = self.d
        a = self.a

        # iterate over coverage-guaranteed layers
        for l, b in enumerate(self.offsets):
            m_l = self.m_l[min(l, len(self.m_l) - 1)]

            # per-wire logical indices
            j_list = [int((a * q + b) % d) for q in range(n)]

            # 1) Conjugated Z-encodings under a deterministic global Clifford basis
            basis_tag = self._basis_pool[l % len(self._basis_pool)]
            self._apply_global_basis(basis_tag)
            for q in range(n):
                j = j_list[q]
                idx = j % len(self.z_bank)
                ang = m_l * self.theta_z * self.z_scales[idx] * self._rolled_dot(self.z_bank[idx], j, x)
                qml.RZ(phi=float(ang), wires=q)
            self._undo_global_basis(basis_tag)

            # 2) RY single-qubit channel
            for q in range(n):
                j = j_list[q]
                idx = (j + l) % len(self.y_bank)
                ang = m_l * self.theta_y * self.y_scales[idx] * self._rolled_dot(self.y_bank[idx], j, x)
                qml.RY(phi=float(ang), wires=q)

            # 3) Symmetric multi-qubit RX layer (periodic)
            if self.include_symmetric and (l % self.symmetric_period == 0):
                ang_sym = m_l * self.theta_sym * self.s_sym * float(np.dot(self.w_sym, x))
                for q in range(n):
                    qml.RX(phi=float(ang_sym), wires=q)

            # 4) Echo-style entangling sequence with alternating axis
            hop = self._hop_for_layer(l)
            if l % 2 == 0:
                # even: E2 RX_e E1
                self._cz_ring(hop=hop)
                for q in range(n):
                    j = j_list[q]
                    idx = (j + 2 * l) % len(self.e_bank)
                    ang = m_l * self.theta_e * self.e_scales[idx] * self._rolled_dot(self.e_bank[idx], j, x)
                    qml.RX(phi=float(ang), wires=q)
                self._cz_ring(hop=1)
            else:
                # odd: E1 RY_e E2
                self._cz_ring(hop=1)
                for q in range(n):
                    j = j_list[q]
                    idx = (j + 2 * l) % len(self.e_bank)
                    ang = m_l * self.theta_e * self.e_scales[idx] * self._rolled_dot(self.e_bank[idx], j, x)
                    qml.RY(phi=float(ang), wires=q)
                self._cz_ring(hop=hop)
