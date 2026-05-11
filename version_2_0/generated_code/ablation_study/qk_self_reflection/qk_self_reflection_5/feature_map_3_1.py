import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class GCEMLCFFeatureMap(BaseFeatureMap):
    """GCEM-LCF: Gray-Cartan Echo MuSCAT with Low-Coherence Frame.

    Deterministic, device-size independent feature map with:
      - Gray-code scheduled single-qubit uploads (pre/post)
      - Echoed Cartan two-qubit blocks with exact RXX/RYY/RZZ via RZZ primitive
      - Deterministic Low-Coherence Frame (LCF) projections and provably bounded angles

    Args:
        n_qubits (int): number of qubits (works for any n)
        d (int, optional): input feature dimension. Defaults to 80.
        layers (int, optional): number of GCEM layers L. Defaults to 3.
        redundancy (int, optional): LCF redundancy factor T (M = T*d rows). Defaults to 6.
        theta_max (float, optional): global per-primitive angle cap. Defaults to 0.8*pi.
        alpha (List[float] | None, optional): pre-rotation coefficients per layer. Defaults to safe values.
        beta (List[float] | None, optional): post-rotation coefficients per layer. Defaults to safe values.
        gamma_x (List[float] | None, optional): Cartan X-X angle coefficients per layer. Defaults to safe values.
        gamma_y (List[float] | None, optional): Cartan Y-Y angle coefficients per layer. Defaults to safe values.
        gamma_z (List[float] | None, optional): Cartan Z-Z angle coefficients per layer. Defaults to safe values.
    """

    def __init__(
        self,
        n_qubits: int,
        d: int = 80,
        layers: int = 3,
        redundancy: int = 6,
        theta_max: float = 0.8 * np.pi,
        alpha: List[float] | None = None,
        beta: List[float] | None = None,
        gamma_x: List[float] | None = None,
        gamma_y: List[float] | None = None,
        gamma_z: List[float] | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.d: int = int(d)
        self.L: int = int(layers)
        self.T: int = int(redundancy)
        self.theta_max: float = float(theta_max)

        # default coefficient schedules (safe, decreasing per layer)
        def _default_seq(start: float, step: float, L: int) -> List[float]:
            return [max(0.0, start - i * step) for i in range(L)]

        if alpha is None:
            # matches idea for L=3; generalizes with gentle decay
            alpha = [0.16, 0.14, 0.12] if self.L == 3 else _default_seq(0.16, 0.02, self.L)
        if beta is None:
            beta = [0.12, 0.10, 0.08] if self.L == 3 else _default_seq(0.12, 0.02, self.L)
        if gamma_x is None:
            gamma_x = [0.22, 0.18, 0.16] if self.L == 3 else _default_seq(0.22, 0.02, self.L)
        if gamma_y is None:
            gamma_y = [0.20, 0.16, 0.14] if self.L == 3 else _default_seq(0.20, 0.02, self.L)
        if gamma_z is None:
            gamma_z = [0.10, 0.08, 0.06] if self.L == 3 else _default_seq(0.10, 0.02, self.L)

        self.alpha: np.ndarray = np.asarray(alpha, dtype=float)
        self.beta: np.ndarray = np.asarray(beta, dtype=float)
        self.gamma_x: np.ndarray = np.asarray(gamma_x, dtype=float)
        self.gamma_y: np.ndarray = np.asarray(gamma_y, dtype=float)
        self.gamma_z: np.ndarray = np.asarray(gamma_z, dtype=float)

        # master pool size
        self.M: int = self.T * self.d

        # precompute deterministic Low-Coherence Frame rows and per-row scales
        self._rows: np.ndarray  # shape (M, d)
        self._scales: np.ndarray  # shape (M,)
        self._rows, self._scales = self._build_lcf_and_scales()

        # per-layer Walsh-Hadamard-like ±1 masks
        self._masks: List[np.ndarray] = [self._hadamard_mask(layer_index=l) for l in range(self.L)]

        # axis Gray pattern (period-4)
        self._gray = ['X', 'Y', 'Z', 'Y']

        # index mapping coefficients (pairwise coprime with M when possible)
        # choose small odd integers to encourage uniform coverage
        self._wire_pre_coeffs = (5 % self.M, 7 % self.M, 11 % self.M)
        self._wire_post_coeffs = (13 % self.M, 17 % self.M, 19 % self.M)
        self._edge_x_coeffs = (23 % self.M, 29 % self.M, 31 % self.M)
        self._edge_y_coeffs = (37 % self.M, 41 % self.M, 43 % self.M)
        self._edge_z_coeffs = (47 % self.M, 53 % self.M, 59 % self.M)

    # -----------------------------
    # Public API: build feature map
    # -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the GCEM-LCF feature map.
        The input data is PCA-compressed MNIST with d features in [0,1].

        Args:
            x (np.ndarray): input data shape is (d,).
        """
        # ensure shape
        if x.ndim != 1 or x.shape[0] != self.d:
            raise ValueError(f"Input x must be shape ({self.d},), got {x.shape}.")

        n = self.n_qubits

        # iterate layers
        for l in range(self.L):
            # per-layer deterministic local Cliffords T_l
            self._apply_local_cliffords(l, enter=True)

            # masked input for layer l
            mask_l = self._masks[l]
            y_l = x * mask_l  # element-wise ±1 masking

            # pre single-qubit Gray-scheduled uploads
            for q in range(n):
                axis = self._gray[(l + q) % 4]
                r_idx = self._wire_row_index(l=l, q=q, coeffs=self._wire_pre_coeffs)
                theta = self.alpha[l] * self._scales[r_idx] * float(np.dot(self._rows[r_idx], y_l))
                self._apply_single(axis=axis, theta=theta, wire=q)

            # entanglement edges with dilated ring-chords
            edges = self._edges_for_layer(l)

            # CZ shell (echo begin)
            for (i, j) in edges:
                qml.CZ(wires=[i, j])

            # Cartan block per edge using exact RXX/RYY/RZZ
            for e_idx, (i, j) in enumerate(edges):
                # angle rows per edge and per axis
                rx_idx = self._edge_row_index(l=l, e_idx=e_idx, coeffs=self._edge_x_coeffs)
                ry_idx = self._edge_row_index(l=l, e_idx=e_idx, coeffs=self._edge_y_coeffs)
                rz_idx = self._edge_row_index(l=l, e_idx=e_idx, coeffs=self._edge_z_coeffs)

                theta_x = self.gamma_x[l] * self._scales[rx_idx] * float(np.dot(self._rows[rx_idx], y_l))
                theta_y = self.gamma_y[l] * self._scales[ry_idx] * float(np.dot(self._rows[ry_idx], y_l))
                theta_z = self.gamma_z[l] * self._scales[rz_idx] * float(np.dot(self._rows[rz_idx], y_l))

                # RXX, RYY, RZZ in Cartan product (commuting on 2 qubits)
                self._RXX(i, j, theta_x)
                self._RYY(i, j, theta_y)
                self._RZZ(i, j, theta_z)

            # CZ shell (echo end)
            for (i, j) in edges:
                qml.CZ(wires=[i, j])

            # post single-qubit Gray-scheduled uploads
            for q in range(n):
                axis = self._gray[(l + q + 1) % 4]
                v_idx = self._wire_row_index(l=l, q=q, coeffs=self._wire_post_coeffs)
                theta = self.beta[l] * self._scales[v_idx] * float(np.dot(self._rows[v_idx], y_l))
                self._apply_single(axis=axis, theta=theta, wire=q)

            # undo local Cliffords T_l^†
            self._apply_local_cliffords(l, enter=False)

    # -----------------------------
    # Internal helpers
    # -----------------------------
    def _apply_single(self, axis: str, theta: float, wire: int) -> None:
        if axis == 'X':
            qml.RX(phi=theta, wires=wire)
        elif axis == 'Y':
            qml.RY(phi=theta, wires=wire)
        else:
            qml.RZ(phi=theta, wires=wire)

    def _RZZ(self, i: int, j: int, theta: float) -> None:
        # exact RZZ via CNOT-RZ-CNOT
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=theta, wires=j)
        qml.CNOT(wires=[i, j])

    def _RXX(self, i: int, j: int, theta: float) -> None:
        # basis change to Z via H⊗H
        qml.Hadamard(wires=i)
        qml.Hadamard(wires=j)
        self._RZZ(i, j, theta)
        qml.Hadamard(wires=i)
        qml.Hadamard(wires=j)

    def _RYY(self, i: int, j: int, theta: float) -> None:
        # basis change to Z via RX(±pi/2) ⊗ RX(±pi/2)
        half_pi = 0.5 * np.pi
        qml.RX(phi=half_pi, wires=i)
        qml.RX(phi=half_pi, wires=j)
        self._RZZ(i, j, theta)
        qml.RX(phi=-half_pi, wires=i)
        qml.RX(phi=-half_pi, wires=j)

    def _apply_local_cliffords(self, l: int, enter: bool) -> None:
        # Deterministic pattern: on wires with (q+l)%2==0 apply H, with (q+2l)%3==0 apply S† on enter and S on exit
        n = self.n_qubits
        for q in range(n):
            cond_h = ((q + l) % 2) == 0
            cond_s = ((q + 2 * l) % 3) == 0
            if enter:
                if cond_h:
                    qml.Hadamard(wires=q)
                if cond_s:
                    qml.adjoint(qml.S)(wires=q)
            else:
                if cond_s:
                    qml.S(wires=q)
                if cond_h:
                    qml.Hadamard(wires=q)

    def _wire_row_index(self, l: int, q: int, coeffs: Tuple[int, int, int]) -> int:
        a, b, c = coeffs
        return int((a * l + b * q + c) % self.M)

    def _edge_row_index(self, l: int, e_idx: int, coeffs: Tuple[int, int, int]) -> int:
        a, b, c = coeffs
        return int((a * l + b * e_idx + c) % self.M)

    def _edges_for_layer(self, l: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        # dilated ring-chords with steps S; choose up to 2 per layer
        S = []
        for s in [1, n // 2, n // 3, n // 4]:
            if s is not None and s > 0 and s < n:
                if s not in S:
                    S.append(s)
        if len(S) == 0:
            return []
        use_k = min(2, len(S))
        steps = [S[(l + k) % len(S)] for k in range(use_k)]

        # co-prime permutation factor p_l
        p_l = self._coprime_stride(1 + 2 * l, n)

        edges_set = set()
        for s in steps:
            for q in range(n):
                t = (q + (s * p_l) % n) % n
                if q == t:
                    continue
                i, j = (q, t) if q < t else (t, q)
                edges_set.add((i, j))
        edges = sorted(edges_set)
        return edges

    @staticmethod
    def _coprime_stride(start: int, n: int) -> int:
        g = math.gcd(start, n)
        val = start
        while g != 1:
            val += 1
            g = math.gcd(val, n)
        return val % n if n != 0 else 1

    # -------------- LCF builder --------------
    def _build_lcf_and_scales(self) -> Tuple[np.ndarray, np.ndarray]:
        d = self.d
        M = self.M
        num_blocks = (M + d - 1) // d
        rows: List[np.ndarray] = []

        for b in range(num_blocks):
            B = self._candidate_block(block_id=b)  # shape (d, d) columns are candidates
            # QR to orthonormalize columns (blockwise orthonormalization)
            Q, _ = np.linalg.qr(B, mode='reduced')  # Q: (d, d), columns orthonormal
            # collect columns as row vectors
            for k in range(d):
                rows.append(Q[:, k].copy())
                if len(rows) >= M:
                    break
            if len(rows) >= M:
                break

        R = np.stack(rows, axis=0)  # (M, d), L2-orthonormal per block; near low coherence globally

        # per-row scale ensuring |theta| <= theta_max for any x in [0,1]^d
        l1 = np.sum(np.abs(R), axis=1)
        linf = np.max(np.abs(R), axis=1)
        cap_a = self.theta_max / np.sqrt(d)
        # avoid division-by-zero guards
        l1_safe = np.where(l1 > 0.0, l1, 1.0)
        linf_safe = np.where(linf > 0.0, linf, 1.0)
        s1 = self.theta_max / l1_safe
        s2 = self.theta_max / (d * linf_safe)
        scales = np.minimum(np.minimum(cap_a, s1), s2)

        return R, scales

    def _candidate_block(self, block_id: int) -> np.ndarray:
        # Build a deterministic block of d candidate columns (each length d)
        d = self.d
        t = block_id % 6
        eps = 1e-9

        def center_norm(v: np.ndarray) -> np.ndarray:
            u = v - np.mean(v)
            nrm = np.linalg.norm(u)
            if nrm < eps:
                u = u + 1e-3  # tiny jitter if pathological
                nrm = np.linalg.norm(u)
            return u / nrm

        # allocate matrix with columns
        B = np.zeros((d, d), dtype=float)

        if t in (0, 3):
            # circulant shifts of deterministic ±1 seed (LCG)
            seed = 7919 if t == 0 else 104729
            v = self._lcg_pm1(length=d, seed=seed)
            for k in range(d):
                col = np.roll(v, k)
                B[:, k] = center_norm(col)
        elif t in (1, 4):
            # DCT-like cos harmonics with phase
            phase = 0.5 if t == 1 else 0.25
            j = np.arange(d, dtype=float) + 0.5
            for k in range(d):
                col = np.cos(2.0 * np.pi * (k * (j + phase)) / d)
                B[:, k] = center_norm(col)
        else:  # t in (2, 5)
            # DST-like sin harmonics with phase
            phase = 0.0 if t == 2 else 0.35
            j = np.arange(d, dtype=float) + 0.5
            for k in range(d):
                col = np.sin(2.0 * np.pi * (k * (j + phase)) / d)
                B[:, k] = center_norm(col)

        return B

    @staticmethod
    def _lcg_pm1(length: int, seed: int = 1) -> np.ndarray:
        # Simple LCG -> uniform -> sign -> ±1 vector
        m = 2**31 - 1
        a = 1103515245
        c = 12345
        x = seed % m
        out = np.empty(length, dtype=float)
        for i in range(length):
            x = (a * x + c) % m
            u = x / m
            out[i] = 1.0 if (u >= 0.5) else -1.0
        return out

    def _hadamard_mask(self, layer_index: int) -> np.ndarray:
        # Deterministic ±1 mask from Sylvester Hadamard row (truncated to d)
        d = self.d
        # build H_{2^k} where 2^k >= d
        k = int(np.ceil(np.log2(max(1, d))))
        nH = 1 << k
        H = np.array([[1.0]])
        while H.shape[0] < nH:
            H = np.block([[H, H], [H, -H]])
        # choose a row index dependent on layer, co-prime to nH for variety
        r_idx = ((3 * layer_index + 1) % nH)
        row = H[r_idx, :d]
        return np.where(row >= 0, 1.0, -1.0)
