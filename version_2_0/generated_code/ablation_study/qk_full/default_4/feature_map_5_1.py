import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional


class IDAXOrthoVFixedLMicroTileFeatureMap(BaseFeatureMap):
    """IDAX‑OrthoV‑FixedL‑MicroTile feature map.

    Q‑Robust Dual‑Axis Orthonormal Tiling with Dataset‑Calibrated Angles and Block‑Tiled Entanglers.

    Args:
        n_qubits (int): number of qubits
        reps (int, optional): number of repetitions of the full 160‑layer block. Default is 1.
        micro_tiles (int, optional): R, number of micro‑tiles per layer controlling row reuse pattern. Default is 4.
        block_size (int, optional): r, entangler block size for local ring ZZ couplings. Default is 4.
        entangling_angle (float, optional): ζ in radians for ZZ interactions. Default is np.pi/4.
        percentile (float, optional): percentile p used for dataset calibration. Default is 99.0.
        target_angle (float, optional): T target maximal angle magnitude for p‑th percentile. Default is 0.9*(np.pi/2).
        dither_delta (float, optional): δ amplitude for deterministic per‑layer angle dithers in [1-δ,1+δ]. Default is 0.2.
        use_clipping (bool, optional): enable deterministic magnitude clipping with safety margin. Default is True.
        use_householder_tweak (bool, optional): if True, apply Householder tweak to V when mutual coherence is high. Default is True.
        mu_thresh (Optional[float], optional): threshold for mutual coherence; if None, set to 2/sqrt(80). Default is None.
        X_cal (Optional[np.ndarray], optional): calibration set (M, 80) with values in [0,1]. If None, normal‑approx calibration is used. Default is None.

    Notes:
        - N (feature dimension) is fixed at 80 by the PCA preprocessing.
        - Layers per axis is 80 (first Z then Y), total layers per repetition is 160.
        - Circuit is Q‑robust via micro‑tiling (R) and block‑tiled ZZ rings (block_size).
        - No trainable parameters are created; all mappings are deterministic.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 1,
        micro_tiles: int = 4,
        block_size: int = 4,
        entangling_angle: float = np.pi / 4,
        percentile: float = 99.0,
        target_angle: float = 0.9 * (np.pi / 2),
        dither_delta: float = 0.2,
        use_clipping: bool = True,
        use_householder_tweak: bool = True,
        mu_thresh: Optional[float] = None,
        X_cal: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = int(max(1, reps))
        self.R: int = int(max(1, micro_tiles))
        self.block_size: int = int(max(2, block_size))
        self.zeta: float = float(entangling_angle)
        self.percentile: float = float(percentile)
        self.target_angle: float = float(target_angle)
        self.delta: float = float(max(0.0, min(0.49, dither_delta)))
        self.use_clipping: bool = bool(use_clipping)
        self.use_householder_tweak: bool = bool(use_householder_tweak)
        self.N: int = 80  # fixed PCA feature count
        self.L_axis: int = 80  # layers per axis (Z then Y)
        self.total_layers_per_rep: int = 2 * self.L_axis

        # Build orthonormal codebooks W (for Z) and V (for Y)
        self.W: np.ndarray = self._build_W(self.N)
        self.V: np.ndarray = self._build_V(self.N)

        # Optional Householder tweak to reduce mutual coherence
        if mu_thresh is None:
            mu_thresh = 2.0 / np.sqrt(self.N)
        self.mu_thresh: float = float(mu_thresh)
        self.V = self._maybe_householder_tweak(self.W, self.V, self.mu_thresh) if self.use_householder_tweak else self.V

        # Precompute deterministic dithers s_axis(l)
        self.s_z: np.ndarray = self._make_dithers(self.L_axis, self.delta, mode="z")
        self.s_y: np.ndarray = self._make_dithers(self.L_axis, self.delta, mode="y")

        # Dataset‑aware calibration (fall back to normal‑approx if no X_cal)
        self.b_z, self.b_y, self.Pp_z, self.Pp_y, self.Pclip_z, self.Pclip_y = self._calibrate(
            X_cal=X_cal, percentile=self.percentile, target=self.target_angle, use_clipping=self.use_clipping
        )

    # ------------------------------ Core builders ------------------------------
    def _hadamard(self, n: int) -> np.ndarray:
        """Construct Sylvester Hadamard matrix of size n (n must be power of 2)."""
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_W(self, N: int) -> np.ndarray:
        """Build W via deterministic submatrix of H_128 and Householder QR with sign fix."""
        H128 = self._hadamard(128)
        A = H128[:N, :N].astype(float)
        # QR decomposition (Householder in NumPy); enforce positive diagonal on R
        Q, R = np.linalg.qr(A)
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q @ np.diag(d)
        # Rows of Q are orthonormal because Q is orthogonal (square)
        return Q

    def _build_V(self, N: int) -> np.ndarray:
        """Build exact DCT‑II codebook V (rows orthonormal)."""
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        ck = np.ones((N, 1), dtype=float)
        ck[0, 0] = 1.0 / np.sqrt(2.0)
        V = np.sqrt(2.0 / N) * ck * np.cos(np.pi * (2.0 * n + 1.0) * k / (2.0 * N))
        return V.astype(float)

    def _maybe_householder_tweak(self, W: np.ndarray, V: np.ndarray, mu_thresh: float) -> np.ndarray:
        """Apply deterministic Householder tweak V' = H_u V if it lowers max |W V^T|."""
        C = W @ V.T
        mu = np.max(np.abs(C))
        if mu <= mu_thresh:
            return V
        u = np.arange(1, self.N + 1, dtype=float)
        u = u / np.linalg.norm(u)
        Hu = np.eye(self.N) - 2.0 * np.outer(u, u)
        Vp = Hu @ V
        mu2 = np.max(np.abs(W @ Vp.T))
        return Vp if mu2 < mu else V

    def _make_dithers(self, L: int, delta: float, mode: str = "z") -> np.ndarray:
        """Deterministic per‑layer dithers in [1-δ, 1+δ]."""
        layers = np.arange(1, L + 1, dtype=float)
        phi = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio fraction
        if mode == "z":
            base = np.sin(2.0 * np.pi * phi * layers)
        else:
            base = np.cos(2.0 * np.pi * phi * layers)
        s = 1.0 + delta * base
        return s.astype(float)

    def _normal_percentile_estimate(self, percentile: float) -> float:
        """Approximate |Z| percentile for Z~N(0,1) using a small lookup; clamps to nearest key."""
        # two‑sided absolute percentile p -> one‑sided tail alpha = 1 - p/100; z ~ z_{1 - alpha/2}
        table = {
            99.0: 2.3263478740408408,
            99.5: 2.5758293035489004,
            99.9: 3.2905267314919255,
        }
        keys = np.array(list(table.keys()))
        key = keys[np.argmin(np.abs(keys - percentile))]
        return float(table[float(key)])

    def _calibrate(
        self,
        X_cal: Optional[np.ndarray],
        percentile: float,
        target: float,
        use_clipping: bool,
    ):
        """Calibrate scaling b_z, b_y using percentile of |projections| either from data or normal approx."""
        eps = 1e-8
        if X_cal is not None and isinstance(X_cal, np.ndarray) and X_cal.ndim == 2 and X_cal.shape[1] == self.N:
            Xc = (X_cal.astype(float) - 0.5)
            # Aggregate across samples and rows per axis
            proj_z = np.abs((self.W @ Xc.T).ravel())
            proj_y = np.abs((self.V @ Xc.T).ravel())
            Pp_z = float(np.percentile(proj_z, percentile))
            Pp_y = float(np.percentile(proj_y, percentile))
        else:
            # Normal approximation: each projection ~ N(0, 1/12)
            zq = self._normal_percentile_estimate(percentile)
            sigma = np.sqrt(1.0 / 12.0)
            Pp_z = float(zq * sigma)
            Pp_y = float(zq * sigma)
        Pp_z = max(Pp_z, eps)
        Pp_y = max(Pp_y, eps)

        b_z = float(target / Pp_z)
        b_y = float(target / Pp_y)
        Pclip_z = 1.05 * Pp_z if use_clipping else None
        Pclip_y = 1.05 * Pp_y if use_clipping else None
        return b_z, b_y, Pp_z, Pp_y, Pclip_z, Pclip_y

    # ------------------------------ Utility ------------------------------
    def _micro_index(self, ell: int, q: int) -> int:
        """0‑based micro‑tiling index k(l,q) in [0, 79]."""
        return int((((ell) * self.R + (q % self.R)) % self.N))

    def _apply_block_ring_entangler(self) -> None:
        """Apply block‑tiled ZZ ring entangler for the current layer."""
        Q = self.n_qubits
        r = self.block_size
        if Q < 2:
            return
        phi = -2.0 * self.zeta  # IsingZZ(phi) = exp(-i phi/2 ZZ); want exp(+i zeta ZZ)
        for b in range(0, Q, r):
            m = min(r, Q - b)
            if m < 2:
                continue
            for j in range(m):
                a = b + j
                c = b + ((j + 1) % m)
                qml.IsingZZ(phi=phi, wires=[a, c])

    # ------------------------------ Circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the IDAX‑OrthoV‑FixedL‑MicroTile feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values expected in [0,1].
        """
        # Center input
        xc = (x.astype(float).reshape(-1) - 0.5)
        # Ensure correct size by padding/truncating deterministically if needed
        if xc.size < self.N:
            xc = np.pad(xc, (0, self.N - xc.size), mode="constant", constant_values=0.0)
        elif xc.size > self.N:
            xc = xc[: self.N]

        Q = self.n_qubits
        # Pre-define handles
        W = self.W
        V = self.V
        b_z, b_y = self.b_z, self.b_y
        s_z, s_y = self.s_z, self.s_y
        Pclip_z, Pclip_y = self.Pclip_z, self.Pclip_y

        # Repeat full 160‑layer block 'reps' times
        for rep in range(self.reps):
            # 0..79: Z‑layers, 80..159: Y‑layers
            for ell in range(self.total_layers_per_rep):
                # Axis and per‑layer dither
                if ell < self.L_axis:
                    axis = "z"
                    s_layer = s_z[ell]
                    B = W
                    b_scale = b_z
                    Pclip = Pclip_z
                else:
                    axis = "y"
                    s_layer = s_y[ell - self.L_axis]
                    B = V
                    b_scale = b_y
                    Pclip = Pclip_y

                # WHIP sandwich: H^⊗Q -> axis rotations -> block‑ring entangler -> RX(pi/2)^⊗Q
                for q in range(Q):
                    qml.Hadamard(wires=q)

                # Local data‑dependent rotations based on micro‑tiling index
                for q in range(Q):
                    k = self._micro_index(ell % self.L_axis, q)
                    proj = float(np.dot(B[k], xc))
                    if Pclip is not None:
                        proj = float(np.sign(proj) * min(abs(proj), Pclip))
                    theta = float(b_scale * s_layer * proj)
                    if axis == "z":
                        qml.RZ(phi=theta, wires=q)
                    else:
                        qml.RY(phi=theta, wires=q)

                # Block‑tiled ZZ ring entangler
                self._apply_block_ring_entangler()

                # Trailing RX(pi/2) on all qubits
                for q in range(Q):
                    qml.RX(phi=np.pi / 2.0, wires=q)
