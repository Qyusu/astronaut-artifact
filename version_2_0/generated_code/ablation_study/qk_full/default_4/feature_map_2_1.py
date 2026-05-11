import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class IDAXRingV12FeatureMap(BaseFeatureMap):
    """IDAX‑Ring v1.2 feature map.

    Implements the interleaved dual-axis (Z/Y) WHIP-sandwich feature map with
    deterministic, reproducible, well-conditioned codebooks and a rotating long-range
    ring entangler schedule. Works for any number of qubits (n_qubits >= 2).

    Hyperparameters are set to robust defaults for 10-qubit, noiseless simulation.
    """

    # fixed feature dimension (PCA-compressed MNIST sample)
    _D_FEATURES: int = 80

    # fixed seeds for reproducibility (published constants)
    _SEED_R0: int = 17041
    _SEED_SIGNS: int = 777
    _SEED_MIXER_R: int = 131071
    _SEED_QR_PRIMARY: int = 424242
    _SEED_QR_FALLBACK: int = 515151

    # conditioning threshold epsilon_s for kappa(A) <= 100
    _EPS_S: float = 0.01

    # dither irrationals
    _TAU1: float = (np.sqrt(5.0) - 1.0) / 2.0
    _TAU2: float = np.sqrt(2.0) - 1.0

    def __init__(
        self,
        n_qubits: int,
        L_z: int | None = None,
        L_y: int | None = None,
        alpha_z: float = np.pi,
        alpha_y: float = np.pi / 2.0,
        delta_z: float = 0.12,
        delta_y: float = 0.08,
        mixer_angle: float = np.pi / 3.0,
        entangler_base: float = np.pi / 4.0,
        entangler_epsilon: float = 0.08,
        entangler_sigma: float = np.pi - 3.0,
    ) -> None:
        """Initialize the IDAX‑Ring v1.2 feature map.

        Args:
            n_qubits (int): number of qubits
            L_z (int | None): number of Z-injection layers; default = ceil(80/Q)
            L_y (int | None): number of Y-injection layers; default = ceil(80/Q)
            alpha_z (float): global strength for Z-axis injections
            alpha_y (float): global strength for Y-axis injections
            delta_z (float): dither magnitude on Z-axis schedule
            delta_y (float): dither magnitude on Y-axis schedule
            mixer_angle (float): RX mixer angle per layer
            entangler_base (float): base ZZ entangler angle
            entangler_epsilon (float): entangler modulation strength
            entangler_sigma (float): entangler modulation frequency parameter
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # hyperparameters
        self.n_qubits: int = n_qubits
        self.D: int = self._D_FEATURES

        # depth defaults (coverage-sharing): ensure L_z*Q + L_y*Q >= 160
        if L_z is None:
            L_z = int(np.ceil(self.D / max(1, n_qubits)))
        if L_y is None:
            L_y = int(np.ceil(self.D / max(1, n_qubits)))
        self.L_z: int = max(1, L_z)
        self.L_y: int = max(1, L_y)
        self.L_tot: int = self.L_z + self.L_y

        # encoding strengths and dithers
        self.alpha_z: float = float(alpha_z)
        self.alpha_y: float = float(alpha_y)
        self.delta_z: float = float(delta_z)
        self.delta_y: float = float(delta_y)

        # mixer and entangler settings
        self.mixer_angle: float = float(mixer_angle)
        self.entangler_base: float = float(entangler_base)
        self.entangler_epsilon: float = float(entangler_epsilon)
        self.entangler_sigma: float = float(entangler_sigma)

        # rotating long-range entangler rounds (to increase graph diameter)
        # number of distinct offsets = ceil(log2(Q))
        self._ent_rounds: int = max(1, int(np.ceil(np.log2(max(2, self.n_qubits)))))

        # build deterministic, well-conditioned codebooks W and V (rows unit-norm)
        W, V = self._build_codebooks()
        self.W: np.ndarray = W  # shape (80,80)
        self.V: np.ndarray = V  # shape (80,80)

        # reproducible sign-flip pattern over indices 0..79
        self._signs: np.ndarray = self._make_sign_pattern(self.D, seed=self._SEED_SIGNS)

        # layer axis schedule (interleaved, starting with Z, length L_tot)
        self._layer_axes: List[str] = self._make_axis_schedule(self.L_z, self.L_y)

        # r0 for index progression across injections
        self._r0: int = self._SEED_R0 % self.D

    # ------------------------------- helpers -------------------------------

    def _frac(self, x: float) -> float:
        return x - np.floor(x)

    def _hadamard(self, n: int) -> np.ndarray:
        """Construct a normalized Hadamard (Sylvester) matrix of size n x n, n power of two."""
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two")
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        # normalize rows to unit L2
        H = H / np.sqrt(n)
        return H

    def _spectral_entropy(self, s: np.ndarray) -> float:
        if s.size == 0:
            return 0.0
        p = (s**2) / (np.sum(s**2) + 1e-12)
        H = -np.sum(p * np.log(p + 1e-12))
        # normalize by log(len)
        return float(H / np.log(len(s)))

    def _orthogonal_q_from_seed(self, seed: int, d: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        A = rng.randn(d, d)
        Q, R = np.linalg.qr(A)
        # enforce deterministic sign convention
        signs = np.sign(np.diag(R))
        Q = Q * signs
        return Q.astype(float)

    def _accept_or_repair_A(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply accept/repair/fallback on A by conditioning and incoherence rules."""
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        cond = float(S.max() / (S.min() + 1e-12))
        # initial accept if kappa <= 100
        if cond <= 1.0 / self._EPS_S:
            return U, S, Vt
        # deterministic orthogonal mixer repair
        R_seed = self._orthogonal_q_from_seed(self._SEED_MIXER_R, A.shape[1])
        A2 = A @ R_seed
        U2, S2, Vt2 = np.linalg.svd(A2, full_matrices=False)
        cond2 = float(S2.max() / (S2.min() + 1e-12))
        if cond2 <= 1.0 / self._EPS_S:
            return U2, S2, Vt2
        # fallback: QR of seeded Gaussian
        Q_fb = self._orthogonal_q_from_seed(self._SEED_QR_PRIMARY, A.shape[1])
        # as A replacement, use Q_fb (already orthogonal)
        U3, S3, Vt3 = np.linalg.svd(Q_fb, full_matrices=False)
        return U3, S3, Vt3

    def _build_codebooks(self) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministically build W, V with acceptance/incoherence checks and fallback.
        Returns:
            (W, V): orthogonal matrices with unit-norm rows, shape (80,80)
        """
        # H128 -> truncate to 80x80 -> SVD
        H128 = self._hadamard(128)
        A = H128[: self.D, : self.D].copy()
        # row-normalize (already normalized, but keep explicit for clarity)
        A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-12

        U, S, Vt = self._accept_or_repair_A(A)

        # initial codebooks
        W = U  # (80,80), columns orthonormal => rows orthonormal (orthogonal matrix)
        V = Vt  # (80,80)

        # compute incoherence metrics and repair if needed
        # intra for W, V (off-diagonal of Gram should be ~0)
        def _mu_intra(M: np.ndarray) -> float:
            G = M @ M.T
            off = G - np.eye(G.shape[0])
            return float(np.max(np.abs(off)))

        mu_w = _mu_intra(W)
        mu_v = _mu_intra(V)
        mu_cross = float(np.max(np.abs(W @ V.T)))
        mu_joint = max(mu_w, mu_v, mu_cross)

        if mu_joint >= 0.10:
            # deterministic orthogonal mixer R_seed to decorrelate V
            R_seed = self._orthogonal_q_from_seed(self._SEED_MIXER_R, self.D)
            V = R_seed @ V
            # recompute metrics
            mu_w = _mu_intra(W)
            mu_v = _mu_intra(V)
            mu_cross = float(np.max(np.abs(W @ V.T)))
            mu_joint = max(mu_w, mu_v, mu_cross)

            if mu_joint >= 0.10:
                # fallback to QR codebook for V
                V = self._orthogonal_q_from_seed(self._SEED_QR_FALLBACK, self.D)

        # ensure float type and contiguous
        W = np.array(W, dtype=float)
        V = np.array(V, dtype=float)
        return W, V

    def _make_sign_pattern(self, length: int, seed: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        signs = rng.randint(0, 2, size=length) * 2 - 1
        return signs.astype(float)

    def _make_axis_schedule(self, Lz: int, Ly: int) -> List[str]:
        axes: List[str] = []
        zc = 0
        yc = 0
        total = Lz + Ly
        for k in range(total):
            if ((k % 2 == 0) and (zc < Lz)) or (yc >= Ly):
                axes.append("Z")
                zc += 1
            else:
                axes.append("Y")
                yc += 1
        return axes

    def _entangler_pairs(self, round_idx: int) -> List[Tuple[int, int]]:
        """Pairs (i, j) with j = i + 2^(round_idx-1) mod Q, unique pairs only."""
        Q = self.n_qubits
        d = (1 << max(0, round_idx - 1)) % Q
        if d == 0:
            d = 1
        pairs: List[Tuple[int, int]] = []
        seen = set()
        for i in range(Q):
            j = (i + d) % Q
            a, b = (i, j) if i < j else (j, i)
            key = (a, b)
            if a != b and key not in seen:
                pairs.append((a, b))
                seen.add(key)
        return pairs

    def _s_dither(self, t: int, delta: float) -> float:
        # conservative, bounded dither using two incommensurate frequencies
        s1 = 2.0 * self._frac(t * self._TAU1) - 1.0
        s2 = 2.0 * self._frac(t * self._TAU2) - 1.0
        return 1.0 + float(delta) * (s1 * s2)

    # ----------------------------- feature map -----------------------------

    def feature_map(self, x: np.ndarray) -> None:
        """Create the IDAX‑Ring v1.2 quantum feature map circuit.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center input (no further scaling; codebook rows are unit L2)
        xc = np.asarray(x, dtype=float).reshape(-1)
        if xc.shape[0] != self.D:
            raise ValueError(f"Expected input of shape ({self.D},), got {xc.shape}")
        xc = xc - 0.5

        # global injection counters per axis
        t_z = 0
        t_y = 0

        wires = list(range(self.n_qubits))

        for ell, axis in enumerate(self._layer_axes):
            # WHIP sandwich: H → R_axis(θ) → ZZ(ζ_ell) → RX
            for q in wires:
                qml.Hadamard(wires=q)

            if axis == "Z":
                # per-qubit injections with deterministic index assignment
                for q in wires:
                    idx = (self._r0 + t_z) % self.D
                    sgn = self._signs[idx]
                    # linear projection
                    proj = float(np.dot(self.W[idx], xc))
                    # dithered angle
                    s = self._s_dither(t=t_z, delta=self.delta_z)
                    theta = self.alpha_z * s * sgn * proj
                    qml.RZ(phi=theta, wires=q)
                    t_z += 1
            else:  # axis == 'Y'
                for q in wires:
                    idx = (self._r0 + t_y) % self.D
                    sgn = self._signs[idx]
                    proj = float(np.dot(self.V[idx], xc))
                    s = self._s_dither(t=t_y, delta=self.delta_y)
                    theta = self.alpha_y * s * sgn * proj
                    qml.RY(phi=theta, wires=q)
                    t_y += 1

            # rotating long-range ZZ entanglers
            round_idx = (ell % self._ent_rounds) + 1
            zeta = self.entangler_base * (
                1.0 + self.entangler_epsilon * (2.0 * self._frac(ell * self.entangler_sigma) - 1.0)
            )
            for (i, j) in self._entangler_pairs(round_idx=round_idx):
                qml.IsingZZ(phi=zeta, wires=[i, j])

            # RX mixer
            for q in wires:
                qml.RX(phi=self.mixer_angle, wires=q)
