import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Optional


class GACWFeatureMap(BaseFeatureMap):
    """GA‑CW v2.0: Conditioned Golden‑Angle WHIP with Depth‑Normalized Chord Weaving.

    Circuit per layer (qubit-agnostic):
      H^{\otimes Q} -> RZ(θ) -> ring IsingZZ(ζ1) -> chord IsingZZ(ζ2) -> RX(π/2)
    with θ_q^{(ℓ)} = 2π · s_ℓ · γ · <w_{(ℓ,q)}, x_c>,
    s_ℓ = 1 + δ (2 frac(ℓ τ) − 1), τ = (√5 − 1)/2.

    Args:
        n_qubits (int): number of qubits (Q).
        layers_mult (int, optional): repetition multiplier for coverage L=ceil(80/Q). Defaults to 1.
        ent_angle_ring (float, optional): ζ1 entangling strength for ring ZZ. Defaults to np.pi/4.
        ent_angle_chord (float, optional): ζ2 entangling strength for chord ZZ. Defaults to np.pi/6.
        delta (float, optional): δ for golden‑angle layer modulation. Defaults to 0.35.
        gamma_gain (float, optional): multiplicative gain applied on γ_theory, clipped at 1.0. Defaults to 1.05.
        mu_thresh (float, optional): mutual coherence threshold for W fallback. Defaults to 0.12.
        seed (int, optional): deterministic seed for basis selection and schedules. Defaults to 23.

    Notes:
        - Input is PCA(80) with values in [0,1]. The map adapts to any n_qubits.
        - For Q even, chord matching executes in 1 substep; for Q odd, 2 substeps.
    """

    def __init__(
        self,
        n_qubits: int,
        layers_mult: int = 1,
        ent_angle_ring: float = np.pi / 4,
        ent_angle_chord: float = np.pi / 6,
        delta: float = 0.35,
        gamma_gain: float = 1.05,
        mu_thresh: float = 0.12,
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers_mult: int = max(1, int(layers_mult))
        self.ent_angle_ring: float = float(ent_angle_ring)
        self.ent_angle_chord: float = float(ent_angle_chord)
        self.delta: float = float(delta)
        self.gamma_gain: float = float(gamma_gain)
        self.mu_thresh: float = float(mu_thresh)
        self.seed: int = int(seed)

        # constants
        self.input_dim: int = 80
        self._two_pi: float = 2.0 * math.pi
        self._tau: float = (math.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate

        # coverage schedule: ensure we cover all 80 features across layers
        self.L: int = int(math.ceil(self.input_dim / self.n_qubits)) * self.layers_mult

        # Precompute deterministic Walsh-like row bank W_rows for all layers*qubits
        self._W_rows: np.ndarray = self._build_W_rows(self.L * self.n_qubits)

        # Precompute theoretical scale bound gamma from W_rows (dataset-agnostic)
        self._B_theory: float = 0.5 * float(np.max(np.sum(np.abs(self._W_rows), axis=1)))
        denom = 2.0 * (1.0 + self.delta) * max(self._B_theory, 1e-12)
        gamma_theory = 1.0 / denom
        self._gamma: float = float(min(1.0, self.gamma_gain * gamma_theory))

        # Precompute chord distances (co-prime with Q)
        self._coprime_ds = self._coprime_distances(self.n_qubits)
        if len(self._coprime_ds) == 0:
            self._coprime_ds = [1]  # degenerate (Q=1)

    # ---------- Basis construction and fallbacks ----------
    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]], dtype=float)
        size = 1
        while size < n:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return H

    def _orthonormalize_rows(self, W_raw: np.ndarray) -> np.ndarray:
        # Orthonormalize rows via QR on transpose; only valid if rows <= 80
        K, D = W_raw.shape
        if K <= D:
            Qc, _ = np.linalg.qr(W_raw.T, mode="reduced")  # Qc: (D,K)
            W = Qc.T  # (K,D), orthonormal rows
        else:
            # Too many rows for 80-D space: just L2-normalize rows
            norms = np.linalg.norm(W_raw, axis=1, keepdims=True) + 1e-12
            W = W_raw / norms
        return W

    def _mutual_coherence(self, W: np.ndarray) -> float:
        G = W @ W.T
        K = G.shape[0]
        offdiag = G - np.eye(K)
        return float(np.max(np.abs(offdiag)))

    def _dct2_basis(self, K: int, D: int) -> np.ndarray:
        # Deterministic orthonormal DCT-II basis rows (first K rows)
        n = np.arange(D, dtype=float)
        W = np.zeros((min(K, D), D), dtype=float)
        for k in range(min(K, D)):
            alpha = math.sqrt(1.0 / D) if k == 0 else math.sqrt(2.0 / D)
            W[k, :] = alpha * np.cos((math.pi / D) * (n + 0.5) * k)
        if K > D:
            # Tile with sign alternation for K>D (rare when Q>80)
            reps = int(math.ceil(K / D))
            tiled = np.tile(W, (reps, 1))[:K]
            signs = ((np.arange(K) % 2) * 2 - 1).reshape(-1, 1).astype(float)
            tiled[D:, :] *= signs[D:]
            return tiled
        return W

    def _build_W_rows(self, K: int) -> np.ndarray:
        # Start from H_128, truncate to 80 cols, select first K rows
        Hn = 128
        H = self._sylvester_hadamard(Hn) / math.sqrt(Hn)  # ±1/sqrt(128)
        H_trunc = H[:, : self.input_dim]
        rows_idx = np.arange(K) % Hn
        W_raw = H_trunc[rows_idx]
        # Orthonormalize rows if feasible
        W = self._orthonormalize_rows(W_raw)
        mu = self._mutual_coherence(W) if W.shape[0] <= self.input_dim else 1.0
        if mu <= self.mu_thresh:
            return W.astype(float)
        # Fallback to DCT-II basis (deterministic, orthonormal when K<=80)
        W_dct = self._dct2_basis(K, self.input_dim)
        return W_dct.astype(float)

    # ---------- Entangler utilities ----------
    def _coprime_distances(self, Q: int) -> list:
        if Q <= 1:
            return []
        ds = [d for d in range(2, Q) if math.gcd(d, Q) == 1]
        # Deterministic rotation of list by seed
        if ds:
            r = self.seed % len(ds)
            ds = ds[r:] + ds[:r]
        return ds

    def _apply_ring_zz(self) -> None:
        if self.n_qubits <= 1:
            return
        phi = -2.0 * float(self.ent_angle_ring)
        for q in range(self.n_qubits):
            q_next = (q + 1) % self.n_qubits
            qml.IsingZZ(phi=phi, wires=[q, q_next])

    def _apply_chord_zz(self, d: int, layer_index: int) -> None:
        if self.n_qubits <= 1:
            return
        Q = self.n_qubits
        phi = -2.0 * float(self.ent_angle_chord)
        if Q % 2 == 0:
            # Perfect matching in one substep: every other edge along the d-cycle
            offset = (layer_index + self.seed) % 2
            for q in range(offset, Q, 2):
                j = (q + d) % Q
                if q < j:
                    qml.IsingZZ(phi=phi, wires=[q, j])
                else:
                    qml.IsingZZ(phi=phi, wires=[j, q])
        else:
            # Two alternating matchings
            for offset in (0, 1):
                for q in range(offset, Q, 2):
                    j = (q + d) % Q
                    if q == j:
                        continue
                    if q < j:
                        qml.IsingZZ(phi=phi, wires=[q, j])
                    else:
                        qml.IsingZZ(phi=phi, wires=[j, q])

    # ---------- Scaling schedules ----------
    def _s_l(self, l: int) -> float:
        # l is 0-based index; formula uses 1-based
        lp = l + 1
        frac = (lp * self._tau) - math.floor(lp * self._tau)
        return 1.0 + self.delta * (2.0 * frac - 1.0)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the GA‑CW v2.0 feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate input and center
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self.input_dim, "Input x must have shape (80,)"
        x_c = x - 0.5

        # Build layered circuit
        K = self.L * self.n_qubits
        assert self._W_rows.shape[0] >= K, "Internal W_rows length insufficient"

        row_ptr = 0
        for l in range(self.L):
            # Angles for this layer
            rows = self._W_rows[row_ptr : row_ptr + self.n_qubits]
            row_ptr += self.n_qubits
            s_l = self._s_l(l)
            thetas = self._two_pi * s_l * self._gamma * (rows @ x_c)

            # H on all wires
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)

            # Data-dependent Z rotations
            for q in range(self.n_qubits):
                qml.RZ(phi=float(thetas[q]), wires=q)

            # Ring entanglers
            self._apply_ring_zz()

            # Chord weaving with co-prime distance sequence
            d = self._coprime_ds[l % len(self._coprime_ds)]
            self._apply_chord_zz(d=d, layer_index=l)

            # RX(pi/2) on all wires (depth-normalized single-qubit mix)
            for q in range(self.n_qubits):
                qml.RX(phi=math.pi / 2.0, wires=q)
