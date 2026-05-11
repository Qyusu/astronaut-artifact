import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Tuple


class DCTTriadK31TwinLFSRFeatureMap(BaseFeatureMap):
    """DCT‑Triad_k31 + Twin‑Track LFSR with Per‑Q Seeding, Multiplicative Hashing,
    and Tunable GF‑Dyadics feature map.

    Design highlights
    - Alternating classical pre-mixers: even layers use a fixed orthonormal H80-like transform (via QR on a deterministic sign matrix),
      odd layers use an orthonormal DCT-II.
    - Twin-track 7-bit LFSR per qubit with canonical seeds and multiplicative hashing to select DCT row indices.
    - Triads use coprime step k=31 ensuring maximal spread over 80.
    - Single-qubit EC3 triad (RZ, RX, RY) angles are linear in x and layer-scaled; a per-layer cap keeps angles in a stable regime.
    - One matching of ZZ entanglers per layer (GF-dyadic), spacing Δ cycles over powers of two; entangler angle θ_ℓ = θ0 / sqrt(1+Δ).

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): number of layers (re-uploads). Defaults to 10.
        encoding_gain (float, optional): global gain λ for single-qubit angle scales. Defaults to 0.85.
        epsilon (float, optional): small offset ε in layer scale schedule c_A(ℓ). Defaults to 0.08.
        k_step (int, optional): triad additive step k (coprime to 80 recommended). Defaults to 31.
        theta0 (float, optional): base entangler angle θ0. Defaults to np.pi/24.
        angle_cap (float, optional): per-layer cap on absolute single-qubit rotation angles. Defaults to 0.6*np.pi.
        enable_entanglers (bool, optional): whether to include ZZ dyadic entanglers. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 10,
        encoding_gain: float = 0.85,
        epsilon: float = 0.08,
        k_step: int = 31,
        theta0: float = np.pi / 24.0,
        angle_cap: float = 0.6 * np.pi,
        enable_entanglers: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.encoding_gain: float = float(encoding_gain)
        self.epsilon: float = float(epsilon)
        self.k_step: int = int(k_step)
        self.theta0: float = float(theta0)
        self.angle_cap: float = float(angle_cap)
        self.enable_entanglers: bool = bool(enable_entanglers)

        # fixed dataset dimension (PCA -> 80 features)
        self.D: int = 80

        # canonical constants for LFSR and hashing
        self._lfsr_mod: int = 127  # period for 7-bit primitive LFSR
        self._a0: int = 3  # twin-track seed multipliers (track 0)
        self._a1: int = 5  # twin-track seed multipliers (track 1)
        self._h_mult: int = 11  # multiplicative hashing constant

        # Precompute orthonormal DCT-II basis (rows c_r) and DCT mixing matrix
        self._DCT80: np.ndarray = self._dct2_ortho_mat(N=self.D)
        # Precompute an orthonormal "H80-like" matrix via QR on a deterministic sign matrix
        self._H80_like: np.ndarray = self._fixed_orthonormal_from_signs(N=self.D)

        # Triad step k must be in [0, D); enforce modulo and prefer coprime
        self.k_step %= self.D
        if self.k_step == 0:
            self.k_step = 31  # fallback to canonical choice

        # entangler spacing cycle: powers of two up to floor(n/2)
        self._delta_cycle = self._powers_of_two_upto(max(1, self.n_qubits // 2))
        if len(self._delta_cycle) == 0:
            self._delta_cycle = [1]

        # layer-scale schedule constants (irrational multipliers)
        self._alphaZ = np.sqrt(2.0)
        self._alphaX = np.sqrt(3.0)
        self._alphaY = np.sqrt(5.0)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return

        # 1) Center input and build alternating classical pre-mixed vectors y_ℓ
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self.D, "Input dimension must be 80."
        xbar = x - 0.5

        for layer in range(self.n_layers):
            # Alternate classical orthonormal mixers
            if (layer % 2) == 0:
                y = self._H80_like @ xbar
            else:
                y = self._DCT80 @ xbar

            # 2) Build layer-only scales c_A(ℓ)
            cZ, cX, cY = self._layer_axis_scales(layer)

            # 3) Per-qubit twin-track LFSR index selection and triad projections
            # Accumulate angles first to apply a per-layer safety cap
            thetas_Z = np.zeros(n, dtype=float)
            thetas_X = np.zeros(n, dtype=float)
            thetas_Y = np.zeros(n, dtype=float)

            track = layer % 2  # twin track selection
            for q in range(n):
                s0 = self._seed_for_qubit(q=q, track=track)
                sL = self._lfsr7_advance(state=s0, steps=layer)  # s^{(track)}_q(layer)
                rZ = self._bucket_hash(sL)
                rX = (rZ + self.k_step) % self.D
                rY = (rZ + 2 * self.k_step) % self.D

                # Projections onto DCT rows (orthonormal)
                z_proj = float(np.dot(self._DCT80[rZ], y))
                x_proj = float(np.dot(self._DCT80[rX], y))
                y_proj = float(np.dot(self._DCT80[rY], y))

                thetas_Z[q] = cZ * z_proj
                thetas_X[q] = cX * x_proj
                thetas_Y[q] = cY * y_proj

            # 4) Per-layer safety cap to stabilize rotations
            max_abs = float(np.max(np.abs([thetas_Z, thetas_X, thetas_Y]))) if n > 0 else 0.0
            cap_scale = 1.0
            if max_abs > self.angle_cap and max_abs > 0.0:
                cap_scale = self.angle_cap / max_abs
                thetas_Z *= cap_scale
                thetas_X *= cap_scale
                thetas_Y *= cap_scale

            # 5) Apply EC3 triad per qubit: RZ, RX, RY (order matches defined triad axes)
            for q in range(n):
                tz = float(thetas_Z[q])
                tx = float(thetas_X[q])
                ty = float(thetas_Y[q])
                if tz != 0.0:
                    qml.RZ(phi=tz, wires=q)
                if tx != 0.0:
                    qml.RX(phi=tx, wires=q)
                if ty != 0.0:
                    qml.RY(phi=ty, wires=q)

            # 6) One GF-checker dyadic entangler (optional)
            if self.enable_entanglers and n > 1:
                delta = self._delta_cycle[layer % len(self._delta_cycle)]
                theta_e = self.theta0 / np.sqrt(1.0 + float(delta))
                # Fixed global frame: RY(pi/2) on even wires, then ZZ matching, then adjoint
                for q in range(n):
                    if (q % 2) == 0:
                        qml.RY(phi=np.pi / 2.0, wires=q)
                # Matching: disjoint pairs (i, (i+delta) mod n)
                self._apply_matching_zz(n=n, delta=delta, theta=theta_e)
                for q in range(n):
                    if (q % 2) == 0:
                        qml.RY(phi=-np.pi / 2.0, wires=q)

    # ----------------------------- helpers -----------------------------
    def _layer_axis_scales(self, layer: int) -> Tuple[float, float, float]:
        """Compute c_A(ℓ) = λπ[ε + (1-2ε) frac(α_A(ℓ+1))] for A in {Z,X,Y}."""
        frac = lambda t: t - np.floor(t)
        base = self.encoding_gain * np.pi
        eps = self.epsilon
        cZ = base * (eps + (1.0 - 2.0 * eps) * frac(self._alphaZ * (layer + 1)))
        cX = base * (eps + (1.0 - 2.0 * eps) * frac(self._alphaX * (layer + 1)))
        cY = base * (eps + (1.0 - 2.0 * eps) * frac(self._alphaY * (layer + 1)))
        return float(cZ), float(cX), float(cY)

    def _seed_for_qubit(self, q: int, track: int) -> int:
        """Canonical per-qubit, per-track seed σ_b(q) in 1..127."""
        a = self._a0 if (track == 0) else self._a1
        s = (a * (q + 1)) % self._lfsr_mod
        if s == 0:
            s = self._lfsr_mod
        return int(s)

    def _lfsr7_advance(self, state: int, steps: int) -> int:
        """Advance 7-bit LFSR with primitive poly x^7 + x^3 + 1.
        Fibonacci LFSR, left shift with feedback bit = s[6] XOR s[2].
        States cycle over 1..127.
        """
        s = int(state) & 0x7F
        if s == 0:
            s = 1
        for _ in range(int(steps)):
            fb = ((s >> 6) ^ (s >> 2)) & 1
            s = ((s << 1) & 0x7F) | fb
            if s == 0:
                s = 1
        return s

    def _bucket_hash(self, s: int) -> int:
        """h(s) = ((h_mult * s) mod 127) mod 80, mapping into [0, D-1]."""
        return int(((self._h_mult * int(s)) % self._lfsr_mod) % self.D)

    def _apply_matching_zz(self, n: int, delta: int, theta: float) -> None:
        """Apply a single disjoint matching of IsingZZ with spacing Δ on n wires."""
        used = [False] * n
        for i in range(n):
            if used[i]:
                continue
            j = (i + int(delta)) % n
            if j == i or used[j]:
                continue
            qml.IsingZZ(phi=float(theta), wires=[i, j])
            used[i] = True
            used[j] = True

    def _powers_of_two_upto(self, limit: int) -> list:
        vals = []
        p = 1
        while p <= max(1, limit):
            vals.append(p)
            p <<= 1
        return vals

    def _dct2_ortho_mat(self, N: int) -> np.ndarray:
        """Return orthonormal DCT-II matrix of size N x N (float64)."""
        M = np.zeros((N, N), dtype=float)
        scale0 = np.sqrt(1.0 / N)
        scale = np.sqrt(2.0 / N)
        n = np.arange(N, dtype=float)
        for k in range(N):
            ck = scale0 if k == 0 else scale
            M[k, :] = ck * np.cos(np.pi / N * (n + 0.5) * k)
        return M

    def _fixed_orthonormal_from_signs(self, N: int) -> np.ndarray:
        """Deterministic orthonormal matrix via QR of a sign pattern."""
        # Deterministic sign matrix using incommensurate frequencies
        i = np.arange(N, dtype=float)[:, None]
        j = np.arange(N, dtype=float)[None, :]
        S = np.sign(np.sin(0.5 * i + np.sqrt(2.0) * j) + np.sin(np.sqrt(3.0) * (i + 1) * (j + 2)))
        # Ensure no zero rows (replace zeros by 1)
        S[S == 0] = 1.0
        Q, _ = np.linalg.qr(S)
        return Q.astype(float)
