import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List


class OGPSxP235CZPostAdj(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ‑PostAdj: Single orthogonal parity after CZ with tiled tails.

    Non-trainable, linear feature map with:
      - RY and RZ local uploads of centered/scaled inputs x̄
      - Brickwork CZ entangler conjugated by a conservative scrambler C_b ∈ {I, H_alt}
      - Single parity injection per block using directed CNOT ladders (exact multi-Z mapping)
      - Parity channel encodes y = DCT-II(x̄) with fixed scale α_p
      - Deterministic, balanced sign masks from a maximal-length LFSR

    Works for arbitrary numbers of qubits (Q) and input dimension F (=len(x)).

    Args:
        n_qubits (int): number of qubits
        num_blocks (Optional[int], optional): number of blocks (circuit depth). If None,
            defaults to ceil(F/(2Q)) per call. Defaults to None.
        use_alt_scrambler (bool, optional): if True, uses a conservative scrambler C_b=H on
            even-indexed wires, applied before and after CZ (self-inverse). Applied for all blocks.
            Defaults to True.
        center_and_scale (bool, optional): if True, preprocess x to x̄ = 2*(x-0.5) mapping [0,1]
            to [-1,1]. This is a fixed linear transform (non-trainable). Defaults to True.
    """

    # Fixed non-trainable constants
    _PHI = (1.0 + np.sqrt(5.0)) / 2.0
    _ALPHA_Y = np.pi / 2.0
    _ALPHA_Z = np.pi / (2.0 * np.sqrt(2.0))
    _ALPHA_P = np.pi / _PHI

    # Schedule constants (coprime to F=80; generic mod F)
    _R = 3
    _DELTA = 5
    _DELTA_GLOBAL = 7
    _DELTA_W = {2: 11, 3: 13, 5: 17}
    _R_W = {2: 1, 3: 1, 5: 1}
    _S0 = 0
    _GROUP_CYCLE = (2, 3, 5)

    # 16-bit maximal-length LFSR (poly x^16 + x^14 + x^13 + x^11 + 1)
    _LFSR_TAPS = (16, 14, 13, 11)  # 1-indexed taps
    _LFSR_SEED_Y = 0xACE1
    _LFSR_SEED_Z = 0xBEEF
    _LFSR_SEED_P = 0xC0DE

    def __init__(
        self,
        n_qubits: int,
        num_blocks: Optional[int] = None,
        use_alt_scrambler: bool = True,
        center_and_scale: bool = True,
    ) -> None:
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)
        self.n_qubits: int = n_qubits
        self.num_blocks: Optional[int] = num_blocks
        self.use_alt_scrambler: bool = use_alt_scrambler
        self.center_and_scale: bool = center_and_scale

    # -------------------- helpers --------------------
    @staticmethod
    def _lfsr_signs(length: int, seed: int, taps: tuple) -> np.ndarray:
        """Return ±1 sequence using a 16-bit maximal-length LFSR.
        taps are 1-indexed polynomial tap positions.
        """
        state = seed & 0xFFFF
        out = np.empty(length, dtype=np.int8)
        tap_bits = [16 - t for t in taps]  # convert to 0-based from MSB
        for i in range(length):
            bit = state & 1
            out[i] = 1 if bit else -1
            fb = 0
            for tb in tap_bits:
                fb ^= (state >> tb) & 1
            state = ((state >> 1) | (fb << 15)) & 0xFFFF
            if state == 0:
                state = 1  # avoid lock-up
        return out

    @staticmethod
    def _dct_ii_ortho(x: np.ndarray) -> np.ndarray:
        """Orthonormal DCT-II of 1D vector x (SciPy-free)."""
        x = np.asarray(x, dtype=float)
        N = x.shape[0]
        if N == 0:
            return x.copy()
        n = np.arange(N)[:, None]
        k = np.arange(N)[None, :]
        cos_mat = np.cos(np.pi / N * (n + 0.5) * k)
        y = np.sqrt(2.0 / N) * (cos_mat.T @ x)
        y[0] /= np.sqrt(2.0)
        return y

    @staticmethod
    def _scrambler_H_alt(Q: int) -> None:
        # Hadamard on even wires (0,2,4,...) — self-inverse
        for w in range(0, Q, 2):
            qml.Hadamard(wires=w)

    @staticmethod
    def _cz_brickwork(Q: int) -> None:
        # even bonds with ring closure
        for i in range(0, Q, 2):
            qml.CZ(wires=[i, (i + 1) % Q])
        # odd bonds with ring closure
        for i in range(1, Q, 2):
            qml.CZ(wires=[i, (i + 1) % Q])

    @staticmethod
    def _q32(val: float) -> float:
        # deterministic angle quantization to float32
        return float(np.float32(val))

    def _sigma_idx(self, b: int, q: int, F: int) -> int:
        # σ_b(q) = (r*q + t + b*Δ) mod F, t=0
        return (self._R * q + 0 + b * self._DELTA) % F

    def _tau_idx(self, b: int, q: int, F: int, Q: int) -> int:
        # τ_b(q) = (σ_b((q+1) mod Q) + d_b) mod F, d_b = b*δ mod F
        sigma_next = self._sigma_idx(b=b, q=((q + 1) % Q), F=F)
        d_b = (b * self._DELTA_GLOBAL) % F
        return (sigma_next + d_b) % F

    def _tauS_idx(self, b: int, q: int, F: int, Q: int, w: int) -> int:
        # τ^S_b(q): depends on support size w ∈ {2,3,5}
        if w == 2:
            sigma_arg = (q + 1) % Q
        elif w == 3:
            sigma_arg = q % Q
        else:  # w == 5
            sigma_arg = (q + 2) % Q
        sigma_val = self._sigma_idx(b=b, q=sigma_arg, F=F)
        d_bw = (b * self._DELTA_W[w]) % F
        return (sigma_val + d_bw) % F

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map for a single input sample.

        Args:
            x (np.ndarray): input data shape is (F,). For MNIST-PCA, F=80 with values in [0,1].
        """
        # Dimensions
        x = np.asarray(x, dtype=float)
        F: int = int(x.shape[0])
        Q: int = int(self.n_qubits)
        if Q <= 0 or F == 0:
            return

        # Preprocess x → x̄
        if self.center_and_scale:
            x_bar = 2.0 * (x - 0.5)  # maps [0,1] → [-1,1]
        else:
            x_bar = x

        # Parity channel vector y = DCT-II(x̄) (orthonormal)
        y = self._dct_ii_ortho(x=x_bar)

        # Blocks (depth)
        B_default = int(np.ceil(F / (2.0 * Q)))
        B = int(self.num_blocks) if self.num_blocks is not None else max(1, B_default)

        # Deterministic ±1 sign masks
        L = B * Q
        signs_y = self._lfsr_signs(length=L, seed=self._LFSR_SEED_Y, taps=self._LFSR_TAPS)
        signs_z = self._lfsr_signs(length=L, seed=self._LFSR_SEED_Z, taps=self._LFSR_TAPS)
        signs_p = self._lfsr_signs(length=L, seed=self._LFSR_SEED_P, taps=self._LFSR_TAPS)

        # Build the circuit
        for b in range(B):
            # Select support size w_b ∈ {2,3,5}
            w_nom = self._GROUP_CYCLE[b % len(self._GROUP_CYCLE)]
            if Q < 2:
                w = 0  # no parity possible
            else:
                w = min(w_nom, Q)

            # Start offset for tiled tails
            if w > 0:
                s_b = (self._S0 + b * self._R_W[w_nom]) % w_nom
            else:
                s_b = 0

            # 1) Local uploads per qubit: RY then RZ on x̄ via σ_b and τ_b
            for q in range(Q):
                pos = b * Q + q
                sigma_idx = self._sigma_idx(b=b, q=q, F=F)
                tau_idx = self._tau_idx(b=b, q=q, F=F, Q=Q)

                angle_y = self._q32(self._ALPHA_Y * float(signs_y[pos]) * x_bar[sigma_idx])
                angle_z = self._q32(self._ALPHA_Z * float(signs_z[pos]) * x_bar[tau_idx])

                qml.RY(phi=angle_y, wires=q)
                qml.RZ(phi=angle_z, wires=q)

            # 2) Conjugated brickwork entangler: C_b E_b^{CZ} C_b^†
            if self.use_alt_scrambler:
                self._scrambler_H_alt(Q=Q)
            self._cz_brickwork(Q=Q)
            if self.use_alt_scrambler:
                self._scrambler_H_alt(Q=Q)

            # 3) Parity injection placed after CZ: U_P^† RZ(parity) U_P on tiled tails
            if w >= 2:
                # Construct tiled groups and tails
                tiles = (Q - 1) // w + 1
                groups: List[List[int]] = []
                tails: List[int] = []
                for k in range(tiles):
                    start = (s_b + k * w) % Q
                    group = [((start + j) % Q) for j in range(w)]
                    groups.append(group)
                    tails.append(group[-1])  # tail is the last wire
                    # Forward ladder U_P: q0→q1→…→q_{w-1}
                    for j in range(w - 1):
                        qml.CNOT(wires=[group[j], group[j + 1]])

                # RZ on tails using parity-channel indices τ^S_b(q)
                for t in tails:
                    pos = b * Q + t
                    tauS_idx = self._tauS_idx(b=b, q=t, F=F, Q=Q, w=w_nom)
                    angle_p = self._q32(self._ALPHA_P * float(signs_p[pos]) * y[tauS_idx])
                    qml.RZ(phi=angle_p, wires=t)

                # Uncompute ladders U_P^† (reverse)
                for group in groups[::-1]:
                    for j in range(w - 2, -1, -1):
                        qml.CNOT(wires=[group[j], group[j + 1]])

            # Optional visual separator
            # qml.Barrier(wires=list(range(Q)), only_visual=True)
