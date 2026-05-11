import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List


class OGPSxP235CZTiledTails(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ‑TiledTails (refined) feature map.

    Implements a block-structured, depth-controlled, parity-augmented feature map with
    fixed linear encodings and brickwork CZ entanglers. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits
        num_blocks (Optional[int], optional): number of blocks (circuit depth). If None,
            it is set to ceil(F/(2*Q)) where F=len(x) and Q=n_qubits. Defaults to None.
        use_alt_scrambler (bool, optional): if True, applies a conservative scrambler C_b
            (Hadamard on even wires) on even blocks and identity on odd blocks. Defaults to True.
    """

    # Fixed, non-trainable angle scales
    _PHI = (1.0 + np.sqrt(5.0)) / 2.0
    _ALPHA_Y = np.pi / 2.0
    _ALPHA_Z = np.pi / (2.0 * np.sqrt(2.0))
    _ALPHA_P = np.pi / _PHI

    # Fixed group-cycle and schedules
    _GROUP_CYCLE = (2, 3, 5)  # w_b cycle
    _R = 3
    _DELTA = 7
    _DELTA_GLOBAL = 11
    _DELTA_W = {2: 13, 3: 17, 5: 19}
    _R_W = {2: 1, 3: 1, 5: 2}
    _S0 = 0

    # LFSR settings (16-bit maximal LFSR, taps: x^16 + x^14 + x^13 + x^11 + 1)
    _LFSR_TAPS = (16, 14, 13, 11)  # tap positions (1-indexed)
    _LFSR_SEED_Y = 0xACE1
    _LFSR_SEED_Z = 0xBEEF
    _LFSR_SEED_P = 0xC0DE

    def __init__(self, n_qubits: int, num_blocks: Optional[int] = None, use_alt_scrambler: bool = True) -> None:
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)
        self.n_qubits: int = n_qubits
        self.num_blocks: Optional[int] = num_blocks
        self.use_alt_scrambler: bool = use_alt_scrambler

    # -------------------- internal helpers --------------------
    @staticmethod
    def _lfsr_signs(length: int, seed: int, taps: tuple) -> np.ndarray:
        """Generate ±1 sign sequence using a 16-bit maximal-length LFSR.
        Args:
            length: number of signs to produce
            seed: initial nonzero seed (<= 0xFFFF)
            taps: tuple of tap positions (1-indexed)
        Returns:
            np.ndarray of shape (length,) with entries in {-1, +1}.
        """
        state = seed & 0xFFFF
        out = np.empty(length, dtype=np.int8)
        # Convert taps to zero-based bit positions from MSB (bit 15 down to 0)
        tap_bits = [16 - t for t in taps]  # 0-based positions
        for i in range(length):
            # Output bit from LSB (or MSB; mapping doesn't matter for signs)
            bit = state & 1
            out[i] = 1 if bit else -1
            # Fibonacci LFSR step with XOR of taps
            fb = 0
            for tb in tap_bits:
                fb ^= (state >> tb) & 1
            state = (state >> 1) | (fb << 15)
            state &= 0xFFFF
            if state == 0:  # avoid lock-up; jump to seed
                state = 1
        return out.astype(np.int8)

    @staticmethod
    def _dct_ii_ortho(x: np.ndarray) -> np.ndarray:
        """Orthonormal DCT-II of a 1D vector x (no SciPy dependency)."""
        x = np.asarray(x, dtype=float)
        N = x.shape[0]
        n = np.arange(N)[:, None]
        k = np.arange(N)[None, :]
        cos_mat = np.cos(np.pi / N * (n + 0.5) * k)
        y = np.sqrt(2.0 / N) * (cos_mat.T @ x)
        y[0] /= np.sqrt(2.0)  # orthonormal scaling for k=0
        return y

    def _sigma_idx(self, b: int, q: int, F: int) -> int:
        # σ_b(q) = (r*q + t + b*Δ) mod F, with fixed t=0
        return (self._R * q + 0 + b * self._DELTA) % F

    def _tau_idx(self, b: int, q: int, F: int, Q: int) -> int:
        # τ_b(q) = (σ_b((q+1) mod Q) + d_b) mod F, d_b = b*δ mod F
        sigma_next = self._sigma_idx(b=b, q=((q + 1) % Q), F=F)
        d_b = (b * self._DELTA_GLOBAL) % F
        return (sigma_next + d_b) % F

    def _tauS_idx(self, b: int, q: int, F: int, Q: int, w: int) -> int:
        # τ^S_b(q): piecewise by w in {2,3,5}
        if w == 2:
            sigma_arg = (q + 1) % Q
        elif w == 3:
            sigma_arg = q % Q
        else:  # w == 5
            sigma_arg = (q + 2) % Q
        sigma_val = self._sigma_idx(b=b, q=sigma_arg, F=F)
        d_bw = (b * self._DELTA_W[w]) % F
        return (sigma_val + d_bw) % F

    @staticmethod
    def _apply_scrambler_H_alt(Q: int) -> None:
        # H on even wires (conservative scrambler). H is self-inverse.
        for w in range(0, Q, 2):
            qml.H(wires=w)

    @staticmethod
    def _apply_cz_brickwork(Q: int) -> None:
        # even bonds (0-1, 2-3, ..., with ring closure via modulo)
        for i in range(0, Q, 2):
            j = (i + 1) % Q
            qml.CZ(wires=[i, j])
        # odd bonds (1-2, 3-4, ..., and (Q-1,0) when Q is even)
        for i in range(1, Q, 2):
            j = (i + 1) % Q
            qml.CZ(wires=[i, j])

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit for one input sample.

        Args:
            x (np.ndarray): input data, shape (F,), expected F=80 after PCA (but treated generically).
        """
        # Dimensions and derived counts
        x = np.asarray(x, dtype=float)
        F: int = int(x.shape[0])
        Q: int = int(self.n_qubits)
        if Q <= 0:
            return

        # Number of blocks (depth)
        B_default = int(np.ceil(F / (2.0 * Q))) if Q > 0 else 1
        B: int = int(self.num_blocks) if self.num_blocks is not None else max(1, B_default)

        # Parity-channel linear transform y = S x (orthonormal DCT-II)
        y = self._dct_ii_ortho(x=x)

        # Precompute sign masks via LFSR (deterministic, long period)
        L = B * Q
        signs_y = self._lfsr_signs(length=L, seed=self._LFSR_SEED_Y, taps=self._LFSR_TAPS)
        signs_z = self._lfsr_signs(length=L, seed=self._LFSR_SEED_Z, taps=self._LFSR_TAPS)
        signs_p = self._lfsr_signs(length=L, seed=self._LFSR_SEED_P, taps=self._LFSR_TAPS)

        # Build blocks
        for b in range(B):
            w = self._GROUP_CYCLE[b % len(self._GROUP_CYCLE)]
            rw = self._R_W[w]
            s_b = (self._S0 + b * rw) % w

            # Local uploads (RZ then RY)
            for q in range(Q):
                pos = b * Q + q
                sigma_idx = self._sigma_idx(b=b, q=q, F=F)
                tau_idx = self._tau_idx(b=b, q=q, F=F, Q=Q)

                angle_z = self._ALPHA_Z * float(signs_z[pos]) * x[tau_idx]
                angle_y = self._ALPHA_Y * float(signs_y[pos]) * x[sigma_idx]

                qml.RZ(phi=angle_z, wires=q)
                qml.RY(phi=angle_y, wires=q)

            # Scrambler C_b^†
            if self.use_alt_scrambler and (b % 2 == 0):
                self._apply_scrambler_H_alt(Q=Q)

            # CZ brickwork entangler
            self._apply_cz_brickwork(Q=Q)

            # Parity injection: directed ladders per tile, then uncompute
            tiles = Q // w  # floor
            groups: List[List[int]] = []
            tails: List[int] = []
            for k in range(tiles):
                start = (s_b + k * w) % Q
                group = [((start + j) % Q) for j in range(w)]
                t = group[-1]
                groups.append(group)
                tails.append(t)
                # forward ladder U_P: q0->q1->...->q_{w-1}
                for j in range(w - 1):
                    qml.CNOT(wires=[group[j], group[j + 1]])

            # RZ on tails using parity-channel indices
            for t in tails:
                pos = b * Q + t
                tauS_idx = self._tauS_idx(b=b, q=t, F=F, Q=Q, w=w)
                angle_p = self._ALPHA_P * float(signs_p[pos]) * y[tauS_idx]
                qml.RZ(phi=angle_p, wires=t)

            # uncompute ladders U_P^† (reverse order)
            for group in groups[::-1]:
                for j in range(w - 2, -1, -1):
                    qml.CNOT(wires=[group[j], group[j + 1]])

            # Scrambler C_b (H is self-inverse)
            if self.use_alt_scrambler and (b % 2 == 0):
                self._apply_scrambler_H_alt(Q=Q)

            # Optional visual separator (no effect on computation)
            # qml.Barrier(wires=list(range(Q)), only_visual=True)
