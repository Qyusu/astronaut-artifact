import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt
from typing import List, Optional


class WQRHYBPWZMBICLINVFeatureMap(BaseFeatureMap):
    """WQR-HYBmask-PWZMB with Interleaved Full-Strength Chords and Inverse Pairing.

    - Walsh-QR orthonormal bank with time-multiplexing over 80 PCA dimensions
    - Explicit centering x -> x - 0.5
    - Linear RZ encoding with dithering (delta) and staggering (epsilon)
    - Hybrid masks: Legendre (prime 83) on chorded (even) layers, m-seq (length 127) on ring-only (odd) layers
    - Parity-weighted zero-mean balancing (PWZMB)
    - Ring ZZ every layer (phi = -pi/2), chord ZZ on even layers (phi = -pi/3) with inverse pairing across even layers

    Args:
        n_qubits (int): number of qubits
        n_layers (Optional[int], optional): number of layers (depth). If None, set to ceil(80/n_qubits) rounded up to even (>=2). Defaults to None.
        delta (float, optional): global per-layer dithering strength. Defaults to 0.35.
        epsilon (float, optional): per-qubit staggering strength. Defaults to 0.08.
        s0 (float, optional): overall encoding scale. Defaults to 1.0.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        delta: float = 0.35,
        epsilon: float = 0.08,
        s0: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.s0: float = float(s0)

        # constants
        self.D: int = 80  # PCA dimensionality
        self.phi_ring: float = -np.pi / 2.0
        self.phi_chord: float = -np.pi / 3.0
        self.rx_post: float = np.pi / 2.0

        # irrational drives
        self.tau_s: float = (sqrt(5.0) - 1.0) / 2.0
        self.tau_L: float = sqrt(2.0) - 1.0
        self.tau_M: float = sqrt(3.0) - 1.0

        # determine depth; ensure even (to have both ring-only and chorded layers), min 2
        if n_layers is None:
            L = int(np.ceil(self.D / max(1, self.n_qubits)))
            if L % 2 == 1:
                L += 1
            self.n_layers: int = max(2, L)
        else:
            L = max(1, int(n_layers))
            if L % 2 == 1:
                L += 1
            self.n_layers = max(2, L)

        # build Walsh-QR bank (80x80 orthonormal)
        self.P: np.ndarray = self._build_walsh_qr_bank(self.D)

        # units modulo 80
        self.U80: List[int] = [a for a in range(1, self.D) if gcd(a, self.D) == 1]

        # hybrid mask bases
        self.mL: np.ndarray = self._legendre_sequence(83)  # +/-1, length 83
        self.mM: np.ndarray = self._msequence_127()  # +/-1, length 127

        # chord candidate distances (odd-only if Q is even)
        self.C: List[int] = self._build_coprime_chords(self.n_qubits)
        # schedule chords on even layers with inverse pairing across even layers
        self.chord_dists: List[int] = self._precompute_chord_schedule()

    # ---------------------- helpers ----------------------
    def _build_walsh_qr_bank(self, D: int) -> np.ndarray:
        # make Sylvester-Hadamard >= D, normalize, take D x D block and QR
        n_pow2 = 1
        while n_pow2 < D:
            n_pow2 *= 2
        H = np.array([[1.0]])
        while H.shape[0] < n_pow2:
            H = np.block([[H, H], [H, -H]])
        H = H / np.sqrt(H.shape[0])
        M = H[:D, :D]
        Qm, _ = np.linalg.qr(M)
        return Qm

    def _legendre_sequence(self, p: int) -> np.ndarray:
        seq = np.empty(p, dtype=float)
        for k in range(p):
            if k % p == 0:
                seq[k] = 1.0
            else:
                ls = pow(k, (p - 1) // 2, p)
                seq[k] = 1.0 if ls == 1 else -1.0
        return seq

    def _msequence_127(self) -> np.ndarray:
        # 7-bit LFSR with taps x^7 + x + 1; deterministic nonzero seed
        state = [1, 1, 1, 1, 1, 1, 1]
        out = []
        for _ in range(127):
            feedback = state[0] ^ state[6]
            state = [feedback] + state[:-1]
            out.append(1.0 if state[-1] == 1 else -1.0)
        return np.array(out, dtype=float)

    def _build_coprime_chords(self, Q: int) -> List[int]:
        if Q <= 2:
            return []
        ds: List[int] = []
        for d in range(2, Q):
            if gcd(d, Q) == 1:
                if (Q % 2 == 0 and d % 2 == 1) or (Q % 2 == 1):
                    ds.append(d)
        return ds

    def _modinv(self, a: int, m: int) -> Optional[int]:
        a %= m
        if gcd(a, m) != 1:
            return None
        t0, t1 = 0, 1
        r0, r1 = m, a
        while r1 != 0:
            q = r0 // r1
            t0, t1 = t1, t0 - q * t1
            r0, r1 = r1, r0 - q * r1
        if r0 != 1:
            return None
        return t0 % m

    def _frac(self, x: float) -> float:
        return x - np.floor(x)

    def _precompute_chord_schedule(self) -> List[int]:
        L = self.n_layers
        Q = self.n_qubits
        C = self.C
        dists = [0 for _ in range(L)]
        if Q <= 2 or len(C) == 0:
            return dists
        # find even layer indices
        even_idxs = [ell for ell in range(L) if ell % 2 == 0]
        if not even_idxs:
            return dists
        # initial chord distance for first even layer via incommensurate index
        e0 = even_idxs[0]
        idx0 = int(np.floor(len(C) * self._frac(self.tau_s * (e0 + 1))))
        if idx0 >= len(C):
            idx0 = len(C) - 1
        d0 = C[idx0]
        dists[e0] = d0
        # subsequent even layers use modular inverse of previous even layer's distance
        prev_d = d0
        for ek in even_idxs[1:]:
            invd = self._modinv(prev_d, Q)
            if invd is None or invd == 0:
                invd = (Q - prev_d) % Q
                if invd == 0:
                    invd = prev_d
            dists[ek] = invd
            prev_d = invd
        return dists

    # ---------------------- main circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        D = self.D

        # center input
        xt = np.asarray(x, dtype=float).reshape(-1)[:D] - 0.5

        for ell in range(self.n_layers):
            # H layer
            for q in range(Q):
                qml.H(wires=q)

            # build hybrid mask chi_ell
            if ell % 2 == 0:
                # even ell: Legendre mask (chorded layer)
                sL = int(np.floor(83 * self._frac(self.tau_L * ell)))
                chi = np.array([self.mL[(n + sL) % 83] for n in range(D)], dtype=float)
            else:
                # odd ell: m-sequence mask (ring-only layer)
                sM = int(np.floor(127 * self._frac(self.tau_M * ell)))
                chi = np.array([self.mM[(n + sM) % 127] for n in range(D)], dtype=float)

            # affine row-index scrambling
            idxU = int(np.floor(len(self.U80) * self._frac(self.tau_M * ell)))
            if idxU >= len(self.U80):
                idxU = len(self.U80) - 1
            a_ell = self.U80[idxU]
            b_ell = int(np.floor(D * self._frac(self.tau_M * ell))) % D

            # scales s_{ell,q}
            frac_global = self._frac(self.tau_s * ell)
            base_scale = 1.0 + self.delta * (2.0 * frac_global - 1.0)
            s_lq = np.empty(Q, dtype=float)
            for q in range(Q):
                frac_local = self._frac(self.tau_s * (ell + q / max(1, Q)))
                s_lq[q] = self.s0 * (base_scale + self.epsilon * (2.0 * frac_local - 1.0))

            # compute base phases theta_q
            mxt = chi * xt
            theta = np.empty(Q, dtype=float)
            for q in range(Q):
                r_index = (ell * Q + a_ell * q + b_ell) % D
                row = self.P[r_index]
                theta[q] = 2.0 * np.pi * s_lq[q] * float(np.dot(row, mxt))

            # PWZMB balancing
            if Q % 2 == 0 and Q > 1:
                even_idx = np.arange(0, Q, 2)
                odd_idx = np.arange(1, Q, 2)
                sw_even = float(np.sum(s_lq[even_idx])) if even_idx.size > 0 else 1.0
                sw_odd = float(np.sum(s_lq[odd_idx])) if odd_idx.size > 0 else 1.0
                mu_even = float(np.sum(s_lq[even_idx] * theta[even_idx]) / sw_even) if even_idx.size > 0 else 0.0
                mu_odd = float(np.sum(s_lq[odd_idx] * theta[odd_idx]) / sw_odd) if odd_idx.size > 0 else 0.0
                theta_hat = theta.copy()
                if even_idx.size > 0:
                    theta_hat[even_idx] = theta[even_idx] - mu_even
                if odd_idx.size > 0:
                    theta_hat[odd_idx] = theta[odd_idx] - mu_odd
            else:
                sw_all = float(np.sum(s_lq))
                mu = float(np.sum(s_lq * theta) / sw_all) if sw_all != 0.0 else 0.0
                theta_hat = theta - mu

            # apply RZ encodings
            for q in range(Q):
                qml.RZ(phi=theta_hat[q], wires=q)

            # ring ZZ on all nearest neighbors (periodic)
            if Q >= 2:
                for q in range(Q):
                    qml.IsingZZ(phi=self.phi_ring, wires=(q, (q + 1) % Q))

            # chord ZZ only on even layers, unique anchors
            if ell % 2 == 0 and Q >= 3:
                d = self.chord_dists[ell] if ell < len(self.chord_dists) else 0
                if d not in (0, 1, (Q - 1) % Q):
                    for q in range(Q):
                        t = (q + d) % Q
                        if q < t:
                            qml.IsingZZ(phi=self.phi_chord, wires=(q, t))

            # post-layer mixer
            for q in range(Q):
                qml.RX(phi=self.rx_post, wires=q)
