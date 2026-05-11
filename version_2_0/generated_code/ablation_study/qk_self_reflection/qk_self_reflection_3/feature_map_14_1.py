import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class OGPSxP235CZPreSyncSWAPOutPTree(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ‑PreSync‑SWAPOut‑PTree feature map.

    Q-independent blocks with fixed linear modular indexing, DCT/Walsh transforms,
    parity insertion via compute–RZ–uncompute, CZ brickwork scrambler and SWAPOut routing.

    Args:
        n_qubits (int): number of qubits
        depth_blocks (int, optional): fixed number of blocks B (device-size independent). Defaults to 80.
        alpha_y (float, optional): scale for RY upload. Defaults to np.pi/2.
        alpha_z (float, optional): scale for neighbor-aligned RZ upload. Defaults to np.pi/(2*np.sqrt(2)).
    """

    def __init__(
        self,
        n_qubits: int,
        depth_blocks: int = 80,
        alpha_y: float = np.pi / 2,
        alpha_z: float = np.pi / (2 * np.sqrt(2.0)),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.B: int = int(depth_blocks) if depth_blocks is not None else 80
        if self.B <= 0:
            self.B = 80
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)

        # fixed non-trainable constants and schedules (coprime with 80)
        self.N_feat: int = 80
        self._r: int = 7
        self._t: int = 3
        self._Delta: int = 9
        self._delta: int = 11
        self._delta_p: int = 13
        self._delta2: int = 17
        self._delta3: int = 19
        self._delta5: int = 21
        self._phi: float = (1.0 + np.sqrt(5.0)) / 2.0
        self._alpha_p_even: float = np.pi / self._phi
        self._alpha_p_odd: float = np.pi / np.sqrt(7.0)

        # precompute orthonormal transforms (DCT-II and Paley Hadamard of order 80)
        self._DCT80: np.ndarray = self._orthonormal_dct2_matrix(self.N_feat)
        self._H80: np.ndarray = self._paley_hadamard_80()

        # deterministic sign masks (B x Q) in {+1, -1}
        self._sign_y: np.ndarray = self._build_sign_mask(self.B, self.n_qubits, a=5, c=3, e=1, m=1)
        self._sign_z: np.ndarray = self._build_sign_mask(self.B, self.n_qubits, a=7, c=5, e=1, m=0)
        self._sign_p: np.ndarray = self._build_sign_mask(self.B, self.n_qubits, a=11, c=9, e=1, m=1)

    # ---------------------- helpers: classical transforms and schedules ----------------------
    def _orthonormal_dct2_matrix(self, N: int) -> np.ndarray:
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        scale = np.sqrt(2.0 / N) * np.ones((N, 1))
        scale[0, 0] = 1.0 / np.sqrt(N)
        M = scale * np.cos(np.pi * (n + 0.5) * k / N)
        return M.astype(float)

    def _paley_hadamard_80(self) -> np.ndarray:
        # Paley type I construction for q = 79 (prime, 3 mod 4), order n = q + 1 = 80
        q = 79
        n = q + 1
        # Legendre symbol chi: F_q -> {0, +1, -1}
        chi = np.zeros(q, dtype=int)
        chi[0] = 0
        for a in range(1, q):
            # Euler's criterion: a^((q-1)/2) mod q is 1 for residues, q-1 for non-residues
            v = pow(a, (q - 1) // 2, q)
            chi[a] = 1 if v == 1 else -1
        # Build q x q matrix A with A[i,j] = chi(i - j) and set diagonal to 1 (by adding I)
        idx = np.arange(q)
        diff = (idx[:, None] - idx[None, :]) % q
        A = chi[diff]
        np.fill_diagonal(A, 0)
        A = A + np.eye(q, dtype=int)
        # Assemble Hadamard matrix H (n x n) with ±1 entries
        top_row = np.ones((1, q), dtype=int)
        left_col = np.ones((q, 1), dtype=int)
        H = np.block([[np.array([[1]], dtype=int), top_row], [left_col, A]])
        H = H.astype(float) / np.sqrt(n)
        return H

    def _build_sign_mask(self, B: int, Q: int, a: int, c: int, e: int, m: int) -> np.ndarray:
        # Deterministic ±1 mask using simple parity of a*b + c*q + e*b*q + m
        b_idx = np.arange(B).reshape(-1, 1)
        q_idx = np.arange(Q).reshape(1, -1)
        parity = (a * b_idx + c * q_idx + e * (b_idx * q_idx) + m) & 1
        mask = np.where(parity == 0, 1, -1)
        return mask.astype(int)

    def _sigma(self, b: int, q: int) -> int:
        return int((self._r * q + self._t + b * self._Delta) % self.N_feat)

    def _tau(self, b: int, q: int) -> int:
        if (b & 1) == 0:
            d_b = (b * self._delta) % self.N_feat
            return int((self._sigma(b, q + 1) + d_b) % self.N_feat)
        d_p = (b * self._delta_p) % self.N_feat
        return int((self._sigma(b, q - 1) + d_p) % self.N_feat)

    def _tau_support(self, b: int, q: int, w: int) -> int:
        if w == 2:
            d = (b * self._delta2) % self.N_feat
            base = self._sigma(b, q + 1)
        elif w == 3:
            d = (b * self._delta3) % self.N_feat
            base = self._sigma(b, q)
        else:  # w == 5 or any other -> treat as 5
            d = (b * self._delta5) % self.N_feat
            base = self._sigma(b, q + 2)
        return int((base + d) % self.N_feat)

    def _parity_width(self, b: int) -> int:
        # cycle w in {5,3,2}
        cycle = (5, 3, 2)
        return cycle[b % 3]

    def _alpha_p(self, b: int) -> float:
        return self._alpha_p_even if (b & 1) == 0 else self._alpha_p_odd

    def _tails_for_block(self, b: int, Q: int) -> List[int]:
        if Q <= 0:
            return []
        # rotate ring by s_b = b (r_s=1) to diffuse tails
        s_b = b % Q
        if (b & 1) == 0:
            base = [i for i in range(Q) if (i & 1) == 1]  # odd positions
        else:
            base = [i for i in range(Q) if (i & 1) == 0]  # even positions
        return [int((i + s_b) % Q) for i in base]

    def _support_wires_ring(self, tail: int, w: int, Q: int) -> List[int]:
        if Q <= 1:
            return []
        w_eff = min(max(w, 0), Q - 1)
        # choose nearest neighbors on the ring alternating left/right
        supports: List[int] = []
        d = 1
        while len(supports) < w_eff:
            left = (tail - d) % Q
            right = (tail + d) % Q
            if left != tail and len(supports) < w_eff:
                supports.append(int(left))
            if right != tail and len(supports) < w_eff and right != left:
                supports.append(int(right))
            d += 1
            if d > Q:  # safety
                break
        return supports

    def _apply_cz_brickwork(self, b: int, Q: int) -> None:
        if Q < 2:
            return
        # even/odd sublayer order depends on block parity
        def layer(start: int) -> None:
            i = start
            while i + 1 < Q:
                qml.CZ(wires=[i, i + 1])
                i += 2
        if (b & 1) == 0:
            layer(start=0)  # (0,1),(2,3),...
            layer(start=1)  # (1,2),(3,4),...
        else:
            layer(start=1)
            layer(start=0)

    def _apply_C_alt(self, b: int, Q: int) -> None:
        # C_b is either identity (even blocks) or Hadamard on alternating wires (odd blocks)
        if (b & 1) == 1:
            for i in range(0, Q, 2):
                qml.Hadamard(wires=i)

    def _swapout(self, b: int, Q: int) -> None:
        if Q < 2:
            return
        if (b & 1) == 0:
            # SWAP(2k, 2k+1)
            for i in range(0, Q - 1, 2):
                qml.SWAP(wires=[i, i + 1])
        else:
            # SWAP(2k+1, 2k+2 mod Q)
            for i in range(1, Q, 2):
                j = (i + 1) % Q
                qml.SWAP(wires=[i, j])

    # ---------------------- quantum feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # basic checks
        assert x is not None, "Input x must not be None"
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.N_feat:
            raise ValueError(f"Expected input of shape ({self.N_feat},), got {x.shape}")

        Q = self.n_qubits
        B = self.B

        # Precompute transforms of x (fixed per input)
        y_even = self._DCT80 @ x  # even blocks use DCT-II
        y_odd = self._H80 @ x     # odd blocks use Paley-Hadamard

        for b in range(B):
            # 1) Local uploads: RY then neighbor-aligned RZ
            for q in range(Q):
                idx_y = self._sigma(b, q)
                idx_z = self._tau(b, q)
                theta_y = self.alpha_y * float(self._sign_y[b % self._sign_y.shape[0], q % Q]) * float(x[idx_y])
                theta_z = self.alpha_z * float(self._sign_z[b % self._sign_z.shape[0], q % Q]) * float(x[idx_z])
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # 2) Parity unit on designated tails (compute parity -> RZ on tail -> uncompute)
            w = self._parity_width(b)
            tails = self._tails_for_block(b, Q)
            y_src = y_even if (b & 1) == 0 else y_odd
            alpha_p = self._alpha_p(b)

            for t in tails:
                idx_p = self._tau_support(b, t, w)
                gamma = alpha_p * float(self._sign_p[b % self._sign_p.shape[0], t % Q]) * float(y_src[idx_p])
                supports = self._support_wires_ring(tail=t, w=w, Q=Q)
                # compute XOR of supports into tail
                for s in supports:
                    qml.CNOT(wires=[s, t])
                qml.RZ(phi=gamma, wires=t)
                # uncompute
                for s in reversed(supports):
                    qml.CNOT(wires=[s, t])

            # 3) Post-block SWAPOut routing (constant depth)
            self._swapout(b, Q)

            # 4) Scrambler sandwich C_b E_b^{CZ} C_b†
            self._apply_C_alt(b, Q)
            self._apply_cz_brickwork(b, Q)
            self._apply_C_alt(b, Q)  # self-adjoint
