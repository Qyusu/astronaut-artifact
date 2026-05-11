import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple


class OGPSxP235CZPreSyncSWAPAlignPTreeNorm(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ‑PreSync‑SWAPAlign‑PTreeNorm feature map.

    Q-agnostic construction with linear uploads (RY/RZ), single parity insertion via
    compute–RZ–uncompute on balanced XOR trees, single-depth SWAPAlign, and CZ brickwork
    conjugated by an alternating Hadamard scrambler. Includes fixed, deterministic linear
    normalization D and channel-specific sign masks from LFSRs. All parameters are non-trainable.

    Args:
        n_qubits (int): number of qubits (Q)
        depth_blocks (Optional[int]): number of blocks B. If None, set to ceil(80/(2Q)). Defaults to None.
        alpha_y (float): scale for RY upload. Defaults to np.pi/2.
        alpha_z (float): scale for neighbor-aligned RZ upload. Defaults to np.pi/(2*np.sqrt(2)).
        robust_scale (Optional[np.ndarray]): optional per-coordinate positive scales (shape (80,)).
            If provided, D = diag(c/robust_scale). If None, D = c*I. c is set to keep parity angles
            within ~pi/4 envelope under worst-case 2-norm bound. Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_blocks: Optional[int] = None,
        alpha_y: float = np.pi / 2,
        alpha_z: float = np.pi / (2 * np.sqrt(2.0)),
        robust_scale: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        # Default blocks B = ceil(80/(2Q)) if not given
        self.B: int = int(depth_blocks) if depth_blocks is not None else int(np.ceil(80 / max(1, 2 * n_qubits)))
        if self.B <= 0:
            self.B = 1
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)

        # constants
        self.N_feat: int = 80
        # Indexing parameters (coprime with 80)
        self._r: int = 7
        self._t: int = 3
        self._Delta: int = 9
        self._delta_even: int = 11
        self._delta_odd: int = 13
        self._delta2: int = 17
        self._delta3: int = 19
        self._delta5: int = 21
        # Parity scales
        self._phi: float = (1.0 + np.sqrt(5.0)) / 2.0
        self._alpha_p_even: float = np.pi / self._phi
        self._alpha_p_odd: float = np.pi / np.sqrt(7.0)

        # Deterministic diagonal normalization D = diag(d_i)
        # Choose c to keep max parity angle below ~pi/4 under conservative bound
        alpha_p_max = max(self._alpha_p_even, self._alpha_p_odd)
        c_safe = (np.pi / 4) / (alpha_p_max * np.sqrt(self.N_feat))  # worst-case ||S x||_inf <= ||x||_2
        if c_safe <= 0 or not np.isfinite(c_safe):
            c_safe = 0.04
        if robust_scale is not None:
            rs = np.asarray(robust_scale, dtype=float).reshape(-1)
            if rs.shape[0] != self.N_feat:
                raise ValueError(f"robust_scale must have shape (80,), got {rs.shape}")
            rs = np.where(rs <= 0, 1.0, rs)
            self._D_diag: np.ndarray = (c_safe / rs).astype(float)
        else:
            self._D_diag: np.ndarray = (np.ones(self.N_feat, dtype=float) * c_safe)

        # Precompute orthonormal transforms (80 x 80)
        self._DCT80: np.ndarray = self._orthonormal_dct2_matrix(self.N_feat)
        self._H80: np.ndarray = self._paley_hadamard_80()

        # LFSR sign masks (periods >> B*Q), reshape to (B, Q)
        Ly = self.B * max(1, self.n_qubits) + 17
        Lz = self.B * max(1, self.n_qubits) + 19
        Lp = self.B * max(1, self.n_qubits) + 23
        sign_y_seq = self._lfsr_sign_sequence(length=Ly, width=17, taps=(17, 14), seed=0x1FFFF)
        sign_z_seq = self._lfsr_sign_sequence(length=Lz, width=19, taps=(19, 5, 2, 1), seed=0x7FFFF)
        sign_p_seq = self._lfsr_sign_sequence(length=Lp, width=23, taps=(23, 18), seed=0x7FFFFF)
        self._sign_y: np.ndarray = self._tile_to_matrix(sign_y_seq, self.B, self.n_qubits)
        self._sign_z: np.ndarray = self._tile_to_matrix(sign_z_seq, self.B, self.n_qubits)
        self._sign_p: np.ndarray = self._tile_to_matrix(sign_p_seq, self.B, self.n_qubits)

    # ---------------------- helpers: transforms and schedules ----------------------
    def _orthonormal_dct2_matrix(self, N: int) -> np.ndarray:
        k = np.arange(N).reshape(-1, 1)
        n = np.arange(N).reshape(1, -1)
        scale = np.sqrt(2.0 / N) * np.ones((N, 1))
        scale[0, 0] = 1.0 / np.sqrt(N)
        M = scale * np.cos(np.pi * (n + 0.5) * k / N)
        return M.astype(float)

    def _paley_hadamard_80(self) -> np.ndarray:
        # Paley type I for q = 79 (prime, 3 mod 4) -> order 80
        q = 79
        n = q + 1
        chi = np.zeros(q, dtype=int)
        chi[0] = 0
        for a in range(1, q):
            v = pow(a, (q - 1) // 2, q)
            chi[a] = 1 if v == 1 else -1
        idx = np.arange(q)
        diff = (idx[:, None] - idx[None, :]) % q
        A = chi[diff]
        np.fill_diagonal(A, 0)
        A = A + np.eye(q, dtype=int)
        top_row = np.ones((1, q), dtype=int)
        left_col = np.ones((q, 1), dtype=int)
        H = np.block([[np.array([[1]], dtype=int), top_row], [left_col, A]])
        H = H.astype(float) / np.sqrt(n)
        return H

    def _lfsr_sign_sequence(self, length: int, width: int, taps: Tuple[int, ...], seed: int) -> np.ndarray:
        # Fibonacci LFSR producing bits, then map 0->+1, 1->-1
        # taps use 1-indexed bit positions inclusive of width
        state = seed & ((1 << width) - 1)
        if state == 0:
            state = 1
        seq = []
        for _ in range(length):
            bit_out = state & 1
            seq.append(1 if bit_out == 0 else -1)
            fb = 0
            for t in taps:
                fb ^= (state >> (t - 1)) & 1
            state = ((state >> 1) | (fb << (width - 1))) & ((1 << width) - 1)
        return np.array(seq, dtype=int)

    def _tile_to_matrix(self, seq: np.ndarray, B: int, Q: int) -> np.ndarray:
        L = B * max(1, Q)
        if len(seq) < L:
            reps = int(np.ceil(L / len(seq)))
            seq = np.tile(seq, reps)
        return seq[:L].reshape(B, max(1, Q))

    def _sigma(self, b: int, q: int) -> int:
        return int((self._r * q + self._t + b * self._Delta) % self.N_feat)

    def _tau(self, b: int, q: int) -> int:
        if (b & 1) == 0:
            d_b = (b * self._delta_even) % self.N_feat
            return int((self._sigma(b, q + 1) + d_b) % self.N_feat)
        d_b = (b * self._delta_odd) % self.N_feat
        return int((self._sigma(b, q - 1) + d_b) % self.N_feat)

    def _tau_support(self, b: int, q: int, w: int) -> int:
        if w == 2:
            d = (b * self._delta2) % self.N_feat
            base = self._sigma(b, q + 1)
        elif w == 3:
            d = (b * self._delta3) % self.N_feat
            base = self._sigma(b, q)
        else:  # w == 5 (fallback any other -> 5)
            d = (b * self._delta5) % self.N_feat
            base = self._sigma(b, q + 2)
        return int((base + d) % self.N_feat)

    def _parity_width(self, b: int) -> int:
        return (2, 3, 5)[b % 3]

    def _alpha_p(self, b: int) -> float:
        return self._alpha_p_even if (b & 1) == 0 else self._alpha_p_odd

    def _tails_for_block(self, b: int, Q: int) -> List[int]:
        if Q <= 0:
            return []
        s_b = b % Q  # ring step
        if (b & 1) == 0:
            base = [i for i in range(Q) if (i & 1) == 1]  # odd positions
        else:
            base = [i for i in range(Q) if (i & 1) == 0]  # even positions
        return [int((i + s_b) % Q) for i in base]

    def _support_wires_ring(self, tail: int, w: int, Q: int) -> List[int]:
        if Q <= 1:
            return []
        max_w = min(max(w, 0), Q - 1)
        supports: List[int] = []
        d = 1
        while len(supports) < max_w:
            left = (tail - d) % Q
            right = (tail + d) % Q
            if left != tail and left not in supports and len(supports) < max_w:
                supports.append(int(left))
            if right != tail and right not in supports and len(supports) < max_w:
                supports.append(int(right))
            d += 1
            if d > Q:
                break
        return supports

    def _apply_cz_brickwork(self, b: int, Q: int) -> None:
        if Q < 2:
            return
        def layer(start: int) -> None:
            i = start
            while i + 1 < Q:
                qml.CZ(wires=[i, i + 1])
                i += 2
        # Order chosen by block parity to align with chosen tails
        if (b & 1) == 0:
            layer(start=0)
            layer(start=1)
        else:
            layer(start=1)
            layer(start=0)

    def _apply_C_alt(self, b: int, Q: int) -> None:
        # C_b = H on alternating wires for odd b, I for even b (self-adjoint)
        if (b & 1) == 1:
            for i in range(0, Q, 2):
                qml.Hadamard(wires=i)

    def _swap_align(self, b: int, Q: int) -> None:
        if Q < 2:
            return
        if (b & 1) == 0:
            for i in range(0, Q - 1, 2):
                qml.SWAP(wires=[i, i + 1])
        else:
            for i in range(1, Q, 2):
                j = (i + 1) % Q
                qml.SWAP(wires=[i, j])

    # ---------------------- parity tree (balanced XOR) ----------------------
    def _balanced_xor_tree_to_tail(self, supports: List[int], tail: int) -> List[List[Tuple[int, int]]]:
        # Returns list of pairs per level used for uncompute; applies compute CNOTs
        pairs_per_level: List[List[Tuple[int, int]]] = []
        current = supports[:]
        while len(current) > 1:
            pairs: List[Tuple[int, int]] = []
            next_nodes: List[int] = []
            for i in range(0, len(current) - 1, 2):
                c = current[i]
                t = current[i + 1]
                qml.CNOT(wires=[c, t])
                pairs.append((c, t))
                next_nodes.append(t)
            if len(current) % 2 == 1:
                next_nodes.append(current[-1])
            pairs_per_level.append(pairs)
            current = next_nodes
        # Aggregate onto tail
        if len(current) == 1:
            qml.CNOT(wires=[current[0], tail])
        return pairs_per_level

    def _uncompute_xor_tree(self, pairs_per_level: List[List[Tuple[int, int]]]) -> None:
        for pairs in reversed(pairs_per_level):
            for c, t in reversed(pairs):
                qml.CNOT(wires=[c, t])

    # ---------------------- quantum feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            raise ValueError("Input x must not be None")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.N_feat:
            raise ValueError(f"Expected input shape (80,), got {x.shape}")

        Q = self.n_qubits
        B = self.B

        # Linear normalization x' = D x
        x_scaled = self._D_diag * x

        # Precompute transforms for this sample
        y_even = self._DCT80 @ x_scaled
        y_odd = self._H80 @ x_scaled

        for b in range(B):
            # 1) Local uploads per qubit: RY(σ_b) then RZ(τ_b)
            for q in range(Q):
                idx_y = self._sigma(b, q)
                idx_z = self._tau(b, q)
                s_y = float(self._sign_y[b % self._sign_y.shape[0], q % max(1, Q)])
                s_z = float(self._sign_z[b % self._sign_z.shape[0], q % max(1, Q)])
                theta_y = self.alpha_y * s_y * float(x_scaled[idx_y])
                theta_z = self.alpha_z * s_z * float(x_scaled[idx_z])
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # 2) Parity unit (compute XOR supports -> RZ on tail -> uncompute)
            w = self._parity_width(b)
            tails = self._tails_for_block(b, Q)
            y_src = y_even if (b & 1) == 0 else y_odd
            alpha_p = self._alpha_p(b)
            for t in tails:
                idx_p = self._tau_support(b, t, w)
                s_p = float(self._sign_p[b % self._sign_p.shape[0], t % max(1, Q)])
                gamma = alpha_p * s_p * float(y_src[idx_p])
                supports = self._support_wires_ring(tail=t, w=w, Q=Q)
                if len(supports) == 0:
                    qml.RZ(phi=gamma, wires=t)
                elif w == 2:
                    # direct disjoint CNOT layer
                    for s in supports:
                        qml.CNOT(wires=[s, t])
                    qml.RZ(phi=gamma, wires=t)
                    for s in reversed(supports):
                        qml.CNOT(wires=[s, t])
                else:
                    pairs_levels = self._balanced_xor_tree_to_tail(supports=supports, tail=t)
                    qml.RZ(phi=gamma, wires=t)
                    self._uncompute_xor_tree(pairs_per_level=pairs_levels)

            # 3) SWAPAlign: single-depth routing immediately before CZ
            self._swap_align(b, Q)

            # 4) Scrambler sandwich: C_b E_b^{CZ} C_b^† with C_b self-adjoint (H_alt)
            self._apply_C_alt(b, Q)
            self._apply_cz_brickwork(b, Q)
            self._apply_C_alt(b, Q)
