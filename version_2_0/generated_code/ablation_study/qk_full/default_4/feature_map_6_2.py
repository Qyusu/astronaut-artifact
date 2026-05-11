import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class WHIPDSEdgeTM128v3FeatureMap(BaseFeatureMap):
    """WHIP-DS-EdgeTM128-v3 feature map.

    Canonical 128x80 embedding, greedy min–max Walsh selection, coprime-stride
    diversity scheduling, and edge micro-modulation.

    Args:
        n_qubits (int): number of qubits Q.
        rep_factor (int, optional): repetition factor for coverage depth. The
            realized depth is L = rep_factor * ceil(80 / Q) unless 'depth' is provided.
            Defaults to 2 (good default for Q=10).
        epsilon (float, optional): edge micro-modulation strength for ZZ entanglers.
            Defaults to 0.06.
        s0 (float, optional): global encoding scale for RZ angles in theta=2*pi*s0*<w,x_c>.
            Defaults to 0.10 (keeps |theta| <= pi for x in [0,1]^{80}).
        depth (int, optional): if provided, overrides the computed depth. Defaults to None.

    Notes:
        - Input x must be a 1D array of length 80 with entries in [0,1].
        - The circuit contains no measurements; only state preparation/encoding.
    """

    def __init__(
        self,
        n_qubits: int,
        rep_factor: int = 2,
        epsilon: float = 0.06,
        s0: float = 0.10,
        depth: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # ---------------- core hyperparameters ----------------
        self.n_qubits: int = int(n_qubits)
        self.rep_factor: int = int(rep_factor)
        self.epsilon: float = float(epsilon)
        self.s0: float = float(s0)

        # ---------------- fixed design constants ----------------
        self.num_features: int = 80  # logical input dimension
        self.H_size: int = 128  # Hadamard size
        self.gamma_stride: int = 3  # coprime stride for diversity scheduling (gcd(3,80)=1)
        self.v_mask: int = 127  # difference-set sequence length (prime)
        self.sigma_shift: int = 5  # gcd(sigma, v)=1
        self.zeta0: float = np.pi / 4.0  # base ZZ strength

        # enforce required co-primeness and validity
        if np.gcd(self.gamma_stride, self.num_features) != 1:
            for g in range(2, self.num_features):
                if np.gcd(g, self.num_features) == 1:
                    self.gamma_stride = g
                    break
        if np.gcd(self.sigma_shift, self.v_mask) != 1:
            for s in range(1, self.v_mask):
                if np.gcd(s, self.v_mask) == 1:
                    self.sigma_shift = s
                    break

        # ---------------- depth (number of layers) ----------------
        base_layers = int(np.ceil(self.num_features / max(1, self.n_qubits)))
        self.depth: int = int(depth) if depth is not None else int(self.rep_factor * base_layers)
        self.depth = max(1, self.depth)

        # ---------------- precompute static classical objects ----------------
        # Canonical embedding positions p(j) = floor(j * 128 / 80)
        self.embed_pos: np.ndarray = np.floor(
            (np.arange(self.num_features, dtype=float) * self.H_size) / float(self.num_features)
        ).astype(int)

        # 128x128 Sylvester-Hadamard and restricted, normalized rows to R^{80}
        H128 = self._hadamard(self.H_size)
        # restrict rows to positions embed_pos (shape: 128 x 80), values in {+1,-1}
        W_restricted = H128[:, self.embed_pos]
        # normalize rows to unit norm (norm = sqrt(80))
        self.W_restricted_norm: np.ndarray = W_restricted / np.sqrt(self.num_features)

        # Greedy min–max selection of 80 rows based on absolute coherence
        self.sel_rows_idx: List[int] = self._greedy_minmax_indices(self.W_restricted_norm, k=self.num_features)
        self.W_sel: np.ndarray = self.W_restricted_norm[self.sel_rows_idx, :]  # (80 x 80)

        # Difference-set (Legendre) ±1 sequence of length v_mask
        self.m_seq: np.ndarray = self._legendre_pm_sequence(self.v_mask)

        # Precompute micro-modulation signs: per-layer and per-edge
        self.t_layer: List[int] = [self._thue_morse_sign(ell) for ell in range(self.depth)]
        self.u_edge: List[int] = self._edge_micro_pattern(self.n_qubits)

    # --------------------------- helpers: algebra ---------------------------
    def _hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _greedy_minmax_indices(self, M: np.ndarray, k: int) -> List[int]:
        # M: (N x d) with row-normalized vectors. Select k rows minimizing worst-case |corr| greedily.
        N = M.shape[0]
        G = M @ M.T  # (N x N)
        A = np.abs(G)
        selected: List[int] = [0]
        in_S = np.zeros(N, dtype=bool)
        in_S[0] = True
        for _ in range(1, min(k, N)):
            # for each candidate, compute max abs corr with selected set
            mask = np.where(~in_S)[0]
            if selected:
                vals = A[np.ix_(mask, selected)]
                worst = vals.max(axis=1)
            else:
                worst = np.zeros_like(mask, dtype=float)
            idx = int(mask[int(np.argmin(worst))])
            selected.append(idx)
            in_S[idx] = True
        # if k > N, pad with wrap-around (should not happen here)
        return (selected + [i for i in range(N) if i not in selected])[:k]

    def _legendre_pm_sequence(self, p: int) -> np.ndarray:
        # p is prime (127). Return sequence m in {+1,-1}^p with m[0]=+1.
        m = np.empty(p, dtype=float)
        m[0] = 1.0
        for j in range(1, p):
            r = pow(j, (p - 1) // 2, p)
            m[j] = 1.0 if r == 1 else -1.0
        return m

    def _thue_morse_sign(self, n: int) -> int:
        # (-1)^{popcount(n)}: +1 if even parity, -1 if odd
        x = n
        cnt = 0
        while x:
            x &= x - 1
            cnt += 1
        return +1 if (cnt % 2 == 0) else -1

    def _mseq_signs(self, length: int, seed: int = 0x7F) -> List[int]:
        # 7-bit LFSR (maximal length 127) using polynomial x^7 + x^1 + 1
        # Output bits mapped to ±1 with 1->+1, 0->-1
        reg = seed & 0x7F
        if reg == 0:
            reg = 0x5D  # non-zero fallback
        out: List[int] = []
        for _ in range(max(1, length)):
            bit = reg & 1
            out.append(+1 if bit == 1 else -1)
            # feedback = XOR of taps at positions 7 and 1 (1-based), i.e., bits 6 and 0 (0-based)
            b6 = (reg >> 6) & 1
            b0 = reg & 1
            fb = b6 ^ b0
            reg = (reg >> 1) | (fb << 6)
        return out

    def _edge_micro_pattern(self, Q: int) -> List[int]:
        # XOR(Thue–Morse edge index, LFSR m-seq): multiplication in ±1
        mseq = self._mseq_signs(max(1, Q))
        signs: List[int] = []
        for e in range(Q):
            tm = self._thue_morse_sign(e)
            signs.append(tm * mseq[e])
        return signs

    # ------------------------------- circuit -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the WHIP-DS-EdgeTM128-v3 feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return

        # center data
        x = np.asarray(x, dtype=float).reshape(-1)
        x = x[: self.num_features]
        x_c = x - 0.5

        # slot scheduling parameters
        L = self.depth
        S = L * Q  # total slots
        occ = np.zeros(self.num_features, dtype=int)

        # precompute per-layer column mask over the embedded positions
        # mask_j^(ell) = m[(p(j) + tau_ell) mod v]
        for ell in range(L):
            tau = (ell * self.sigma_shift) % self.v_mask
            mask_vec = self.m_seq[(self.embed_pos + tau) % self.v_mask]
            x_mask = x_c * mask_vec  # masked logical vector (length 80)

            # layer input mixing: H^{\otimes Q}
            for w in range(Q):
                qml.Hadamard(wires=w)

            # data-dependent single-qubit rotations (RZ)
            for q in range(Q):
                s = ell * Q + q
                c = (s * self.num_features) // max(1, S)  # floor(s*80/S)
                c = int(c)
                k = int(occ[c])
                r_idx = (c + k * self.gamma_stride) % self.num_features  # row in 0..79
                occ[c] += 1

                # selected Walsh row r_idx (80-dim unit vector with entries ±1/sqrt(80))
                w_row = self.W_sel[r_idx, :]
                dot_val = float(w_row @ x_mask)
                theta = 2.0 * np.pi * self.s0 * dot_val
                qml.RZ(phi=theta, wires=q)

            # ring ZZ entanglers with edge micro-modulation
            if Q >= 2:
                tL = self.t_layer[ell]
                for e in range(Q):
                    uE = self.u_edge[e]
                    zeta = self.zeta0 * (1.0 + self.epsilon * float(tL * uE))
                    q_next = (e + 1) % Q
                    # IsingZZ implements exp(-i * phi/2 * Z\otimes Z); use phi = -2*zeta to realize exp(i*zeta ZZ)
                    qml.IsingZZ(phi=-2.0 * zeta, wires=[e, q_next])

            # trailing Rx(pi/2)
            for w in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=w)
