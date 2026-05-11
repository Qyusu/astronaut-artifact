import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Tuple, List, Optional
from math import gcd


class SLHybLC80AltMixAgnosticComp(BaseFeatureMap):
    """SL‑Hyb‑LC80‑AltMix‑Agnostic‑Comp feature map.

    Qubit-agnostic canonical hybrid Walsh/DCT embedding (80-D logic) with
    collision-free per-layer packing, alternating mixers, and ring ZZ entanglers
    with mild deterministic modulation. Includes optional linear compression of
    the masked code via SVD (rank-r) for depth/runtime control without training.

    Defaults tuned for 10-qubit noiseless simulation.
    """

    def __init__(
        self,
        n_qubits: int,
        L_eff: Optional[int] = None,
        ent_alpha: float = 0.10,
        comp_rank: int = 0,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            L_eff (Optional[int]): effective number of layers (<= 80). If None, defaults
                to 24 for good accuracy on 10-qubit simulators.
            ent_alpha (float): entangler modulation strength in [0, 0.3] for ZZ angle.
                0 gives fixed pi/4; default 0.10.
            comp_rank (int): SVD compression rank r in [0..80]. 0 disables compression.
                If r>0, angles use a rank-r projection shared across layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)

        # canonical logical dimension
        self.N_feat: int = 80
        self.Q: int = int(min(self.n_qubits, self.N_feat))  # use min(n_qubits, 80)

        # layers (depth); deterministic default
        if L_eff is None:
            L_eff = 24
        self.L_eff: int = int(max(1, min(80, L_eff)))

        # entangler modulation parameter and constants
        self.ent_alpha: float = float(max(0.0, min(0.30, ent_alpha)))
        self.zz_base: float = np.pi / 4.0
        self.tau_e: float = (np.sqrt(3.0) - 1.0) / 2.0

        # mixers and scales
        self.mix_rx: float = np.pi / 2.0
        self.mix_ry: float = np.pi / 2.0
        self.tau: float = (np.sqrt(5.0) - 1.0) / 2.0

        # build orthonormal codebooks W (Walsh-derived) and V (DCT-II)
        self.W: np.ndarray = self._build_W(self.N_feat)
        self.V: np.ndarray = self._dct2(self.N_feat)
        # optional coherence reduction via deterministic greedy row reordering
        self.W = self._greedy_coherence_reduce(self.W, self.V, threshold=0.25)

        # build mask ensemble (deterministic)
        self.seq_RS: np.ndarray = self._rudin_shapiro(self.N_feat)
        self.seq_TM: np.ndarray = self._thue_morse(self.N_feat)
        self.seq_PH1: np.ndarray = self._ph_mask(self.N_feat, row_index=5)
        self.seq_PH2: np.ndarray = self._ph_mask(self.N_feat, row_index=73)
        self.mask_ensemble: List[np.ndarray] = [
            self.seq_RS,
            self.seq_TM,
            self.seq_PH1,
            self.seq_PH2,
        ]
        self.mask_shift_stride: int = 13  # coprime with 80

        # collision-free packing parameters (a_l in Z_80^x, b_l = l*b0 mod 80)
        self.units80: List[int] = [u for u in range(1, 80) if gcd(u, 80) == 1]
        self.b0: int = 17  # gcd(17,80)=1

        # compression rank and projections
        self.comp_rank: int = int(max(0, min(self.N_feat, comp_rank)))
        if self.comp_rank > 0:
            # build rank-r basis V_r from stacked masked rows of W and V under ensemble
            C = []
            for seq in self.mask_ensemble:
                D = np.diag(seq)
                C.append((self.W @ D).T)  # each contributes 80 rows (after transpose)
                C.append((self.V @ D).T)
            C_mat = np.concatenate(C, axis=0)  # shape (640, 80)
            # SVD and take right singular vectors (columns of V)
            _, _, Vt = np.linalg.svd(C_mat, full_matrices=False)
            self.Vr: np.ndarray = Vt[: self.comp_rank].T  # 80 x r
            self.W_proj: np.ndarray = self.W @ self.Vr     # 80 x r
            self.V_proj: np.ndarray = self.V @ self.Vr     # 80 x r
        else:
            self.Vr = np.empty((self.N_feat, 0))  # unused
            self.W_proj = np.empty((self.N_feat, 0))
            self.V_proj = np.empty((self.N_feat, 0))

    # -------------- linear algebra builders --------------
    def _hadamard(self, n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1.0]])
        H = self._hadamard(n // 2)
        top = np.concatenate((H, H), axis=1)
        bot = np.concatenate((H, -H), axis=1)
        Hn = np.concatenate((top, bot), axis=0)
        return Hn / np.sqrt(n)

    def _build_W(self, n: int) -> np.ndarray:
        # 128x128 Walsh-Hadamard -> truncate columns to 80 -> select 80 rows greedily
        H128 = self._hadamard(128)
        T = H128[:, :n]  # 128 x 80
        G = T @ T.T
        selected: List[int] = [0]
        remaining = list(range(1, 128))
        while len(selected) < n:
            best_j = None
            best_metric = np.inf
            for j in remaining:
                metric = float(np.max(np.abs(G[j, selected])))
                if metric < best_metric - 1e-15 or (np.isclose(metric, best_metric) and (best_j is None or j < best_j)):
                    best_metric = metric
                    best_j = j
            selected.append(int(best_j))
            remaining.remove(int(best_j))
        A = T[np.array(selected, dtype=int), :]  # 80 x 80
        U, _, Vt = np.linalg.svd(A, full_matrices=False)
        W = U.T  # rows orthonormal
        # ensure det positive (optional)
        if np.linalg.det(W) < 0:
            W[0, :] *= -1.0
        return W

    def _dct2(self, n: int) -> np.ndarray:
        V = np.zeros((n, n), dtype=float)
        factor = np.sqrt(2.0 / n)
        for k in range(n):
            ck = np.sqrt(1.0 / n) if k == 0 else factor
            m = np.arange(n)
            V[k, :] = ck * np.cos(np.pi * (m + 0.5) * k / n)
        return V

    def _greedy_coherence_reduce(self, W: np.ndarray, V: np.ndarray, threshold: float = 0.25) -> np.ndarray:
        M = np.abs(W @ V.T)
        if float(M.max()) <= threshold:
            return W
        # assign rows of W to minimize correlation with matching V rows
        n = W.shape[0]
        assigned_rows: List[int] = []
        used = np.zeros(n, dtype=bool)
        # order V rows by decreasing difficulty (max corr)
        order = np.argsort(-np.max(M, axis=0))
        for j in order:
            # pick available row with minimal M[i,j]
            i_best = -1
            v_best = np.inf
            for i in range(n):
                if not used[i]:
                    val = float(M[i, j])
                    if val < v_best - 1e-15 or (np.isclose(val, v_best) and (i_best == -1 or i < i_best)):
                        v_best = val
                        i_best = i
            assigned_rows.append(i_best)
            used[i_best] = True
        W_new = W[np.array(assigned_rows), :]
        return W_new

    # -------------- mask ensemble --------------
    def _rudin_shapiro(self, n: int) -> np.ndarray:
        seq = np.empty(n, dtype=float)
        for i in range(n):
            x = i
            count = 0
            while x:
                count += (x & 3) == 3
                x >>= 1
            seq[i] = 1.0 if (count % 2 == 0) else -1.0
        return seq

    def _thue_morse(self, n: int) -> np.ndarray:
        # (-1)^{popcount(i)}
        seq = np.empty(n, dtype=float)
        for i in range(n):
            seq[i] = 1.0 if (bin(i).count("1") % 2 == 0) else -1.0
        return seq

    def _ph_mask(self, n: int, row_index: int) -> np.ndarray:
        H128 = self._hadamard(128)
        row = H128[row_index % 128, :n]
        return np.sign(row).astype(float)

    # -------------- packing and schedules --------------
    def _pack_index(self, q: int, ell: int) -> int:
        # q in [0..Q-1], ell in [0..L-1] -> index in [0..79]
        a_ell = self.units80[ell % len(self.units80)]
        b_ell = (ell * self.b0) % self.N_feat
        return int((a_ell * q + b_ell) % self.N_feat)

    def _mask_for_layer(self, ell: int) -> np.ndarray:
        base = self.mask_ensemble[ell % len(self.mask_ensemble)]
        s = (ell * self.mask_shift_stride) % self.N_feat
        if s == 0:
            return base
        return np.concatenate((base[-s:], base[:-s]))

    def _scale_sz(self, ell: int) -> float:
        frac = ((ell + 1) * self.tau) % 1.0
        return 1.0 + 0.30 * (2.0 * frac - 1.0)

    def _scale_sy(self, ell: int) -> float:
        frac = ((ell + 1 + 0.5) * self.tau) % 1.0
        return 1.0 + 0.20 * (2.0 * frac - 1.0)

    def _zz_angle(self, ell: int) -> float:
        frac = ((ell + 1) * self.tau_e) % 1.0
        return self.zz_base * (1.0 + self.ent_alpha * (2.0 * frac - 1.0))

    # -------------- PennyLane circuit --------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map (no measurements).

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        assert x.shape[0] == self.N_feat, "Input x must have shape (80,)"
        Q = self.Q
        L = self.L_eff
        x_c = x.astype(float) - 0.5

        # layer loop
        for ell in range(L):
            c_ell = self._mask_for_layer(ell)
            if self.comp_rank > 0:
                y = self.Vr.T @ (c_ell * x_c)  # r-dim
            else:
                x_masked = c_ell * x_c

            # entry Hadamards
            for q in range(Q):
                qml.Hadamard(wires=q)

            sz = self._scale_sz(ell)
            sy = self._scale_sy(ell)

            # dual-axis embedding per qubit using packed indices
            for q in range(Q):
                i = self._pack_index(q=q, ell=ell)
                if self.comp_rank > 0:
                    dot_z = float(np.dot(self.W_proj[i], y))
                    dot_y = float(np.dot(self.V_proj[i], y))
                else:
                    dot_z = float(np.dot(self.W[i], x_masked))
                    dot_y = float(np.dot(self.V[i], x_masked))
                theta_z = 2.0 * np.pi * sz * dot_z
                theta_y = np.pi * sy * dot_y
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # ring entanglement with modulated ZZ angles
            zeta = self._zz_angle(ell)
            for q in range(Q):
                qml.IsingZZ(phi=zeta, wires=[q, (q + 1) % Q])

            # alternating mixers
            if (ell % 2) == 0:
                for q in range(Q):
                    qml.RX(phi=self.mix_rx, wires=q)
            else:
                for q in range(Q):
                    qml.RY(phi=self.mix_ry, wires=q)

        # any extra physical wires beyond Q are left idle (I)
