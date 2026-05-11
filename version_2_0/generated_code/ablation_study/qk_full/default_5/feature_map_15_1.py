import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple


class RIGODEFASL6NIV2FeatureMap(BaseFeatureMap):
    """RI-GO-DE-FAS-L6-NI-V2 feature map.

    Deterministic, n-independent feature map implementing the Rotation-Invariant
    Graph-Operator Dual-Echo with Fixed Analytic Scaling (V2) design.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers L. Defaults to 6.
        theta_safe (float, optional): safety angle scale (radians). Defaults to 0.5*pi.
        h2_hop (int, optional): CZ hop distance for the second ring (E2). Defaults to 3.
        epsilon_qr (float, optional): per-group QR truncation threshold. Defaults to 1e-6.
        enable_parity_echo (bool, optional): include parity echo stage. Defaults to True.
        p_par_triplets (Optional[int], optional): number of parity triplets per layer; if None
            uses floor(n_qubits/3). Defaults to None.
    """

    # fixed data dimensionality from PCA
    d: int = 80

    # deterministic integer seeds and offsets
    _alpha: int = 3
    _alpha_s_map = {1: 7, 2: 11, 4: 13}
    _beta_list = [0, 5, 11, 17]

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 6,
        theta_safe: float = 0.5 * np.pi,
        h2_hop: int = 3,
        epsilon_qr: float = 1e-6,
        enable_parity_echo: bool = True,
        p_par_triplets: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.theta_safe: float = float(theta_safe)
        self.h2_hop: int = int(h2_hop)
        self.epsilon_qr: float = float(epsilon_qr)
        self.enable_parity_echo: bool = bool(enable_parity_echo)
        self.p_par_triplets: int = (
            int(p_par_triplets) if p_par_triplets is not None else int(n_qubits // 3)
        )

        # precompute projection pools (deterministic, independent of n_qubits)
        G_dct = self._build_dct_group(self.d)
        G_circ = self._build_circulant_group(self.d)
        G_wal = self._build_walsh_parity_group(self.d)

        # group energy rebalance: downweight DCT if it dominates
        gamma_dct = self._balance_dct_energy(G_dct, G_circ, G_wal)
        G_dct *= gamma_dct

        # per-group orthonormalization via economy QR with truncation
        self.rows_dct = self._qr_rows(G_dct, self.epsilon_qr)
        self.rows_circ = self._qr_rows(G_circ, self.epsilon_qr)
        self.rows_wal = self._qr_rows(G_wal, self.epsilon_qr)

        # per-row analytic scales s_u
        self.s_dct = self._compute_row_scales(self.rows_dct, self.theta_safe)
        self.s_circ = self._compute_row_scales(self.rows_circ, self.theta_safe)
        self.s_wal = self._compute_row_scales(self.rows_wal, self.theta_safe)

        # layer multipliers m_l (l starts at 1)
        self.layer_multipliers = np.array(
            [min(1.0 + 0.18 * (l + 1), 1.6) for l in range(self.n_layers)], dtype=float
        )

    # ----------------------- group construction utilities -----------------------
    def _build_dct_group(self, N: int) -> np.ndarray:
        """Construct full DCT-II orthonormal basis (N rows)."""
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        M = np.cos(np.pi / N * (n + 0.5) * k)
        M[0, :] = M[0, :] * (1.0 / np.sqrt(N))
        M[1:, :] = M[1:, :] * np.sqrt(2.0 / N)
        return M

    def _build_circulant_group(self, N: int) -> np.ndarray:
        """Construct multi-scale circulant group: 3 base filters x N shifts."""
        # base filters: difference (D), Laplacian (L), smoothed difference (SD)
        f_D = np.zeros(N)
        f_D[0] = 1.0
        f_D[(0 + 1) % N] = -1.0

        f_L = np.zeros(N)
        f_L[0] = 1.0
        f_L[(0 + 1) % N] = -2.0
        f_L[(0 + 2) % N] = 1.0

        # smoothing kernel S = [1/4, 1/2, 1/4]
        S = np.zeros(N)
        S[0] = 0.25
        S[1 % N] = 0.5
        S[2 % N] = 0.25
        # circular convolution to get smoothed difference
        f_SD = np.fft.ifft(np.fft.fft(f_D) * np.fft.fft(S)).real

        filters = [f_D, f_L, f_SD]
        rows = []
        for base in filters:
            base = base.astype(float)
            for r in range(N):
                rows.append(np.roll(base, r))
        G = np.stack(rows, axis=0)
        # normalize rows (for energy computation fairness)
        norms = np.linalg.norm(G, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return G / norms

    def _hadamard(self, n: int) -> np.ndarray:
        """Sylvester Hadamard matrix of size n (n must be power of 2)."""
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H / np.sqrt(n)

    def _build_walsh_parity_group(self, N: int) -> np.ndarray:
        """Walsh (64) padded to 80 + parity masks (26 rows). Deterministic."""
        # Build H64 and pad/extend to N columns
        H64 = self._hadamard(64)  # (64,64)
        wal_rows = []
        for i in range(64):
            row80 = np.zeros(N, dtype=float)
            # place 64 components
            row80[:64] = H64[i]
            # fill remaining 16 cols by mirroring last 16 columns of H64 row
            row80[64:80] = H64[i, 48:64]
            wal_rows.append(row80)
        # add 16 more rows by symmetric mirroring of indices (to reach 80 rows)
        for i in range(16):
            src = 63 - i
            row80 = np.zeros(N, dtype=float)
            row80[:64] = H64[src]
            row80[64:80] = H64[src, 48:64]
            wal_rows.append(row80)
        G_wal = np.stack(wal_rows, axis=0)  # (80,80)

        # add parity masks (M_par = floor(N/3) = 26)
        M_par = int(N // 3)
        parity_rows = []
        for k in range(M_par):
            period = (k % 6) + 2  # small, deterministic periods 2..7
            v = np.where((np.arange(N) % period) < period // 2, 1.0, -1.0)
            parity_rows.append(v)
        G_par = np.stack(parity_rows, axis=0) if parity_rows else np.zeros((0, N))

        return np.concatenate([G_wal, G_par], axis=0)

    def _balance_dct_energy(
        self, G_dct: np.ndarray, G_circ: np.ndarray, G_wal: np.ndarray
    ) -> float:
        """Downweight DCT group if its Frobenius energy share > 60%.
        Start at gamma=0.5; iteratively multiply by 0.9 until within [40,60%] or <=0.25.
        """
        num_d = np.linalg.norm(G_dct, ord="fro") ** 2
        num_c = np.linalg.norm(G_circ, ord="fro") ** 2
        num_w = np.linalg.norm(G_wal, ord="fro") ** 2
        denom = num_d + num_c + num_w
        if denom <= 0:
            return 1.0
        share_d = num_d / denom
        if share_d <= 0.60:
            return 1.0
        gamma = 0.5
        for _ in range(32):
            num_d_scaled = (gamma ** 2) * num_d
            share = num_d_scaled / (num_d_scaled + num_c + num_w)
            if 0.40 <= share <= 0.60:
                break
            if gamma <= 0.25:
                break
            gamma *= 0.9
        return float(gamma)

    def _qr_rows(self, G: np.ndarray, eps: float) -> np.ndarray:
        """Per-group economy QR on transposed matrix to orthonormalize rows; truncate small diag."""
        # A^T = Q R, rows of Q^T are orthonormal bases for row space of A
        A_T = G.T  # (d, m)
        Q, R = np.linalg.qr(A_T, mode="reduced")  # Q:(d,k), R:(k,m)
        diag = np.abs(np.diag(R)) if R.size > 0 else np.array([])
        if diag.size == 0:
            return np.zeros((0, G.shape[1]), dtype=float)
        keep = int(np.sum(diag >= eps))
        if keep <= 0:
            keep = min(Q.shape[1], G.shape[1])
        rows = Q[:, :keep].T  # (keep, d)
        return rows

    def _compute_row_scales(self, rows: np.ndarray, theta_safe: float) -> np.ndarray:
        if rows.size == 0:
            return np.zeros((0,), dtype=float)
        l1 = np.linalg.norm(rows, ord=1, axis=1)
        l2 = np.linalg.norm(rows, ord=2, axis=1)
        # avoid division by zero (shouldn't happen after QR)
        l1[l1 == 0.0] = 1.0
        l2[l2 == 0.0] = 1.0
        s1 = theta_safe / l1
        s2 = theta_safe * np.sqrt(12.0) / l2
        return np.minimum(s1, s2)

    # ---------------------------- indexing utilities ----------------------------
    def _delta_l(self, l1: int) -> int:
        return int(l1 % 3)

    def _o_l_s_tau(self, l1: int, s_bank: int, tau: int) -> int:
        alpha_s = int(self._alpha_s_map[s_bank])
        beta = int(self._beta_list[tau % len(self._beta_list)])
        return int((alpha_s * l1 + beta) % self.d)

    def _r_index(self, l1: int, q: int, s_bank: int, tau: int) -> int:
        return int((q * self._alpha + self._delta_l(l1) + self._o_l_s_tau(l1, s_bank, tau)) % self.d)

    def _angle_from_group(
        self,
        x: np.ndarray,
        rows: np.ndarray,
        s_rows: np.ndarray,
        l: int,
        q: int,
        s_bank: int,
        tau: int,
    ) -> float:
        if rows.size == 0:
            return 0.0
        l1 = l + 1
        idx = self._r_index(l1=l1, q=q, s_bank=s_bank, tau=tau) % rows.shape[0]
        u = rows[idx]
        su = s_rows[idx]
        return float(self.layer_multipliers[l] * su * np.dot(u, x))

    # ------------------------------- entanglers ---------------------------------
    def _cz_ring(self, hop: int) -> None:
        n = self.n_qubits
        for i in range(n):
            j = (i + hop) % n
            if j != i:
                qml.CZ(wires=[i, j])

    # ----------------------------- conjugation B_s ------------------------------
    def _apply_B(self, wire: int, kind: int, inverse: bool = False) -> None:
        # kind in {0,1,2} corresponds to {H, HS, S†H}
        if kind == 0:
            # H (self-inverse)
            qml.H(wires=wire)
            return
        if kind == 1:
            # HS: apply H then S; inverse is S† then H
            if not inverse:
                qml.H(wires=wire)
                qml.S(wires=wire)
            else:
                qml.adjoint(qml.S)(wires=wire)
                qml.H(wires=wire)
            return
        if kind == 2:
            # S† H; inverse is H S
            if not inverse:
                qml.adjoint(qml.S)(wires=wire)
                qml.H(wires=wire)
            else:
                qml.H(wires=wire)
                qml.S(wires=wire)
            return

    # --------------------------------- circuit ---------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the RI-GO-DE-FAS-L6-NI-V2 feature map.

        Args:
            x (np.ndarray): input data shape is (80,). Values in [0,1].
        """
        # ensure array shape
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.d, "Input x must have shape (80,)"

        n = self.n_qubits
        L = self.n_layers

        # per-layer construction (rightmost first in math -> listed in forward order here)
        for l in range(L):
            l1 = l + 1

            # 1) RY(Theta_y)
            for q in range(n):
                phi = self._angle_from_group(
                    x=x, rows=self.rows_dct, s_rows=self.s_dct, l=l, q=q, s_bank=1, tau=0
                )
                qml.RY(phi=phi, wires=q)

            # 2) B_1^{(l)†} RZ(Θ_1) B_1^{(l)} with CIRC rows
            kind = (1 + l1) % 3  # (s + l) mod 3 with s=1
            for q in range(n):
                self._apply_B(wire=q, kind=kind, inverse=False)
            for q in range(n):
                phi = self._angle_from_group(
                    x=x, rows=self.rows_circ, s_rows=self.s_circ, l=l, q=q, s_bank=1, tau=0
                )
                qml.RZ(phi=phi, wires=q)
            for q in range(n):
                self._apply_B(wire=q, kind=kind, inverse=True)

            # 3) U_A = E2 · RX(Θ_e1) · E1
            self._cz_ring(hop=1)
            for q in range(n):
                phi = self._angle_from_group(
                    x=x, rows=self.rows_wal, s_rows=self.s_wal, l=l, q=q, s_bank=1, tau=3
                )
                qml.RX(phi=phi, wires=q)
            self._cz_ring(hop=self.h2_hop)

            # 4) B_2^{(l)†} RZ(Θ_2) B_2^{(l)} with CIRC rows
            kind = (2 + l1) % 3  # (s + l) mod 3 with s=2
            for q in range(n):
                self._apply_B(wire=q, kind=kind, inverse=False)
            for q in range(n):
                phi = self._angle_from_group(
                    x=x, rows=self.rows_circ, s_rows=self.s_circ, l=l, q=q, s_bank=2, tau=1
                )
                qml.RZ(phi=phi, wires=q)
            for q in range(n):
                self._apply_B(wire=q, kind=kind, inverse=True)

            # 5) U_B = E1 · RY(Θ_e2) · E2
            self._cz_ring(hop=self.h2_hop)
            for q in range(n):
                phi = self._angle_from_group(
                    x=x, rows=self.rows_wal, s_rows=self.s_wal, l=l, q=q, s_bank=2, tau=2
                )
                qml.RY(phi=phi, wires=q)
            self._cz_ring(hop=1)

            # 6) B_4^{(l)†} RZ(Θ_4) B_4^{(l)} with CIRC rows
            kind = (4 + l1) % 3  # (s + l) mod 3 with s=4
            for q in range(n):
                self._apply_B(wire=q, kind=kind, inverse=False)
            for q in range(n):
                phi = self._angle_from_group(
                    x=x, rows=self.rows_circ, s_rows=self.s_circ, l=l, q=q, s_bank=4, tau=2
                )
                qml.RZ(phi=phi, wires=q)
            for q in range(n):
                self._apply_B(wire=q, kind=kind, inverse=True)

            # 7) Parity echo (deterministic triplets), optional
            if self.enable_parity_echo and self.p_par_triplets > 0:
                p = min(self.p_par_triplets, n // 3 if n >= 3 else 0)
                if p > 0:
                    step = max(1, n // p)
                    for t in range(p):
                        root = (t * step) % n
                        c1 = (root + 1) % n
                        c2 = (root + 2) % n
                        # fan-in
                        qml.CNOT(wires=[c1, root])
                        qml.CNOT(wires=[c2, root])
                        # parity rotation from first a_B rows of WAL group
                        phi = self._angle_from_group(
                            x=x, rows=self.rows_wal, s_rows=self.s_wal, l=l, q=t, s_bank=1, tau=1
                        )
                        qml.RZ(phi=phi, wires=root)
                        # uncompute
                        qml.CNOT(wires=[c2, root])
                        qml.CNOT(wires=[c1, root])
