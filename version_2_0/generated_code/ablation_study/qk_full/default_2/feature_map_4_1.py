import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional


class PH2H_LRSM_PB_QFM_v3(BaseFeatureMap):
    """PH2H-LRSM-PB-QFM-v3: Coherence-Aware Two-Head Paley–Hadamard feature map.

    Design summary (practical subset implementable inside a feature map):
    - Fixed logical layers L (default 8), two heads, per-layer entanglers.
    - Paley/Sylvester-Hadamard rows (R_avail rows) restricted to 80 columns mix inputs linearly.
    - Deterministic, coherence-aware row allocation using average absolute inner-product sorting.
    - Deterministic wrap-and-shift wire mapping across layers.
    - Damped per-layer encoding strength via alpha and d_min.
    - Optional ancilla mixer (disabled by default to avoid consuming a data qubit).

    Notes:
    - Heavy offline diagnostics (CKA/bootstrap/LOO/condition-number tuning) from the idea are not
      performed here; this class focuses on the circuit construction consistent with the design.
    - Implementation is independent of the number of qubits and works dynamically with any qubit count.

    Args:
        n_qubits (int): total number of device qubits.
        L (int, optional): number of logical layers. Defaults to 8.
        R_avail (int, optional): number of Hadamard rows available per head. Defaults to 1024.
        f (Optional[int], optional): rows per support (auto if None based on f_max table). Defaults to None.
        scale_z (float, optional): global scale for RZ encodings. Defaults to np.pi.
        scale_x (float, optional): global scale for RX encodings. Defaults to np.pi/2.
        alpha (float, optional): damping controller in [0,1]. Defaults to 0.4.
        d_min (float, optional): minimum damping floor. Defaults to 0.6.
        entangler_strength (float, optional): multiplicity of CZ ring per layer (>=1). Defaults to 1.0.
        use_ancilla (bool, optional): enable ancilla mixer (consumes one qubit). Defaults to False.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 8,
        R_avail: int = 1024,
        f: Optional[int] = None,
        scale_z: float = np.pi,
        scale_x: float = np.pi / 2,
        alpha: float = 0.4,
        d_min: float = 0.6,
        entangler_strength: float = 1.0,
        use_ancilla: bool = False,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters (core)
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.R_avail: int = int(R_avail)
        self.scale_z: float = float(scale_z)
        self.scale_x: float = float(scale_x)
        self.alpha: float = float(alpha)
        self.d_min: float = float(d_min)
        self.entangler_strength: int = max(1, int(round(entangler_strength)))
        self.use_ancilla: bool = bool(use_ancilla and n_qubits >= 2)

        # data-qubit count (reserve 1 qubit if ancilla used)
        self.Q_data: int = self.n_qubits - 1 if self.use_ancilla else self.n_qubits
        if self.Q_data <= 0:
            # force ancilla off if not enough qubits
            self.use_ancilla = False
            self.Q_data = self.n_qubits

        # constants
        self.input_dim: int = 80
        self.beta_stage1: float = 0.9  # target fill fraction for Stage-1 selection

        # build deterministic Hadamard-based mixing rows (Paley/Sylvester)
        self._build_hadamard_rows()

        # coherence-aware sorting and pool selection
        self._prepare_row_pools()

        # choose f automatically if not provided using f_max(Q) = floor(R_avail/(32Q))
        f_max = max(1, self.R_avail // (32 * max(1, self.Q_data)))
        self.f: int = int(f_max if f is None else max(1, int(f)))

        # Stage-1 quantile threshold selection on row-average coherence with deterministic fallback
        # If insufficient rows under threshold, deterministically reduce f down to 1.
        self.tau_threshold, self.f = self._stage1_threshold_and_f(self.f)

        # build per-support assignments (rows per support) with deterministic reuse if needed
        self.assignments = self._build_support_row_assignments()

        # per-layer damping sequence d_l in [d_min, 1]
        self.d_seq = self._build_damping_sequence()

        # simple per-layer scales (can be refined but deterministic)
        self.gamma_seq = np.array([self.scale_z for _ in range(self.L)], dtype=float)
        self.eta_seq = np.array([self.scale_x for _ in range(self.L)], dtype=float)

        # fixed deterministic sign pattern s_j over features
        self.s_vec = np.array([1.0 if (j % 2 == 0) else -1.0 for j in range(self.input_dim)], dtype=float)

    # -------------------- internal builders --------------------
    def _next_pow2(self, m: int) -> int:
        n = 1
        while n < m:
            n <<= 1
        return n

    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        """Construct Sylvester-type Hadamard matrix of order n (n must be power of 2)."""
        H = np.array([[1]], dtype=float)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k <<= 1
        return H

    def _build_hadamard_rows(self) -> None:
        # choose order N large enough for both columns (80) and rows (R_avail)
        N = self._next_pow2(max(self.input_dim, self.R_avail))
        H = self._sylvester_hadamard(N)  # shape (N,N), entries in {+1,-1}
        # restrict to first R_avail rows and first 80 columns; L2-normalize rows
        H_cut = H[: self.R_avail, : self.input_dim].astype(float)
        # normalize rows to unit l2 norm
        norms = np.linalg.norm(H_cut, axis=1, keepdims=True) + 1e-12
        self.F_base = H_cut / norms  # (R_avail, 80)
        # build head-specific matrices (simple deterministic diversification)
        self.F_head0 = self.F_base.copy()
        self.F_head1 = self.F_base[:, ::-1]  # reverse columns for head-1

    def _prepare_row_pools(self) -> None:
        # compute average absolute coherence per row using F_base (head-independent proxy)
        F = self.F_base  # (R_avail, 80)
        G = np.abs(F @ F.T)  # (R_avail, R_avail), diagonal ~1
        # average abs inner product against all other rows
        R = self.R_avail
        c = (np.sum(G, axis=1) - 1.0) / max(1, (R - 1))
        self.row_coherence = c
        # ascending by average coherence (deterministic tie-breaker by index)
        self.P_sorted = np.lexsort((np.arange(R, dtype=int), c))
        # coherence matrix cached for C_pool computations
        self._G_abs = G

    def _stage1_threshold_and_f(self, f_in: int) -> Tuple[float, int]:
        # quantiles over row-average coherences
        c = self.row_coherence
        S_total = 4 * self.L * max(1, self.Q_data)
        S_target = int(np.floor(self.beta_stage1 * S_total))
        f_eff = int(max(1, f_in))
        # candidate quantiles rising from 0.1 to 0.99 deterministically
        q_list = np.linspace(0.1, 0.99, 10)
        tau = float(np.quantile(c, 0.9))  # default
        for q in q_list:
            tau_q = float(np.quantile(c, q))
            count_ok = int(np.sum(c <= tau_q))
            if count_ok >= f_eff * S_target:
                tau = tau_q
                break
        # if still not enough, reduce f deterministically until feasible or f=1
        while np.sum(c <= tau) < f_eff * S_target and f_eff > 1:
            f_eff -= 1
        # if even f=1 cannot satisfy, accept tau and proceed with reuse (handled later)
        return tau, f_eff

    def _support_keys(self) -> List[Tuple[int, int, str, int]]:
        # keys over (head, layer, axis, qubit)
        keys = []
        axes = ("z", "x")
        for h in (0, 1):
            for l in range(self.L):
                for ax in axes:
                    for q in range(self.Q_data):
                        keys.append((h, l, ax, q))
        return keys

    def _build_support_row_assignments(self) -> Dict[Tuple[int, int, str, int], List[int]]:
        keys = self._support_keys()
        # choose pool from rows with c <= tau; fallback to full sorted list
        mask = self.row_coherence <= self.tau_threshold
        pool = self.P_sorted[mask[self.P_sorted]]
        if pool.size == 0:
            pool = self.P_sorted.copy()
        pool_list = pool.tolist()
        pool_len = len(pool_list)

        S_total = len(keys)
        need_rows = self.f * S_total
        assignments: Dict[Tuple[int, int, str, int], List[int]] = {}

        if pool_len >= need_rows:
            # no reuse: block-allocate by contiguous chunks
            rp = 0
            for key in keys:
                rows = pool_list[rp : rp + self.f]
                if len(rows) < self.f:
                    # wrap deterministically if slight mismatch
                    remain = self.f - len(rows)
                    rows += pool_list[0:remain]
                assignments[key] = rows
                rp += self.f
        else:
            # reuse: coherence-aware cycling with stride
            stride = max(1, pool_len // max(1, self.f))
            for idx, key in enumerate(keys):
                rows = [pool_list[(idx + k * stride) % pool_len] for k in range(self.f)]
                assignments[key] = rows

        # compute worst-case coherence bound C_pool over the selected pool (diagnostic)
        if len(pool_list) >= 2:
            Gp = self._G_abs[np.ix_(pool_list, pool_list)]
            Cp = float(np.max(Gp - np.eye(len(pool_list))))
        else:
            Cp = 0.0
        self.C_pool = max(0.0, Cp)
        return assignments

    def _build_damping_sequence(self) -> np.ndarray:
        if self.L <= 1:
            return np.array([1.0], dtype=float)
        d_seq = []
        for l in range(self.L):
            frac = l / (self.L - 1)
            d_l = max(self.d_min, 1.0 - self.alpha * frac)
            d_seq.append(d_l)
        return np.array(d_seq, dtype=float)

    def _permute_wires(self, head: int, layer: int) -> List[int]:
        # base order
        order = list(range(self.Q_data))
        # head-dependent reversal
        if head == 1:
            order = list(reversed(order))
        # wrap-and-shift by layer+head
        shift = (layer + head) % max(1, self.Q_data)
        order = order[shift:] + order[:shift]
        return order

    def _rows_for(self, head: int, layer: int, axis: str, q: int) -> List[int]:
        return self.assignments[(head, layer, axis, q)]

    def _F_for_head(self, head: int) -> np.ndarray:
        return self.F_head0 if head == 0 else self.F_head1

    def _angle_from_rows(self, Fh: np.ndarray, rows: List[int], x: np.ndarray) -> float:
        # combine f row projections with 1/sqrt(f) normalization and deterministic sign s
        if len(rows) == 0:
            return 0.0
        contrib = 0.0
        sx = self.s_vec * x  # shape (80,)
        for r in rows:
            contrib += float(np.dot(Fh[r, :], sx))
        contrib /= np.sqrt(max(1, len(rows)))
        return contrib

    def _ancilla_angle(self, x: np.ndarray) -> float:
        # small mixer angle from global signed sum
        val = float(np.dot(self.s_vec, x)) / np.sqrt(self.input_dim)
        return 0.6 * np.pi * val

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the PH2H-LRSM-PB-QFM-v3 feature map.
        The input data is a sample of MNIST image data, decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        # defensive casting
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Expected input of shape (80,), got {x.shape}.")

        # optional ancilla wire at the end
        anc_wire = self.Q_data if self.use_ancilla else None

        # initialize data qubits in Hadamard superposition
        for w in range(self.Q_data):
            qml.Hadamard(wires=w)

        # optional ancilla mixer (fold-safe default: disabled)
        if self.use_ancilla and anc_wire is not None:
            qml.Hadamard(wires=anc_wire)
            qml.RZ(phi=self._ancilla_angle(x), wires=anc_wire)
            qml.Hadamard(wires=anc_wire)

        # two heads, L layers each
        for h in (0, 1):
            Fh = self._F_for_head(h)
            for l in range(self.L):
                d_l = float(self.d_seq[l])
                # per-qubit encodings with wrap-and-shift mapping
                for q in range(self.Q_data):
                    wire = (q + l + h) % self.Q_data

                    rows_z = self._rows_for(h, l, "z", q)
                    rows_x = self._rows_for(h, l, "x", q)

                    theta_z = d_l * float(self.gamma_seq[l]) * self._angle_from_rows(Fh, rows_z, x)
                    theta_x = d_l * float(self.eta_seq[l]) * self._angle_from_rows(Fh, rows_x, x)

                    qml.RZ(phi=theta_z, wires=wire)
                    qml.RX(phi=theta_x, wires=wire)

                # entangler: CZ ring conjugated by deterministic permutation
                perm = self._permute_wires(h, l)
                for _ in range(self.entangler_strength):
                    for i in range(self.Q_data):
                        a = perm[i]
                        b = perm[(i + 1) % self.Q_data]
                        if a != b:
                            qml.CZ(wires=[a, b])

                # weak ancilla-data coupling per layer (optional)
                if self.use_ancilla and anc_wire is not None and self.Q_data > 0:
                    target = perm[0]
                    qml.CZ(wires=[anc_wire, target])

        # no measurements here as required
