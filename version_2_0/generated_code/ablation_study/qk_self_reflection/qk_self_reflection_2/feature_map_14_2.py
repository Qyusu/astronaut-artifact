import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Optional, Tuple


class HCLambdaDualMaskEchoEdgeDitherLCG(BaseFeatureMap):
    """HC-λ-DualMaskEcho-EdgeDither-LCG feature map.

    Head-superposed dual-mask echo with layer-dithered edge sets and detuned two-qubit scales.
    Device independent; angles are linear in input x. Defaults are tuned for a 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): circuit depth (number of pre/echo/post blocks). Defaults to 3.
        lambda_bandwidth (Optional[float], optional): global data bandwidth λ. If None, set by Lipschitz bound. Defaults to None.
        l_k_target (float, optional): target Lipschitz upper bound for the kernel. Defaults to 0.7.
        beta0_x (float, optional): base two-qubit scale for pre IsingXX edges. Defaults to float(np.pi/72).
        beta0_z (float, optional): base two-qubit scale for post IsingZZ edges. Defaults to float(np.pi/48).
        delta_c (float, optional): ancilla RZ (coin) scale for dual-mask echo. Defaults to float(np.pi/10).
        delta_cw (float, optional): ancilla↔work ZZ scale for dual-mask echo. Defaults to float(np.pi/20).
        detune_eta (float, optional): detuning factor for post block (0<η≤1). Defaults to 0.85.
        tau (float, optional): per-entry cap for dictionary rows (|a_{i,j}| ≤ τ). Defaults to 0.34.
        seed (int, optional): LCG seed for deterministic row generation. Defaults to 777.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        lambda_bandwidth: Optional[float] = None,
        l_k_target: float = 0.7,
        beta0_x: float = float(np.pi / 72.0),
        beta0_z: float = float(np.pi / 48.0),
        delta_c: float = float(np.pi / 10.0),
        delta_cw: float = float(np.pi / 20.0),
        detune_eta: float = 0.85,
        tau: float = 0.34,
        seed: int = 777,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(max(1, n_layers))
        self.l_k_target: float = float(l_k_target)
        self.beta0_x: float = float(beta0_x)
        self.beta0_z: float = float(beta0_z)
        self.delta_c: float = float(delta_c)
        self.delta_cw: float = float(delta_cw)
        self.detune_eta: float = float(detune_eta)
        self.tau: float = float(tau)
        self.seed: int = int(seed)

        # wire layout: one head ancilla if available
        self.has_head: bool = self.n_qubits >= 2
        self.head_wire: Optional[int] = 0 if self.has_head else None
        self.work_wires: List[int] = list(range(1, self.n_qubits)) if self.has_head else list(range(self.n_qubits))
        self.n_work: int = len(self.work_wires)

        # layer coefficients c_ℓ
        self._c_list: List[float] = [1.0, float(np.sqrt(2) / 2.0), float(np.sqrt(3) / 2.0), float(np.sqrt(5) / 3.0)]

        # dictionary cache (built lazily for observed input dimension)
        self._dict_rows: Optional[np.ndarray] = None
        self._dict_d: Optional[int] = None
        self._row_ptr: int = 0
        self._g_max_actual: float = self.tau

        # strides for layer-dithered edge sets (computed per n_work later)
        # bandwidth λ: initialize conservatively via analytic Lipschitz bound with tau
        n_rot_est = self._estimate_n_rot_analytic()
        gmax_bound = min(1.0, max(self.tau, 1e-9))
        denom = max(1, n_rot_est) * gmax_bound
        lam_max = self.l_k_target / denom
        lam_default = 0.9 * lam_max
        if lambda_bandwidth is None:
            self.lambda_bandwidth: float = float(lam_default)
        else:
            self.lambda_bandwidth = float(min(lambda_bandwidth, 0.95 * lam_max))

    # ------------------------------ helpers ------------------------------

    def _estimate_n_rot_analytic(self) -> int:
        """Conservative analytic count of data-dependent rotation generators.
        Counts single-qubit (pre+post), work-work two-qubit per layer (assuming ring),
        and ancilla-work echo couplings (pos+neg). Used for initial λ bound.
        """
        n = self.n_work
        if n <= 0:
            return 0
        # singles: RX,RZ,RY pre and post per work qubit
        singles = 6 * n
        # work-work edges per layer (assume at least a ring)
        ww_edges = max(0, n - 1)
        # ancilla-work ZZ per layer (pos+neg)
        aw = (2 * n) if self.has_head else 0
        # ancilla RZ on head (pos+neg)
        head_rz = 2 if self.has_head else 0
        per_layer = singles + 2 * ww_edges + aw + head_rz
        return self.n_layers * per_layer

    def _lcg(self, state: int) -> int:
        # 32-bit LCG parameters
        a = 1103515245
        c = 12345
        m = 2 ** 31
        return (a * state + c) % m

    def _lcg_uniform(self, state: int) -> Tuple[float, int]:
        state = self._lcg(state)
        return (state / float(2 ** 31)), state

    def _support_sizes(self) -> List[int]:
        base = [3, 4, 9, 12]
        sizes = [s for s in base if (1.0 / s) <= self.tau + 1e-12]
        if not sizes:
            s_min = int(math.ceil(1.0 / max(1e-6, self.tau)))
            sizes = [s_min]
        return sizes

    def _gen_rows_sparse(self, d: int, n_rows: int) -> np.ndarray:
        """Generate deterministic sparse rows with ℓ1 normalization and entry cap τ.
        Ensures coverage multiplicity ≥ 2 for each coordinate.
        """
        sizes = self._support_sizes()
        rows: List[np.ndarray] = []
        min_rows = max(2 * d, n_rows)
        state = (self.seed ^ (self.n_qubits << 7) ^ (self.n_layers << 13)) & 0x7FFFFFFF

        # enforce coverage: two rows per coordinate
        for j in range(d):
            for b in (1, 2):
                s = sizes[(j + b) % len(sizes)]
                idxs = [j]
                cur = state
                while len(idxs) < s:
                    r, cur = self._lcg_uniform(cur)
                    cand = int(r * d) % d
                    if cand not in idxs:
                        idxs.append(cand)
                state = cur
                row = np.zeros(d, dtype=float)
                mag = 1.0 / float(s)
                for ii in idxs:
                    r, state = self._lcg_uniform(state)
                    sign = 1.0 if r < 0.5 else -1.0
                    val = np.clip(sign * mag, -self.tau, self.tau)
                    row[ii] = val
                s1 = np.sum(np.abs(row))
                if s1 > 0:
                    row = row / s1
                rows.append(row)

        # fill more rows deterministically if needed
        while len(rows) < min_rows:
            s = sizes[len(rows) % len(sizes)]
            idxs = []
            cur = state
            while len(idxs) < s:
                r, cur = self._lcg_uniform(cur)
                cand = int(r * d) % d
                if cand not in idxs:
                    idxs.append(cand)
            state = cur
            row = np.zeros(d, dtype=float)
            mag = 1.0 / float(s)
            for ii in idxs:
                r, state = self._lcg_uniform(state)
                sign = 1.0 if r < 0.5 else -1.0
                row[ii] = np.clip(sign * mag, -self.tau, self.tau)
            s1 = np.sum(np.abs(row))
            if s1 > 0:
                row = row / s1
            rows.append(row)

        rows_arr = np.stack(rows, axis=0)
        self._g_max_actual = float(np.max(np.abs(rows_arr))) if rows_arr.size > 0 else self.tau
        return rows_arr

    def _prepare_rows(self, d: int, needed: int) -> None:
        if (self._dict_rows is None) or (self._dict_d != d) or (self._dict_rows.shape[0] < max(2 * d, needed)):
            self._dict_rows = self._gen_rows_sparse(d=d, n_rows=needed)
            self._dict_d = d
            self._row_ptr = 0

    def _next_row(self) -> np.ndarray:
        assert self._dict_rows is not None
        r = self._dict_rows[self._row_ptr]
        self._row_ptr = (self._row_ptr + 1) % self._dict_rows.shape[0]
        return r

    def _edge_pairs(self, stride: int) -> List[Tuple[int, int]]:
        if self.n_work < 2:
            return []
        pairs = set()
        for i in range(self.n_work):
            j = (i + stride) % self.n_work
            a, b = (i, j) if i < j else (j, i)
            if a != b:
                pairs.add((a, b))
        return sorted(list(pairs))

    def _dither_strides(self) -> Tuple[List[int], List[int]]:
        """Generate two stride lists (for pre XX and post ZZ) that are pairwise coprime with n_work
        and distinct to reduce resonance."""
        if self.n_work < 2:
            return ([], [])
        S: List[int] = []
        for s in range(1, self.n_work):
            if math.gcd(s, self.n_work) == 1:
                S.append(s)
        if not S:
            S = [1]
        # pick up to 3 strides for each family, offset to differ
        sx = [S[i % len(S)] for i in range(0, min(3, len(S)))]
        sz = [S[(i + 1) % len(S)] for i in range(0, min(3, len(S)))]
        return sx, sz

    def _walsh_masks(self, d: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return two orthogonal ±1 masks (Walsh-like) of length d."""
        # m1: (+,-,+,-,...) ; m2: (++,--,...) ; both orthogonal when d multiple of 4
        m1 = np.ones(d, dtype=float)
        m1[1::2] = -1.0
        m2 = np.ones(d, dtype=float)
        for i in range(d):
            if (i % 4) in (2, 3):
                m2[i] = -1.0
        return m1, m2

    def _saw_pairs(self) -> List[Tuple[int, int]]:
        """Pairs of work indices for the self-inverse permutation S_aw (distance-maximizing)."""
        pairs: List[Tuple[int, int]] = []
        for i in range(self.n_work // 2):
            j = self.n_work - 1 - i
            if i < j:
                pairs.append((i, j))
        return pairs

    def _apply_saw(self) -> None:
        pairs = self._saw_pairs()
        for (i_idx, j_idx) in pairs:
            wi = self.work_wires[i_idx]
            wj = self.work_wires[j_idx]
            qml.SWAP(wires=[wi, wj])

    # ------------------------------ circuit ------------------------------

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            return
        x = np.asarray(x, dtype=float)
        d = int(x.shape[0])

        if self.n_work == 0:
            return

        # edge dithering per layer
        sx_list, sz_list = self._dither_strides()
        pre_edges: List[List[Tuple[int, int]]] = []
        post_edges: List[List[Tuple[int, int]]] = []
        for ell in range(self.n_layers):
            sx = sx_list[ell % max(1, len(sx_list))] if self.n_work >= 2 else 1
            sz = sz_list[ell % max(1, len(sz_list))] if self.n_work >= 2 else 1
            pre_edges.append(self._edge_pairs(stride=sx))
            post_edges.append(self._edge_pairs(stride=sz))

        # count needed rows and prepare dictionary
        needed_rows = 0
        for ell in range(self.n_layers):
            # 3 per qubit pre + 3 per qubit post
            needed_rows += 6 * self.n_work
            # pre edges (XX)
            needed_rows += len(pre_edges[ell])
            # post edges (ZZ)
            needed_rows += len(post_edges[ell])
            # dual-mask echo rows: ancilla RZ (pos+neg) + ancilla-work ZZ per work (pos+neg)
            if self.has_head:
                needed_rows += 2 + 2 * self.n_work
        self._prepare_rows(d=d, needed=needed_rows)

        # refine λ using actual G_max and actual N_rot
        n_rot = 0
        for ell in range(self.n_layers):
            n_rot += 6 * self.n_work  # singles
            n_rot += 2 * len(pre_edges[ell])  # two-qubit XX counted as distinct
            n_rot += 2 * len(post_edges[ell])  # two-qubit ZZ
            if self.has_head:
                n_rot += (2 * self.n_work) + 2  # ancilla-work ZZ pos+neg and head RZ pos+neg
        gmax = max(self._g_max_actual, 1e-9)
        lam_clip = self.l_k_target / (max(1, n_rot) * gmax)
        lam = float(min(self.lambda_bandwidth, 0.98 * lam_clip))

        # head preparation (|+>)
        if self.has_head:
            qml.Hadamard(wires=self.head_wire)

        # masks for dual-mask echo
        m_pre, m_post = self._walsh_masks(d=d)

        # layers
        for ell in range(self.n_layers):
            c0 = self._c_list[ell % len(self._c_list)]
            c1 = self._c_list[(ell + 1) % len(self._c_list)]
            c2 = self._c_list[(ell + 2) % len(self._c_list)]
            c3 = self._c_list[(ell + 3) % len(self._c_list)]

            # Pre: head-controlled single-qubit encoders (RX, RZ, RY)
            for w in self.work_wires:
                gx = self._next_row(); gz = self._next_row(); gy = self._next_row()
                vx = float(np.dot(gx, x)); vz = float(np.dot(gz, x)); vy = float(np.dot(gy, x))
                thx = float(np.clip(lam * (np.pi / 2.0) * c0 * vx, -np.pi, np.pi))
                thz = float(np.clip(lam * (np.pi) * c1 * vz, -np.pi, np.pi))
                thy = float(np.clip(lam * (np.pi / np.sqrt(2.0)) * c2 * vy, -np.pi, np.pi))
                if self.has_head:
                    qml.ctrl(qml.RX, control=self.head_wire)(phi=thx, wires=w)
                    qml.ctrl(qml.RZ, control=self.head_wire)(phi=thz, wires=w)
                    qml.ctrl(qml.RY, control=self.head_wire)(phi=thy, wires=w)
                else:
                    qml.RX(phi=thx, wires=w)
                    qml.RZ(phi=thz, wires=w)
                    qml.RY(phi=thy, wires=w)

            # Pre: head-controlled IsingXX on dithered edges
            if self.n_work >= 2:
                for (i_idx, j_idx) in pre_edges[ell]:
                    wi = self.work_wires[i_idx]; wj = self.work_wires[j_idx]
                    r_pre = self._next_row()
                    val = float(np.dot(r_pre, x))
                    ang = float(np.clip(lam * self.beta0_x * c3 * val, -np.pi, np.pi))
                    if self.has_head:
                        qml.ctrl(qml.IsingXX, control=self.head_wire)(phi=ang, wires=[wi, wj])
                    else:
                        qml.IsingXX(phi=ang, wires=[wi, wj])

            # Dual-mask echo (ancilla/head involved)
            if self.has_head and self.n_work >= 1:
                # S_aw · C_pos · S_aw · C_neg (self-inverse permutation)
                # C_pos with m_pre
                self._apply_saw()
                # head coin RZ
                wa = self._next_row()
                ang_head = float(np.clip(lam * self.delta_c * float(np.dot(m_pre * wa, x)), -np.pi, np.pi))
                qml.RZ(phi=ang_head, wires=self.head_wire)
                # ancilla-work ZZ couplings
                for w in self.work_wires:
                    paw = self._next_row()
                    ang_aw = float(np.clip(0.5 * lam * self.delta_cw * float(np.dot(m_pre * paw, x)), -np.pi, np.pi))
                    qml.IsingZZ(phi=ang_aw, wires=[self.head_wire, w])
                self._apply_saw()
                # C_neg with m_post (negative angles)
                wa2 = self._next_row()
                ang_head_n = float(np.clip(-lam * self.delta_c * float(np.dot(m_post * wa2, x)), -np.pi, np.pi))
                qml.RZ(phi=ang_head_n, wires=self.head_wire)
                for w in self.work_wires:
                    paw2 = self._next_row()
                    ang_aw_n = float(np.clip(-0.5 * lam * self.delta_cw * float(np.dot(m_post * paw2, x)), -np.pi, np.pi))
                    qml.IsingZZ(phi=ang_aw_n, wires=[self.head_wire, w])

            # Post: head-controlled single-qubit encoders (detuned)
            for w in self.work_wires:
                gx2 = self._next_row(); gz2 = self._next_row(); gy2 = self._next_row()
                vx2 = float(np.dot(gx2, x)); vz2 = float(np.dot(gz2, x)); vy2 = float(np.dot(gy2, x))
                thx2 = float(np.clip(self.detune_eta * lam * (np.pi / 2.0) * c0 * vx2, -np.pi, np.pi))
                thz2 = float(np.clip(self.detune_eta * lam * (np.pi) * c1 * vz2, -np.pi, np.pi))
                thy2 = float(np.clip(self.detune_eta * lam * (np.pi / np.sqrt(2.0)) * c2 * vy2, -np.pi, np.pi))
                if self.has_head:
                    qml.ctrl(qml.RX, control=self.head_wire)(phi=thx2, wires=w)
                    qml.ctrl(qml.RZ, control=self.head_wire)(phi=thz2, wires=w)
                    qml.ctrl(qml.RY, control=self.head_wire)(phi=thy2, wires=w)
                else:
                    qml.RX(phi=thx2, wires=w)
                    qml.RZ(phi=thz2, wires=w)
                    qml.RY(phi=thy2, wires=w)

            # Post: head-controlled IsingZZ on dithered edges (detuned)
            if self.n_work >= 2:
                for (i_idx, j_idx) in post_edges[ell]:
                    wi = self.work_wires[i_idx]; wj = self.work_wires[j_idx]
                    r_post = self._next_row()
                    val = float(np.dot(r_post, x))
                    ang = float(np.clip(self.detune_eta * lam * self.beta0_z * c3 * val, -np.pi, np.pi))
                    if self.has_head:
                        qml.ctrl(qml.IsingZZ, control=self.head_wire)(phi=ang, wires=[wi, wj])
                    else:
                        qml.IsingZZ(phi=ang, wires=[wi, wj])

        # end: no measurement
        return
