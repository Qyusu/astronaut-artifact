import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Optional, Tuple


class HCLambdaDetunedEchoLatinLCG(BaseFeatureMap):
    """HC-λ-DetunedEcho-Latin-LCG feature map.

    Head-superposed controlled encoders with detuned ancilla–work echo and Latin-scheduled X-tap.
    Works with any number of qubits; defaults tuned for a 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): depth (encoder/mixer/encoder blocks). Defaults to 3.
        lambda_bandwidth (float | None, optional): data bandwidth λ. If None, set via analytic Lipschitz bound. Defaults to None.
        l_k_target (float, optional): kernel Lipschitz target (upper bound). Defaults to 0.75.
        beta0_x (float, optional): base two-qubit data-phase coefficient for pre block. Defaults to np.pi/96.
        beta0_z (float, optional): base two-qubit data-phase coefficient for post block. Defaults to np.pi/64.
        tau (float, optional): per-entry cap for dictionary rows (|g_{i,j}| ≤ τ). Defaults to 0.34.
        detune_eta (float, optional): echo detuning factor (0<η≤1). Defaults to 0.85.
        tap_strength (float, optional): Latin X-tap constant scaling. Defaults to 0.12.
        seed (int, optional): LCG seed (deterministic). Defaults to 777.
        strides (Optional[List[int]], optional): entangler strides; if None, chosen coprime to n_work. Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        lambda_bandwidth: Optional[float] = None,
        l_k_target: float = 0.75,
        beta0_x: float = float(np.pi / 96.0),
        beta0_z: float = float(np.pi / 64.0),
        tau: float = 0.34,
        detune_eta: float = 0.85,
        tap_strength: float = 0.12,
        seed: int = 777,
        strides: Optional[List[int]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        self.l_k_target: float = float(l_k_target)
        self.beta0_x: float = float(beta0_x)
        self.beta0_z: float = float(beta0_z)
        self.tau: float = float(tau)
        self.detune_eta: float = float(detune_eta)
        self.tap_strength: float = float(tap_strength)
        self.seed: int = int(seed)

        # wire partition: one head ancilla if possible
        self.has_head: bool = self.n_qubits >= 2
        self.head_wire: Optional[int] = 0 if self.has_head else None
        self.work_wires: List[int] = list(range(1, self.n_qubits)) if self.has_head else list(range(self.n_qubits))
        self.n_work: int = len(self.work_wires)

        # entangler strides (ring + coprime jumps)
        if self.n_work >= 2:
            if strides is None:
                self.strides: List[int] = self._default_strides(self.n_work)
            else:
                self.strides = [s for s in strides if 1 <= s < self.n_work]
                if not self.strides:
                    self.strides = self._default_strides(self.n_work)
        else:
            self.strides = []

        # layer scalings c_ℓ
        self._c_list: List[float] = [1.0, float(np.sqrt(2) / 2.0), float(np.sqrt(3) / 2.0), float(np.sqrt(5) / 3.0)]

        # conservative analytic Lipschitz bound to set λ
        n_rot = self._estimate_n_rot()
        g_max_bound = min(1.0, max(self.tau, 1e-9))
        denom = max(1, n_rot) * g_max_bound
        lam_max = self.l_k_target / denom
        lam_default = 0.9 * lam_max
        if lambda_bandwidth is None:
            self.lambda_bandwidth: float = float(lam_default)
        else:
            self.lambda_bandwidth = float(min(lambda_bandwidth, 0.95 * lam_max))

        # echp pulse base angle (data-independent small CRX per layer)
        self._echo_base: float = float(0.5 * self.lambda_bandwidth * np.pi / max(1, self.n_layers))

        # dictionary cache (built lazily based on input dim)
        self._dict_rows: Optional[np.ndarray] = None
        self._dict_d: Optional[int] = None
        self._row_ptr: int = 0
        self._g_max_actual: float = g_max_bound

    # ------------------------------ helpers ------------------------------

    def _default_strides(self, n: int) -> List[int]:
        """Return a small list of strides coprime to n (device independent)."""
        strides = []
        for s in range(1, n):
            if math.gcd(s, n) == 1:
                strides.append(s)
            if len(strides) >= 3:
                break
        if not strides:
            strides = [1]
        return strides

    def _estimate_n_rot(self) -> int:
        """Conservative count of data-dependent rotation generators for Lipschitz bound."""
        if self.n_work <= 0:
            return 0
        if self.n_work == 1:
            # pre/post: RX, RZ, RY each, counted twice
            return self.n_layers * 6
        # per layer: single-qubit 6*n_work (pre+post), two-qubit data phases ~ 2*n_work (pre+post)
        per_layer = 6 * self.n_work + 2 * self.n_work
        return self.n_layers * per_layer

    def _edge_pairs(self, stride: int) -> List[Tuple[int, int]]:
        """Return undirected ring edges on work indices [0..n_work-1] for a given stride."""
        if self.n_work < 2:
            return []
        pairs = set()
        for i in range(self.n_work):
            j = (i + stride) % self.n_work
            a, b = (i, j) if i < j else (j, i)
            if a != b:
                pairs.add((a, b))
        return sorted(list(pairs))

    # ----- LCG-based sparse dictionary generation with coverage and caps -----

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
        # Allowable supports respecting cap (ensure 1/s ≤ tau)
        base = [3, 4, 9, 12]
        sizes = [s for s in base if (1.0 / s) <= self.tau + 1e-12]
        if not sizes:
            # fallback to minimal feasible size
            s_min = int(math.ceil(1.0 / max(1e-6, self.tau)))
            sizes = [s_min]
        return sizes

    def _gen_rows_sparse(self, d: int, n_rows: int) -> np.ndarray:
        """Generate sparse rows with ℓ1 normalization, per-entry cap, and coverage ≥ 2 per coordinate.
        Deterministic given (d, n_rows, seed, n_qubits, n_layers).
        """
        sizes = self._support_sizes()
        # ensure at least 2*d rows for coverage
        min_rows = max(2 * d, n_rows)
        rows: List[np.ndarray] = []
        state = (self.seed ^ (self.n_qubits << 7) ^ (self.n_layers << 13)) & 0x7FFFFFFF

        # First pass: enforce coverage (two rows per coordinate)
        for j in range(d):
            # Row 1 covering j
            s = sizes[(j + 1) % len(sizes)]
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
            signs = []
            for _ in range(s):
                r, state = self._lcg_uniform(state)
                signs.append(1.0 if r < 0.5 else -1.0)
            for t, ii in enumerate(idxs):
                val = signs[t] * mag
                # cap (mag already ≤ tau by construction)
                val = np.clip(val, -self.tau, self.tau)
                row[ii] = val
            # ℓ1 renorm
            s1 = np.sum(np.abs(row))
            if s1 > 0:
                row = row / s1
            rows.append(row)

            # Row 2 covering j (different neighbors)
            s = sizes[(j + 2) % len(sizes)]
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
            signs = []
            for _ in range(s):
                r, state = self._lcg_uniform(state)
                signs.append(1.0 if r < 0.5 else -1.0)
            for t, ii in enumerate(idxs):
                val = signs[t] * mag
                val = np.clip(val, -self.tau, self.tau)
                row[ii] = val
            s1 = np.sum(np.abs(row))
            if s1 > 0:
                row = row / s1
            rows.append(row)

        # Additional rows if needed
        while len(rows) < min_rows:
            s = sizes[len(rows) % len(sizes)]
            cur = state
            idxs = []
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
                val = sign * mag
                val = np.clip(val, -self.tau, self.tau)
                row[ii] = val
            s1 = np.sum(np.abs(row))
            if s1 > 0:
                row = row / s1
            rows.append(row)

        rows_arr = np.stack(rows, axis=0)
        # actual G_max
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

    # ------------------------------ circuit ------------------------------

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # basic guards
        if x is None:
            return
        x = np.asarray(x, dtype=float)
        d = int(x.shape[0])

        # compute per-layer edges (on work indices)
        layer_edges: List[List[Tuple[int, int]]] = []
        for ell in range(self.n_layers):
            stride = self.strides[ell % len(self.strides)] if self.n_work >= 2 and self.strides else 1
            layer_edges.append(self._edge_pairs(stride=stride))

        # estimate N_rot for this config and set safe λ using actual G_max if known
        if self.n_work <= 0:
            return
        n_rot = 0
        if self.n_work == 1:
            n_rot = self.n_layers * 6
        else:
            for ell in range(self.n_layers):
                n_rot += 6 * self.n_work + 2 * len(layer_edges[ell])
        # prepare rows
        needed_rows = 0
        if self.n_work == 1:
            needed_rows = self.n_layers * 6
        else:
            needed_rows = sum(6 * self.n_work + 2 * len(layer_edges[ell]) for ell in range(self.n_layers))
        self._prepare_rows(d=d, needed=needed_rows)

        # refine λ with actual G_max
        gmax = max(self._g_max_actual, 1e-9)
        lam_clip = self.l_k_target / (max(1, n_rot) * gmax)
        lam = min(self.lambda_bandwidth, 0.98 * lam_clip)
        # echo pulse recalibration
        echo_angle = 0.5 * lam * np.pi / max(1, self.n_layers)

        # head preparation
        if self.has_head:
            qml.Hadamard(wires=self.head_wire)

        # Latin X-tap groups count
        groups = max(1, min(3, self.n_work))

        # main layers
        for ell in range(self.n_layers):
            c0 = self._c_list[ell % len(self._c_list)]
            c1 = self._c_list[(ell + 1) % len(self._c_list)]
            c2 = self._c_list[(ell + 2) % len(self._c_list)]
            c3 = self._c_list[(ell + 3) % len(self._c_list)]

            # Pre: controlled single-qubit data encoders
            for w_idx, w in enumerate(self.work_wires):
                # projections (linear in x)
                g_tx = self._next_row()
                g_tz = self._next_row()
                g_ty = self._next_row()
                vx = float(np.dot(g_tx, x))
                vz = float(np.dot(g_tz, x))
                vy = float(np.dot(g_ty, x))
                theta_x = lam * (np.pi / 2.0) * c0 * vx
                theta_z = lam * (np.pi) * c1 * vz
                theta_y = lam * (np.pi / np.sqrt(2.0)) * c2 * vy
                # clip to [-pi, pi]
                theta_x = float(np.clip(theta_x, -np.pi, np.pi))
                theta_z = float(np.clip(theta_z, -np.pi, np.pi))
                theta_y = float(np.clip(theta_y, -np.pi, np.pi))
                if self.has_head:
                    qml.ctrl(qml.RX, control=self.head_wire)(phi=theta_x, wires=w)
                    qml.ctrl(qml.RZ, control=self.head_wire)(phi=theta_z, wires=w)
                    qml.ctrl(qml.RY, control=self.head_wire)(phi=theta_y, wires=w)
                else:
                    qml.RX(phi=theta_x, wires=w)
                    qml.RZ(phi=theta_z, wires=w)
                    qml.RY(phi=theta_y, wires=w)

            # Pre: controlled two-qubit ZZ data phases
            if self.n_work >= 2:
                for (i_idx, j_idx) in layer_edges[ell]:
                    wi = self.work_wires[i_idx]
                    wj = self.work_wires[j_idx]
                    r_pre = self._next_row()
                    val = float(np.dot(r_pre, x))
                    angle = lam * self.beta0_x * c3 * val
                    angle = float(np.clip(angle, -np.pi, np.pi))
                    if self.has_head:
                        qml.ctrl(qml.IsingZZ, control=self.head_wire)(phi=angle, wires=[wi, wj])
                    else:
                        qml.IsingZZ(phi=angle, wires=[wi, wj])

            # Ancilla–work echo (detuned) - split around mixer
            if self.has_head and self.n_work >= 1:
                for w in self.work_wires:
                    qml.CRX(phi=echo_angle, wires=[self.head_wire, w])

            # Work-only mixer M: ring CZ at stride 1 and Latin X taps (data-independent)
            if self.n_work >= 2:
                for (i_idx, j_idx) in self._edge_pairs(stride=1):
                    wi = self.work_wires[i_idx]
                    wj = self.work_wires[j_idx]
                    qml.CZ(wires=[wi, wj])
            # Latin-scheduled X taps
            if self.n_work >= 1:
                tap = float(self.tap_strength * lam * (np.pi / 4.0))
                for w_idx, w in enumerate(self.work_wires):
                    if (w_idx + ell) % groups == 0:
                        qml.RX(phi=tap, wires=w)

            # Ancilla–work echo (detuned inverse)
            if self.has_head and self.n_work >= 1:
                for w in self.work_wires:
                    qml.CRX(phi=-self.detune_eta * echo_angle, wires=[self.head_wire, w])

            # Post: controlled single-qubit data encoders with detuned echo (sign flip on Z)
            for w_idx, w in enumerate(self.work_wires):
                g_tx2 = self._next_row()
                g_tz2 = self._next_row()
                g_ty2 = self._next_row()
                vx2 = float(np.dot(g_tx2, x))
                vz2 = float(np.dot(g_tz2, x))
                vy2 = float(np.dot(g_ty2, x))
                theta_x2 = self.detune_eta * lam * (np.pi / 2.0) * c0 * vx2
                theta_z2 = -self.detune_eta * lam * (np.pi) * c1 * vz2
                theta_y2 = self.detune_eta * lam * (np.pi / np.sqrt(2.0)) * c2 * vy2
                theta_x2 = float(np.clip(theta_x2, -np.pi, np.pi))
                theta_z2 = float(np.clip(theta_z2, -np.pi, np.pi))
                theta_y2 = float(np.clip(theta_y2, -np.pi, np.pi))
                if self.has_head:
                    qml.ctrl(qml.RX, control=self.head_wire)(phi=theta_x2, wires=w)
                    qml.ctrl(qml.RZ, control=self.head_wire)(phi=theta_z2, wires=w)
                    qml.ctrl(qml.RY, control=self.head_wire)(phi=theta_y2, wires=w)
                else:
                    qml.RX(phi=theta_x2, wires=w)
                    qml.RZ(phi=theta_z2, wires=w)
                    qml.RY(phi=theta_y2, wires=w)

            # Post: controlled two-qubit ZZ data phases
            if self.n_work >= 2:
                for (i_idx, j_idx) in layer_edges[ell]:
                    wi = self.work_wires[i_idx]
                    wj = self.work_wires[j_idx]
                    r_post = self._next_row()
                    val = float(np.dot(r_post, x))
                    angle = lam * self.beta0_z * c3 * val
                    angle = float(np.clip(angle, -np.pi, np.pi))
                    if self.has_head:
                        qml.ctrl(qml.IsingZZ, control=self.head_wire)(phi=angle, wires=[wi, wj])
                    else:
                        qml.IsingZZ(phi=angle, wires=[wi, wj])

        # done (no measurements)
        return
