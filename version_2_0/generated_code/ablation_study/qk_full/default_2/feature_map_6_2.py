import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, gcd, pi, sqrt
from typing import Dict, List, Tuple, Literal, Any


class PH2H_SSWAL_MixPB3_RxRzRx(BaseFeatureMap):
    """PH2H-SSWAL-MixPB3-RxRzRx: Hybrid Singletons + DCT Bands with Rx-Rz-Rx micro-blocks.

    Deterministic, Q-agnostic canonical schedule with ancilla-controlled two-head double-pass and
    global linear scaling. Encodings are linear in x and non-trainable.

    Args:
        n_qubits (int): number of qubits on the device (>= 1). If >=2, last qubit is ancilla.
        canonical (bool): use Q-agnostic canonical schedule if True; else Q-adaptive. Default True.
        Q0 (int): canonical abstract qubit count (used when canonical=True). Default 16.
        L0 (int | None): canonical abstract layer count (default ceil(80/Q0)).
        f_support (int): sparse support size for walker-generated supports. Default 6.
        tau_z_nom (float): nominal RZ angle scale before global scaling. Default pi.
        tau_x_nom (float): nominal RX angle scale before global scaling. Default pi/2.
        delta_nom (float): nominal ancilla mixer angle before global scaling. Default pi/3.
        theta_cap (float): global angle cap for deterministic scaling. Default pi.
        s_w (int): ancilla mixer sparse support size. Default 6.
    """

    # ------------------------------
    # Construction
    # ------------------------------
    def __init__(
        self,
        n_qubits: int,
        canonical: bool = True,
        Q0: int = 16,
        L0: int | None = None,
        f_support: int = 6,
        tau_z_nom: float = pi,
        tau_x_nom: float = pi / 2.0,
        delta_nom: float = pi / 3.0,
        theta_cap: float = pi,
        s_w: int = 6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # device layout
        self.n_qubits: int = int(n_qubits)
        self.has_ancilla: bool = self.n_qubits >= 2
        self.anc_wire: int = self.n_qubits - 1 if self.has_ancilla else 0
        self.work_wires: List[int] = list(range(max(0, self.n_qubits - 1))) if self.has_ancilla else list(range(self.n_qubits))
        self.Q_work: int = len(self.work_wires)

        # design params
        self.canonical: bool = bool(canonical)
        self.Q0: int = int(Q0)
        self.N: int = 80  # input dimensionality (PCA-compressed)
        self.f_support: int = int(max(1, min(f_support, self.N)))
        self.s_w: int = int(max(2, min(s_w, self.N)))
        self.tau_z_nom: float = float(tau_z_nom)
        self.tau_x_nom: float = float(tau_x_nom)
        self.delta_nom: float = float(delta_nom)
        self.theta_cap: float = float(theta_cap)

        # abstract width and layers
        if self.canonical:
            self.Q_abs: int = max(1, int(self.Q0))
            self.L: int = int(ceil(self.N / max(1, self.Q0))) if L0 is None else int(L0)
        else:
            self.Q_abs = max(1, self.Q_work) if self.Q_work > 0 else 1
            self.L = int(ceil(self.N / max(1, self.Q_abs)))

        # precompute DCT-II basis (orthonormal, NxN)
        self._C: np.ndarray = self._build_dct2_basis(self.N)
        # bands (exclude k=0 from high/low distributions by default)
        self.low_band: np.ndarray = np.arange(1, max(2, self.N // 4), dtype=int)  # 1..19 for N=80
        self.high_band: np.ndarray = np.arange(max(2, self.N // 4), self.N, dtype=int)  # 20..79

        # schedule and assignments per slot
        self.assign_z: Dict[Tuple[int, int, int], Tuple[str, Any]] = {}
        self.assign_x1: Dict[Tuple[int, int, int], Tuple[str, Any]] = {}
        self.assign_x2: Dict[Tuple[int, int, int], Tuple[str, Any]] = {}
        self._build_slot_assignments()

        # entanglers and permutations
        self._prepare_entanglers_and_permutations()

        # ancilla mixer weights (deterministic low-frequency sparse vector)
        self.w_indices, self.w_weights, self.w_L1 = self._build_ancilla_weights()

        # deterministic global linear scaling (dataset-free analytic bound)
        self._prepare_global_scaling()

    # ------------------------------
    # Linear banks and helpers
    # ------------------------------
    def _build_dct2_basis(self, N: int) -> np.ndarray:
        C = np.zeros((N, N), dtype=float)
        C[0, :] = 1.0 / sqrt(N)
        for k in range(1, N):
            C[k, :] = sqrt(2.0 / N) * np.cos(np.pi * (np.arange(N) + 0.5) * k / N)
        return C

    def _walker_support(self, slot_id: int, f: int, N: int) -> Tuple[np.ndarray, np.ndarray]:
        # balanced stride walker with coprime stride
        stride_candidates = [7, 11, 13, 17, 19, 23]
        stride = next((s for s in stride_candidates if gcd(s, N) == 1), 1)
        start = (3 * slot_id + 5) % N
        idxs = np.array([(start + i * stride) % N for i in range(f)], dtype=int)
        signs = np.where(((np.arange(f) + slot_id) % 2) == 0, 1.0, -1.0).astype(float)
        return idxs, signs

    def _build_slot_assignments(self) -> None:
        # enumerate keys in lexicographic order (head, layer, abstract qubit)
        keys = [(h, l, a) for h in (0, 1) for l in range(self.L) for a in range(self.Q_abs)]
        # Z-axis singletons for first N slots
        for k, key in enumerate(keys):
            if k < self.N:
                # coordinate singleton e_j for Z
                j = k % self.N
                self.assign_z[key] = ("coord", int(j))
            else:
                # mix: alternate sparse/DCT-low
                if k % 2 == 0 and self.low_band.size > 0:
                    k_dct = int(self.low_band[k % self.low_band.size])
                    self.assign_z[key] = ("dct", k_dct)
                else:
                    idxs, signs = self._walker_support(slot_id=k, f=self.f_support, N=self.N)
                    self.assign_z[key] = ("sparse", (idxs, signs))
        # X1-axis singletons for next N slots
        for k, key in enumerate(keys):
            if k < self.N:
                j = k % self.N
                self.assign_x1[key] = ("coord", int(j))
            else:
                # mix: alternate DCT-high/sparse
                if k % 2 == 0 and self.high_band.size > 0:
                    k_dct = int(self.high_band[k % self.high_band.size])
                    self.assign_x1[key] = ("dct", k_dct)
                else:
                    idxs, signs = self._walker_support(slot_id=1000 + k, f=self.f_support, N=self.N)
                    self.assign_x1[key] = ("sparse", (idxs, signs))
        # X2-axis always DCT-based (band alternation by layer)
        for key in keys:
            h, l, a = key
            if l % 2 == 0 and self.low_band.size > 0:
                k_dct = int(self.low_band[(l * self.Q_abs + a + 3 * h) % self.low_band.size])
            else:
                k_dct = int(self.high_band[(l * self.Q_abs + a + 5 * h) % self.high_band.size])
            self.assign_x2[key] = ("dct", k_dct)

    # ------------------------------
    # Entanglers & permutations
    # ------------------------------
    def _permute_abs(self, a: int, layer: int) -> int:
        # cyclic shift with step coprime to Q_abs
        step_candidates = [3, 5, 7]
        step = next((s for s in step_candidates if gcd(s, self.Q_abs) == 1), 1)
        return (a + layer * step) % self.Q_abs

    def _score_d_candidates(self) -> int:
        Q = self.Q_abs
        cand = [d for d in range(3, (Q // 2) + 1) if d != 2 and gcd(d, Q) == 1]
        if not cand:
            return 1
        best_d, best_sc = cand[0], -1
        for d in cand:
            edges: set[Tuple[int, int]] = set()
            for l in range(self.L):
                for i in range(Q):
                    a = self._permute_abs(i, l)
                    b = self._permute_abs((i + d) % Q, l)
                    if a == b:
                        continue
                    edges.add((min(a, b), max(a, b)))
            sc = len(edges)
            if sc > best_sc or (sc == best_sc and d < best_d):
                best_d, best_sc = d, sc
        return best_d

    def _edges_for_pattern(self, pattern: Literal["ring", "dist2", "dstar"], layer: int) -> List[Tuple[int, int]]:
        Q = self.Q_abs
        edges: List[Tuple[int, int]] = []
        if pattern == "ring":
            for i in range(Q):
                a = self._permute_abs(i, layer)
                b = self._permute_abs((i + 1) % Q, layer)
                edges.append((min(a, b), max(a, b)))
        elif pattern == "dist2":
            for i in range(Q):
                a = self._permute_abs(i, layer)
                b = self._permute_abs((i + 2) % Q, layer)
                edges.append((min(a, b), max(a, b)))
        else:
            d = self.d_star
            for i in range(Q):
                a = self._permute_abs(i, layer)
                b = self._permute_abs((i + d) % Q, layer)
                edges.append((min(a, b), max(a, b)))
        return sorted(set(edges))

    def _prepare_entanglers_and_permutations(self) -> None:
        self.d_star: int = self._score_d_candidates()
        pats = ["ring", "dist2", "dstar"]
        self.layer_patterns: List[str] = [pats[l % 3] for l in range(self.L)]
        self.layer_edges_abs: List[List[Tuple[int, int]]] = [
            self._edges_for_pattern("dstar" if self.layer_patterns[l] == "dstar" else self.layer_patterns[l], l)
            for l in range(self.L)
        ]

    # ------------------------------
    # Global linear scaling
    # ------------------------------
    def _prepare_global_scaling(self) -> None:
        # worst-case bound using L1 norms with x_tilde in [-0.5,0.5]^N
        a_coord = 0.5
        a_sparse = 0.5 * sqrt(float(self.f_support))
        a_dct = 0.5 * sqrt(float(self.N))
        a_slots = max(a_coord, a_sparse, a_dct)
        # ancilla uses x in [0,1], normalized by L1(w); bound = 1
        observed_max = max(abs(self.tau_z_nom), abs(self.tau_x_nom)) * a_slots
        observed_max = max(observed_max, abs(self.delta_nom) * 1.0)
        if observed_max <= self.theta_cap:
            self.global_scale = 1.0
        else:
            self.global_scale = float(self.theta_cap / observed_max)
        # apply scaling
        self.tau_z = float(self.tau_z_nom * self.global_scale)
        self.tau_x = float(self.tau_x_nom * self.global_scale)
        self.delta = float(self.delta_nom * self.global_scale)

    # ------------------------------
    # Ancilla mixer weights
    # ------------------------------
    def _build_ancilla_weights(self) -> Tuple[np.ndarray, np.ndarray, float]:
        # use DCT row k=1, pick s_w largest |coeff|, subtract mean to balance, store L1 norm
        k = 1 if self.N > 1 else 0
        v = self._C[k].copy()
        order = np.argsort(np.abs(v))[-self.s_w:]
        w_vals = v[order].copy()
        w_vals = w_vals - float(np.mean(w_vals))
        if np.allclose(w_vals, 0.0):
            w_vals = np.sign(v[order])
            w_vals[w_vals == 0.0] = 1.0
        L1 = float(np.sum(np.abs(w_vals))) if np.sum(np.abs(w_vals)) > 0 else float(self.s_w)
        return order.astype(int), w_vals.astype(float), L1

    # ------------------------------
    # Amplitude evaluation
    # ------------------------------
    def _amp_from_assignment(self, x_tilde: np.ndarray, asg: Tuple[str, Any]) -> float:
        kind = asg[0]
        if kind == "coord":
            j = int(asg[1])
            return float(x_tilde[j])
        elif kind == "dct":
            k = int(asg[1])
            return float(np.dot(self._C[k], x_tilde))
        else:  # sparse
            idxs, signs = asg[1]
            f = float(len(idxs)) if len(idxs) > 0 else 1.0
            return float(np.dot(signs, x_tilde[idxs]) / sqrt(f))

    # ------------------------------
    # Pass application (one head, one pass)
    # ------------------------------
    def _apply_head_pass(self, x_tilde: np.ndarray, head: int) -> None:
        if self.Q_work <= 0:
            return
        for l in range(self.L):
            # micro-blocks RX-RZ-RX
            for a in range(self.Q_abs):
                phys = self.work_wires[a % self.Q_work]
                key = (head, l, a)
                amp_x1 = self._amp_from_assignment(x_tilde=x_tilde, asg=self.assign_x1[key])
                amp_z = self._amp_from_assignment(x_tilde=x_tilde, asg=self.assign_z[key])
                amp_x2 = self._amp_from_assignment(x_tilde=x_tilde, asg=self.assign_x2[key])
                qml.ctrl(qml.RX, control=self.anc_wire)(phi=self.tau_x * amp_x1, wires=phys)
                qml.ctrl(qml.RZ, control=self.anc_wire)(phi=self.tau_z * amp_z, wires=phys)
                qml.ctrl(qml.RX, control=self.anc_wire)(phi=self.tau_x * amp_x2, wires=phys)
            # entanglers per pattern (controlled)
            edges_abs = self.layer_edges_abs[l]
            seen: set[Tuple[int, int]] = set()
            for aa, bb in edges_abs:
                pa = self.work_wires[aa % self.Q_work]
                pb = self.work_wires[bb % self.Q_work]
                if pa == pb:
                    continue
                pair = (min(pa, pb), max(pa, pb))
                if pair in seen:
                    continue
                seen.add(pair)
                qml.ctrl(qml.CZ, control=self.anc_wire)(wires=[pa, pb])

    # ------------------------------
    # Public circuit builder
    # ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Build the PH2H-SSWAL-MixPB3-RxRzRx feature map circuit.

        Args:
            x (np.ndarray): input array of shape (80,), values in [0.0, 1.0].
        """
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.N:
            if x.size < self.N:
                x = np.pad(x, (0, self.N - x.size), mode="constant", constant_values=0.5)
            else:
                x = x[: self.N]
        x_tilde = x - 0.5

        # prepare work register
        for w in self.work_wires:
            qml.Hadamard(wires=w)

        if not self.has_ancilla:
            # fallback: uncontrolled single pass with ring entanglers
            if self.Q_work <= 0:
                return
            for l in range(self.L):
                for a in range(self.Q_abs):
                    phys = self.work_wires[a % self.Q_work]
                    key = (0, l, a)
                    amp_x1 = self._amp_from_assignment(x_tilde=x_tilde, asg=self.assign_x1[key])
                    amp_z = self._amp_from_assignment(x_tilde=x_tilde, asg=self.assign_z[key])
                    amp_x2 = self._amp_from_assignment(x_tilde=x_tilde, asg=self.assign_x2[key])
                    qml.RX(phi=self.tau_x * amp_x1, wires=phys)
                    qml.RZ(phi=self.tau_z * amp_z, wires=phys)
                    qml.RX(phi=self.tau_x * amp_x2, wires=phys)
                # simple ring entanglers
                edges_abs = self._edges_for_pattern("ring", l)
                seen: set[Tuple[int, int]] = set()
                for aa, bb in edges_abs:
                    pa = self.work_wires[aa % self.Q_work]
                    pb = self.work_wires[bb % self.Q_work]
                    if pa == pb:
                        continue
                    pair = (min(pa, pb), max(pa, pb))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    qml.CZ(wires=[pa, pb])
            return

        # ancilla: create superposition
        qml.Hadamard(wires=self.anc_wire)

        # pass 1: head 0 (control on |0>) and head 1 (control on |1>)
        qml.PauliX(wires=self.anc_wire)
        self._apply_head_pass(x_tilde=x_tilde, head=0)
        qml.PauliX(wires=self.anc_wire)
        self._apply_head_pass(x_tilde=x_tilde, head=1)

        # ancilla mixer H - RZ(phi_A) - H with linear α(x) = δ * (w·x)/||w||_1
        phi_A = 0.0
        if self.w_L1 > 0:
            phi_A = self.delta * float(np.dot(self.w_weights, x[self.w_indices]) / self.w_L1)
        qml.Hadamard(wires=self.anc_wire)
        qml.RZ(phi=phi_A, wires=self.anc_wire)
        qml.Hadamard(wires=self.anc_wire)

        # pass 2: repeat
        qml.PauliX(wires=self.anc_wire)
        self._apply_head_pass(x_tilde=x_tilde, head=0)
        qml.PauliX(wires=self.anc_wire)
        self._apply_head_pass(x_tilde=x_tilde, head=1)
