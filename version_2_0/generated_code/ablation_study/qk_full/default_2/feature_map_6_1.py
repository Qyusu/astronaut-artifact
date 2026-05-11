import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, gcd, pi
from typing import Dict, List, Tuple


class PH2H_LRSX_MixPB3(BaseFeatureMap):
    """PH2H-LRSX-MixPB3 feature map (final variant).

    Q-agnostic canonical schedule with deterministic PH row selection and global linear scaling.

    Args:
        n_qubits (int): number of device qubits (includes ancilla). Must be >= 2 to use ancilla + at least one work qubit.
        canonical (bool): if True, use Q-agnostic canonical schedule (default). If False, Q-adaptive.
        Q0 (int): canonical abstract qubit count used in the canonical schedule. Default 16.
        L0 (int | None): canonical abstract layer count. If None, set to ceil(80/(2*Q0)).
        f_support (int): per-slot PH support size f (sparsity) for mixing. Default 16.
        tau_z_nom (float): nominal scaling for RZ uploads before global linear scaling. Default pi.
        tau_x_nom (float): nominal scaling for RX uploads before global linear scaling. Default pi/2.
        delta_nom (float): nominal ancilla mixer angle before global linear scaling. Default pi/3.
        theta_cap (float): global angle cap used by deterministic linear scaling. Default pi.
    """

    def __init__(
        self,
        n_qubits: int,
        canonical: bool = True,
        Q0: int = 16,
        L0: int | None = None,
        f_support: int = 16,
        tau_z_nom: float = pi,
        tau_x_nom: float = pi / 2.0,
        delta_nom: float = pi / 3.0,
        theta_cap: float = pi,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # mode and canonical parameters
        self.canonical: bool = bool(canonical)
        self.Q0: int = int(Q0)
        self.L0: int = int(ceil(80 / (2 * self.Q0))) if L0 is None else int(L0)
        self.f_support: int = int(max(1, min(f_support, 80)))
        # nominal scalings
        self.tau_z_nom: float = float(tau_z_nom)
        self.tau_x_nom: float = float(tau_x_nom)
        self.delta_nom: float = float(delta_nom)
        self.theta_cap: float = float(theta_cap)

        # derived device/work layout
        # reserve 1 ancilla; remaining are work qubits
        self.has_ancilla: bool = self.n_qubits >= 2
        self.anc_wire: int = self.n_qubits - 1 if self.has_ancilla else 0
        self.work_wires: List[int] = list(range(max(0, self.n_qubits - 1))) if self.has_ancilla else list(range(self.n_qubits))
        self.Q_work: int = len(self.work_wires)

        # layers L selection
        if self.canonical:
            self.Q_abs: int = self.Q0
            self.L: int = self.L0
        else:
            # Q-adaptive layers for coverage
            self.Q_abs = max(1, self.Q_work) if self.Q_work > 0 else 1
            self.L = int(ceil(80 / (2 * self.Q_abs)))

        # build PH bank and deterministic low-coherence row set
        self._build_ph_bank_and_selection()
        # assign rows to slots deterministically (across heads/layers/abstract qubits)
        self._assign_rows_to_slots()
        # choose entangler d* via deterministic scoring and precompute per-layer edges
        self._prepare_entanglers_and_permutations()
        # compute deterministic global linear scaling (dataset-free analytic bound)
        self._prepare_global_scaling()

    # ------------------------------
    # internal setup methods
    # ------------------------------
    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        """Construct Sylvester-type Hadamard matrix of size n (n power of 2), entries in {+1, -1}."""
        assert (n & (n - 1)) == 0 and n > 0, "n must be a power of 2"
        H = np.array([[1]], dtype=int)
        size = 1
        while size < n:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return H

    def _build_ph_bank_and_selection(self) -> None:
        # Build 128x128 Paley-Hadamard (Sylvester); restrict to 80 columns deterministically (0..79)
        H128 = self._sylvester_hadamard(128).astype(float)
        cols_keep = np.arange(80, dtype=int)
        R = H128[:, cols_keep]  # shape (128, 80), entries +/-1
        # row-normalize (L2) for coherence computations only
        R_norm = R / np.linalg.norm(R, axis=1, keepdims=True)

        # Greedy low-coherence selection of rows: select K = min(96, 128)
        K_needed = min(96, R.shape[0])
        selected: List[int] = []
        remaining: List[int] = list(range(R.shape[0]))

        # optional deterministic anchor: start with row 0
        first = 0
        selected.append(first)
        remaining.remove(first)

        # greedy minimax coherence
        while len(selected) < K_needed:
            best_r = None
            best_c = None
            for r in remaining:
                # compute max absolute inner product against selected rows
                c = 0.0
                for s in selected:
                    val = float(np.dot(R_norm[r], R_norm[s]))
                    c = max(c, abs(val))
                    if c >= 1.0:
                        break
                if best_c is None or c < best_c or (c == best_c and (best_r is None or r < best_r)):
                    best_c = c
                    best_r = r
            selected.append(best_r)  # type: ignore[arg-type]
            remaining.remove(best_r)  # type: ignore[arg-type]

        self.selected_row_indices: List[int] = selected
        # per-row supports and signs (deterministic). With equal magnitudes, tie-break by column index.
        f = self.f_support
        supports: Dict[int, np.ndarray] = {}
        signs: Dict[int, np.ndarray] = {}
        for r in selected:
            # all magnitudes equal; tie-break picks first f columns deterministically
            supp = np.arange(min(f, 80), dtype=int)
            supports[r] = supp
            signs[r] = np.sign(R[r, supp]).astype(float)  # +/-1
            signs[r][signs[r] == 0.0] = 1.0
        self.row_supports = supports
        self.row_signs = signs
        # store mutual coherence of selected (for reproducibility/inspection)
        S = R_norm[selected]
        G = np.abs(S @ S.T) - np.eye(len(selected))
        self.mutual_coherence: float = float(np.max(G)) if G.size > 0 else 0.0

    def _assign_rows_to_slots(self) -> None:
        # total slots per head (per pass): L * Q_abs; we reuse same assignment for both passes
        # use distinct rows across heads up to available K; otherwise wrap around deterministically
        rows = self.selected_row_indices
        K = len(rows)
        self.slot_support: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.slot_signs: Dict[Tuple[int, int, int], np.ndarray] = {}
        # map slot -> selected row (head-major, then layer, then abstract qubit)
        for h in (0, 1):
            for l in range(self.L):
                for a in range(self.Q_abs):
                    idx = (h * self.L * self.Q_abs) + (l * self.Q_abs) + a
                    r = rows[idx % K]
                    key = (h, l, a)
                    self.slot_support[key] = self.row_supports[r]
                    self.slot_signs[key] = self.row_signs[r]
        # set per-axis scalings (nominal; global scale applied later)
        self.tau_z = float(self.tau_z_nom)
        self.tau_x = float(self.tau_x_nom)

    def _permute_abs(self, a: int, layer: int) -> int:
        # deterministic simple permutation: cyclic shift by step per layer (coprime with Q_abs)
        step = 3 if (self.Q_abs % 3) != 0 else 5
        return (a + layer * step) % self.Q_abs

    def _edges_for_pattern(self, pattern: str, layer: int) -> List[Tuple[int, int]]:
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
        else:  # pattern is an integer hop stored in self.d_star
            d = self.d_star
            for i in range(Q):
                a = self._permute_abs(i, layer)
                b = self._permute_abs((i + d) % Q, layer)
                edges.append((min(a, b), max(a, b)))
        # deduplicate
        uniq = sorted(set(edges))
        return uniq

    def _score_d_candidates(self) -> int:
        # score coprime d in {3,..., floor(Q/2)} excluding 2; choose max unique edges across first L layers
        Q = self.Q_abs
        candidates = [d for d in range(3, (Q // 2) + 1) if d != 2 and gcd(d, Q) == 1]
        if not candidates:
            return 1  # fallback minimal hop
        best_d = candidates[0]
        best_score = -1
        for d in candidates:
            uniq_edges: set[Tuple[int, int]] = set()
            for l in range(self.L):
                for i in range(Q):
                    a = self._permute_abs(i, l)
                    b = self._permute_abs((i + d) % Q, l)
                    if a == b:
                        continue
                    uniq_edges.add((min(a, b), max(a, b)))
            score = len(uniq_edges)
            if score > best_score or (score == best_score and d < best_d):
                best_score = score
                best_d = d
        return best_d

    def _prepare_entanglers_and_permutations(self) -> None:
        # choose d* deterministically
        self.d_star: int = self._score_d_candidates()
        # precompute per-layer pattern names cycling [ring, dist2, d*]
        self.layer_patterns: List[str] = []
        pats = ["ring", "dist2", "dstar"]
        for l in range(self.L):
            self.layer_patterns.append(pats[l % 3])
        # cache abstract edges per layer
        self.layer_edges_abs: List[List[Tuple[int, int]]] = []
        for l in range(self.L):
            pat = self.layer_patterns[l]
            self.layer_edges_abs.append(self._edges_for_pattern(pat if pat != "dstar" else "dstar", l))

    def _prepare_global_scaling(self) -> None:
        # analytic worst-case bound: |A_s(x)| <= 1/2 because we use L1-normalized uniform weights (1/f)
        # observed_max <= max(|tau_nom|) * 1/2
        tau_max = max(abs(self.tau_z_nom), abs(self.tau_x_nom), abs(self.delta_nom))
        observed_max_bound = 0.5 * tau_max
        if observed_max_bound <= self.theta_cap:
            self.global_scale = 1.0
        else:
            self.global_scale = float(self.theta_cap / observed_max_bound)
        # apply to scalars
        self.tau_z *= self.global_scale
        self.tau_x *= self.global_scale
        self.delta = float(self.delta_nom * self.global_scale)

    # ------------------------------
    # encoding helpers
    # ------------------------------
    def _slot_amplitude(self, x: np.ndarray, key: Tuple[int, int, int]) -> float:
        # A_s(x) = (1/f) * sum_{j in S} s_j * (x_j - 1/2)
        supp = self.slot_support[key]
        sgn = self.slot_signs[key]
        f = float(len(supp))
        centered = x[supp] - 0.5
        return float(np.dot(sgn, centered) / f)

    def _apply_head_pass(self, x: np.ndarray, head: int) -> None:
        # Apply one pass (L layers) of a given head, controlled by ancilla being |1>.
        if self.Q_work <= 0:
            return
        # Single-qubit uploads per layer
        for l in range(self.L):
            # rotations
            for a in range(self.Q_abs):
                p = self.work_wires[a % self.Q_work]
                key = (head, l, a)
                amp = self._slot_amplitude(x=x, key=key)
                phi_z = self.tau_z * amp
                phi_x = self.tau_x * amp
                qml.ctrl(qml.RZ, control=self.anc_wire)(phi=phi_z, wires=p)
                qml.ctrl(qml.RX, control=self.anc_wire)(phi=phi_x, wires=p)
            # entanglers
            edges_abs = self.layer_edges_abs[l]
            seen_pairs: set[Tuple[int, int]] = set()
            for (aa, bb) in edges_abs:
                pa = self.work_wires[aa % self.Q_work]
                pb = self.work_wires[bb % self.Q_work]
                pair = (min(pa, pb), max(pa, pb))
                if pa == pb or pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                qml.ctrl(qml.CZ, control=self.anc_wire)(wires=[pa, pb])

    # ------------------------------
    # public API: circuit construction
    # ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PH2H-LRSX-MixPB3 quantum feature map circuit.

        Args:
            x (np.ndarray): input vector of shape (80,), values in [0.0, 1.0].
        """
        # basic guards
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != 80:
            # deterministically pad or truncate to 80
            if x.shape[0] < 80:
                x = np.pad(x, (0, 80 - x.shape[0]), mode="constant", constant_values=0.5)
            else:
                x = x[:80]

        # initialize work register with Hadamards
        for w in self.work_wires:
            qml.Hadamard(wires=w)

        if not self.has_ancilla:
            # no ancilla available: fall back to single-head, single-pass un-controlled uploads
            if self.Q_work <= 0:
                return
            for l in range(self.L):
                for a in range(self.Q_abs):
                    p = self.work_wires[a % self.Q_work]
                    key = (0, l, a)
                    amp = self._slot_amplitude(x=x, key=key)
                    qml.RZ(phi=self.tau_z * amp, wires=p)
                    qml.RX(phi=self.tau_x * amp, wires=p)
                # entanglers (ring as default)
                edges_abs = self._edges_for_pattern("ring", l)
                seen: set[Tuple[int, int]] = set()
                for (aa, bb) in edges_abs:
                    pa = self.work_wires[aa % self.Q_work]
                    pb = self.work_wires[bb % self.Q_work]
                    pr = (min(pa, pb), max(pa, pb))
                    if pa == pb or pr in seen:
                        continue
                    seen.add(pr)
                    qml.CZ(wires=[pa, pb])
            return

        # ancilla superposition
        qml.Hadamard(wires=self.anc_wire)

        # Pass 1: controlled heads (head 0 via control on |0>, head 1 on |1>)
        # head 0 (control on |0>): X - controlled block - X
        qml.PauliX(wires=self.anc_wire)
        self._apply_head_pass(x=x, head=0)
        qml.PauliX(wires=self.anc_wire)
        # head 1 (control on |1>)
        self._apply_head_pass(x=x, head=1)

        # Ancilla mixer H - RZ(phi_A) - H with linear amplitude
        # Use uniform L1-normalized weights over all features to guarantee |phi_A| <= delta <= theta_cap
        mean_centered = float(np.mean(x - 0.5))  # in [-0.5, 0.5]
        phi_A = self.delta * (2.0 * mean_centered)  # since mean_centered in [-0.5,0.5], 2*mean in [-1,1]
        qml.Hadamard(wires=self.anc_wire)
        qml.RZ(phi=phi_A, wires=self.anc_wire)
        qml.Hadamard(wires=self.anc_wire)

        # Pass 2: repeat controlled heads
        qml.PauliX(wires=self.anc_wire)
        self._apply_head_pass(x=x, head=0)
        qml.PauliX(wires=self.anc_wire)
        self._apply_head_pass(x=x, head=1)
