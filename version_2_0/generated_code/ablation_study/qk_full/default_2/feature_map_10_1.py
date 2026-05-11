import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, List, Tuple, Dict
import pennylane as qml


class TwoHQLatinPB3MixerFeatureMap(BaseFeatureMap):
    """2H-QDict-Latin-PB3-Mixer (Rx–Rz–Rx) feature map.

    Deterministic, qubit-count agnostic implementation with:
    - Latin rectangle scheduling over two heads (RX-RZ-RX micro-block per head)
    - Greedy entangler permutation selection from a small deterministic library
    - Percentile-safe scaling with wrap detection
    - Optional ancilla mixer (disabled by default for portability)

    Args:
        n_qubits (int): total number of qubits in the device.
        use_ancilla (bool, optional): reserve the highest-index wire as ancilla; remaining are work wires. Defaults to False.
        variance_target (float, optional): variance target V_des for angle scaling. Defaults to 0.1.
        percentile (float, optional): percentile p for capping. Defaults to 99.0.
        theta_cap (float, optional): cap for high-percentile angles. Defaults to 1.0 (radians).
        wrap_tolerance (float, optional): tolerated fraction of wrapped angles in validation. Defaults to 1e-3.
        layers_override (Optional[int], optional): override number of layers; if None, uses ceil(40/Q). Defaults to None.
    """

    # Fixed constants (non-essential hyperparameters)
    _N_FEATURES: int = 80
    _SCALE_SEED: int = 1337
    _VAL_M: int = 2048
    _WRAP_ITERS: int = 4
    _EPS_MARGIN: float = 1e-6

    def __init__(
        self,
        n_qubits: int,
        use_ancilla: bool = False,
        variance_target: float = 0.1,
        percentile: float = 99.0,
        theta_cap: float = 1.0,
        wrap_tolerance: float = 1e-3,
        layers_override: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.use_ancilla: bool = bool(use_ancilla and n_qubits >= 2)
        self.variance_target: float = float(variance_target)
        self.percentile: float = float(percentile)
        self.theta_cap: float = float(theta_cap)
        self.wrap_tolerance: float = float(wrap_tolerance)

        # wire layout
        if self.use_ancilla:
            self.ancilla_wire: int = self.n_qubits - 1
            self.work_wires: List[int] = list(range(self.n_qubits - 1))
        else:
            self.ancilla_wire = -1
            self.work_wires = list(range(self.n_qubits))

        self.Q: int = max(1, len(self.work_wires))

        # layers
        if layers_override is not None and int(layers_override) > 0:
            self.L: int = int(layers_override)
        else:
            # Deterministic formula L = ceil(40 / Q)
            self.L = int(np.ceil(40.0 / max(1, self.Q)))
            self.L = max(1, self.L)

        # Build deterministic slot maps (Latin assignment)
        self._map_z, self._map_x1, self._map_x2 = self._build_slot_maps(Q=self.Q, L=self.L)

        # Build greedy-balanced entangler permutations per layer
        self._perms: List[np.ndarray] = self._build_entangler_permutations(Q=self.Q, L=self.L)

        # Layer-wise scale patterns (avoid resonances)
        base_s = self._compute_percentile_safe_scale()
        pat_x = np.array([1.0, 1.0 / np.sqrt(2.0), 0.5, 1.0])
        pat_z = np.array([1.0, 0.5, 1.0 / np.sqrt(2.0), 1.0])
        self._s_x_layers = np.array([base_s * pat_x[i % len(pat_x)] for i in range(self.L)], dtype=float)
        self._s_z_layers = np.array([base_s * pat_z[i % len(pat_z)] for i in range(self.L)], dtype=float)

        # Ancilla mixer setup (optional)
        if self.use_ancilla:
            self._dct = self._dct_ortho(self._N_FEATURES)
            # Deterministic ancilla rows and scales per layer
            self._w_ancilla: List[np.ndarray] = [
                self._dct[(3 * i + 1) % self._N_FEATURES].copy() for i in range(self.L)
            ]
            anc_pat = np.array([0.5, 0.25, 0.75, 1.0])
            self._delta_layers = np.array([0.5 * base_s * anc_pat[i % len(anc_pat)] for i in range(self.L)], dtype=float)
        else:
            self._w_ancilla = []
            self._delta_layers = np.zeros(self.L, dtype=float)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit implementing the feature map.
        The input data is a sample compressed to 80 features in [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare features (centered)
        xt = self._prepare_features(x)

        # Optional: initial Hadamards on work wires (uniform superposition)
        for w in self.work_wires:
            qml.Hadamard(wires=w)

        # Optional ancilla init
        if self.use_ancilla:
            qml.Hadamard(wires=self.ancilla_wire)

        # Layered structure with two heads per layer
        for ell in range(self.L):
            # Ancilla mixer per layer (H - RZ(phi) - H)
            if self.use_ancilla:
                phi_a = float(self._delta_layers[ell] * float(np.dot(self._w_ancilla[ell], xt)))
                qml.Hadamard(wires=self.ancilla_wire)
                qml.RZ(phi=phi_a, wires=self.ancilla_wire)
                qml.Hadamard(wires=self.ancilla_wire)

            # Head 0: RX-RZ-RX micro-blocks using Latin-assigned features
            for qi, w in enumerate(self.work_wires):
                phi_x1 = self._angle_from_map(self._map_x1, head=0, layer=ell, qubit=qi, xt=xt, s_layer=self._s_x_layers)
                phi_z = self._angle_from_map(self._map_z, head=0, layer=ell, qubit=qi, xt=xt, s_layer=self._s_z_layers)
                phi_x2 = self._angle_from_map(self._map_x2, head=0, layer=ell, qubit=qi, xt=xt, s_layer=self._s_x_layers)
                if phi_x1 != 0.0:
                    qml.RX(phi=phi_x1, wires=w)
                if phi_z != 0.0:
                    qml.RZ(phi=phi_z, wires=w)
                if phi_x2 != 0.0:
                    qml.RX(phi=phi_x2, wires=w)

            # Entangler (greedy-balanced permutation ring)
            self._apply_ring_entangler(perm=self._perms[ell])

            # Head 1
            for qi, w in enumerate(self.work_wires):
                phi_x1 = self._angle_from_map(self._map_x1, head=1, layer=ell, qubit=qi, xt=xt, s_layer=self._s_x_layers)
                phi_z = self._angle_from_map(self._map_z, head=1, layer=ell, qubit=qi, xt=xt, s_layer=self._s_z_layers)
                phi_x2 = self._angle_from_map(self._map_x2, head=1, layer=ell, qubit=qi, xt=xt, s_layer=self._s_x_layers)
                if phi_x1 != 0.0:
                    qml.RX(phi=phi_x1, wires=w)
                if phi_z != 0.0:
                    qml.RZ(phi=phi_z, wires=w)
                if phi_x2 != 0.0:
                    qml.RX(phi=phi_x2, wires=w)

            # Entangler (second head)
            self._apply_ring_entangler(perm=self._perms[ell])

    # ---------------------------
    # Internal helpers
    # ---------------------------
    def _prepare_features(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=float).reshape(-1)
        # Ensure length 80 deterministically (pad/truncate)
        if arr.size < self._N_FEATURES:
            arr = np.pad(arr, (0, self._N_FEATURES - arr.size), mode="constant", constant_values=0.5)
        elif arr.size > self._N_FEATURES:
            arr = arr[: self._N_FEATURES]
        # Center to [-0.5, 0.5]
        return arr - 0.5

    def _build_slot_maps(self, Q: int, L: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Maps: shape (head=2, L, Q), filled with feature index or -1 if unused
        m_z = -np.ones((2, L, Q), dtype=int)
        m_x1 = -np.ones((2, L, Q), dtype=int)
        m_x2 = -np.ones((2, L, Q), dtype=int)

        S_total = 2 * L * Q
        n_assign = min(self._N_FEATURES, S_total)
        for t in range(n_assign):
            h = t % 2
            u = t // 2
            layer = u // Q
            qubit = u % Q
            # RZ assignment
            m_z[h, layer, qubit] = t
            # RX1 uses head swap to ensure Latin coverage across axes
            h_sw = 1 - h
            m_x1[h_sw, layer, qubit] = t
            # RX2 uses swapped head and a qubit rotation offset depending on layer
            qb2 = (qubit + (layer + 1)) % Q
            m_x2[h_sw, layer, qb2] = t
        return m_z, m_x1, m_x2

    def _angle_from_map(
        self,
        mp: np.ndarray,
        head: int,
        layer: int,
        qubit: int,
        xt: np.ndarray,
        s_layer: np.ndarray,
    ) -> float:
        t = int(mp[head, layer, qubit])
        if t < 0:
            return 0.0
        return float(s_layer[layer] * float(xt[t]))

    def _apply_ring_entangler(self, perm: np.ndarray) -> None:
        # Apply CNOTs in a permuted ring on work wires
        Q = self.Q
        if Q <= 1:
            return
        for i in range(Q):
            c = self.work_wires[int(perm[i])]
            t = self.work_wires[int(perm[(i + 1) % Q])]
            qml.CNOT(wires=[c, t])

    def _build_entangler_permutations(self, Q: int, L: int) -> List[np.ndarray]:
        # Candidate permutation library (deterministic, small)
        cands: List[np.ndarray] = []
        cands.append(np.arange(Q, dtype=int))  # identity
        if Q > 1:
            cands.append(np.arange(Q - 1, -1, -1, dtype=int))  # reverse
        if Q > 2:
            for k in [1, 2]:
                cands.append(np.array([(i + k) % Q for i in range(Q)], dtype=int))  # rotations
        # perfect shuffle style
        if Q > 2:
            if Q % 2 == 0:
                ps = np.empty(Q, dtype=int)
                for i in range(Q - 1):
                    ps[i] = (2 * i) % (Q - 1)
                ps[Q - 1] = Q - 1
                cands.append(ps)
            else:
                cands.append(np.array([(2 * i) % Q for i in range(Q)], dtype=int))
        # bit-reversal if power of two
        if Q > 1 and (Q & (Q - 1)) == 0:
            nbits = int(np.log2(Q))
            br = np.array([self._bit_reverse(i, nbits) for i in range(Q)], dtype=int)
            cands.append(br)
        # Deduplicate
        uniq: List[np.ndarray] = []
        seen: set = set()
        for p in cands:
            key = tuple(p.tolist())
            if key not in seen:
                uniq.append(p)
                seen.add(key)
        cands = uniq

        # Greedy balancing over layers
        edge_counts: Dict[Tuple[int, int], int] = {}

        def edges_for_perm(p: np.ndarray) -> List[Tuple[int, int]]:
            es = []
            for i in range(Q):
                a = int(p[i])
                b = int(p[(i + 1) % Q])
                es.append((min(a, b), max(a, b)))
            return es

        perms: List[np.ndarray] = []
        for _ in range(L):
            best_score = None
            best_perm = None
            for p in cands:
                E = edges_for_perm(p)
                # compute prospective counts
                new_counts = edge_counts.copy()
                for e in E:
                    new_counts[e] = new_counts.get(e, 0) + 1
                vals = list(new_counts.values())
                max_c = max(vals) if vals else 0
                min_c = min(vals) if vals else 0
                score = max_c - min_c
                if best_score is None or score < best_score:
                    best_score = score
                    best_perm = p
            # commit
            assert best_perm is not None
            perms.append(best_perm.copy())
            for e in edges_for_perm(best_perm):
                edge_counts[e] = edge_counts.get(e, 0) + 1
        return perms

    @staticmethod
    def _bit_reverse(x: int, nbits: int) -> int:
        y = 0
        for _ in range(nbits):
            y = (y << 1) | (x & 1)
            x >>= 1
        return y

    def _compute_percentile_safe_scale(self) -> float:
        # Validation set: deterministic uniform samples in [0,1]^80
        rng = np.random.RandomState(self._SCALE_SEED)
        Xv = rng.rand(self._VAL_M, self._N_FEATURES)
        Xv = Xv - 0.5  # center
        D = np.abs(Xv).reshape(-1)
        q_p = float(np.percentile(D, self.percentile))
        q_max = float(np.max(D))

        s_var = float(np.sqrt(12.0 * max(1e-12, self.variance_target)))
        s_p = float(self.theta_cap / max(1e-12, q_p))
        s_max = float((np.pi - self._EPS_MARGIN) / max(1e-12, q_max))
        s = min(s_var, s_p, s_max)

        # Wrap detector: ensure |s * d| <= pi for almost all samples
        for _ in range(self._WRAP_ITERS):
            frac_wrap = float(np.mean((s * D) > np.pi))
            if frac_wrap <= self.wrap_tolerance:
                break
            s = s * float(np.sqrt(max(1e-12, self.wrap_tolerance) / max(1e-12, frac_wrap)))
        return float(s)

    @staticmethod
    def _dct_ortho(n: int) -> np.ndarray:
        # Orthonormal DCT-II matrix (n x n)
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        mat = np.cos(np.pi * (m + 0.5) * k / n)
        mat[0, :] = mat[0, :] * (1.0 / np.sqrt(n))
        mat[1:, :] = mat[1:, :] * np.sqrt(2.0 / n)
        return mat
