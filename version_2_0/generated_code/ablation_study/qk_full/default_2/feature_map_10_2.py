import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, List, Tuple, Dict
import pennylane as qml


class TwoHQDictOPSALTMBPB3FeatureMap(BaseFeatureMap):
    """2H-QDict-OPS-ALTMB-MixerPB3 feature map (Rx/Rz with alternating micro-blocks).

    Deterministic, qubit-agnostic implementation with:
    - Two sequential heads per layer using alternating micro-block parity (ALTMB):
      odd layers -> RX-RZ-RX, even layers -> RZ-RX-RZ
    - Orthonormal Projection Set (OPS): DCT-II orthonormal rows as banks
    - Percentile-based scaling (PB3) with wrap detection and layer-wise scale patterns
    - Deterministic Latin-like slot assignment and permutation-balanced ring entanglers
    - Optional ancilla mixer per layer (disabled by default)

    Args:
        n_qubits (int): number of device qubits (total wires).
        use_ancilla (bool, optional): if True, reserve highest wire as ancilla (work wires = n_qubits-1). Defaults to False.
        variance_target (float, optional): desired angle variance target for base scaling. Defaults to 0.12.
        percentile (float, optional): percentile for empirical cap. Defaults to 99.0.
        theta_cap (float, optional): angle cap (radians) at the chosen percentile. Defaults to 1.0.
        wrap_tolerance (float, optional): tolerated fraction of angle wraps > pi in validation. Defaults to 1e-3.
        layers_override (Optional[int], optional): override layers; if None, uses ceil(80/(2Q)). Defaults to None.
    """

    # Fixed constants
    _N_FEATURES: int = 80
    _SCALE_SEED: int = 777
    _VAL_M: int = 2048
    _WRAP_ITERS: int = 4
    _EPS_MARGIN: float = 1e-6

    def __init__(
        self,
        n_qubits: int,
        use_ancilla: bool = False,
        variance_target: float = 0.12,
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

        # Wire layout
        if self.use_ancilla:
            self.ancilla_wire: int = self.n_qubits - 1
            self.work_wires: List[int] = list(range(self.n_qubits - 1))
        else:
            self.ancilla_wire = -1
            self.work_wires = list(range(self.n_qubits))
        self.Q: int = max(1, len(self.work_wires))

        # Layers: L = ceil(80 / (2Q)) unless overridden
        if layers_override is not None and int(layers_override) > 0:
            self.L: int = int(layers_override)
        else:
            self.L = int(np.ceil(self._N_FEATURES / max(1, 2 * self.Q)))
            self.L = max(1, self.L)

        # Orthonormal projection set (OPS) via DCT-II rows
        self._B: np.ndarray = self._dct_ortho(self._N_FEATURES)

        # Latin-like deterministic mapping from 80 rows to slots
        (self._mp_z1, self._mp_z2, self._mp_x1, self._mp_x2) = self._build_slot_maps(Q=self.Q, L=self.L)

        # Greedy-balanced entangler permutations for two passes
        (self._perms_pass1, self._perms_pass2) = self._build_entangler_permutations(Q=self.Q, L=self.L)

        # Percentile-safe base scale using OPS projections
        self._base_s: float = self._compute_percentile_safe_scale()

        # PB3 layer-wise scale patterns for X and Z (shifted to avoid resonances)
        pat3 = np.array([1.0, 1.0 / np.sqrt(2.0), 0.5], dtype=float)
        self._s_x_layers = np.array(
            [self._base_s * pat3[(i + 1) % 3] for i in range(self.L)], dtype=float
        )
        self._s_z_layers = np.array(
            [self._base_s * pat3[i % 3] for i in range(self.L)], dtype=float
        )
        # Secondary angles slightly reduced to prevent synchronization
        self._s_x2_layers = 0.9 * self._s_x_layers
        self._s_z2_layers = 0.9 * self._s_z_layers

        # Ancilla mixer setup (deterministic frame)
        if self.use_ancilla:
            self._W_anc: List[np.ndarray] = [
                self._B[(5 * i + 7) % self._N_FEATURES].copy() for i in range(self.L)
            ]
            anc_pat = np.array([0.75, 0.5, 1.0], dtype=float)
            self._delta_layers = np.array(
                [0.5 * self._base_s * anc_pat[i % len(anc_pat)] for i in range(self.L)], dtype=float
            )
        else:
            self._W_anc = []
            self._delta_layers = np.zeros(self.L, dtype=float)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        xt = self._prepare_features(x)
        # Precompute OPS projections y = B @ xt (size 80)
        y = self._B.dot(xt)

        # Initialize work qubits in uniform superposition
        for w in self.work_wires:
            qml.Hadamard(wires=w)
        # Optional ancilla superposition
        if self.use_ancilla:
            qml.Hadamard(wires=self.ancilla_wire)

        for ell in range(self.L):
            # Optional ancilla mixer per layer: H - RZ(phi_A) - H
            if self.use_ancilla:
                phi_A = float(self._delta_layers[ell] * float(np.dot(self._W_anc[ell], xt)))
                qml.Hadamard(wires=self.ancilla_wire)
                qml.RZ(phi=phi_A, wires=self.ancilla_wire)
                qml.Hadamard(wires=self.ancilla_wire)

            # Head 0
            for qi, w in enumerate(self.work_wires):
                if (ell % 2) == 0:
                    # even: RZ-RX-RZ
                    phi_z1 = self._angle_from_map(self._mp_z1, head=0, layer=ell, qubit=qi, proj=y, s_layer=self._s_z_layers)
                    phi_x1 = self._angle_from_map(self._mp_x1, head=0, layer=ell, qubit=qi, proj=y, s_layer=self._s_x_layers)
                    phi_z2 = self._angle_from_map(self._mp_z2, head=0, layer=ell, qubit=qi, proj=y, s_layer=self._s_z2_layers)
                    if phi_z1 != 0.0:
                        qml.RZ(phi=phi_z1, wires=w)
                    if phi_x1 != 0.0:
                        qml.RX(phi=phi_x1, wires=w)
                    if phi_z2 != 0.0:
                        qml.RZ(phi=phi_z2, wires=w)
                else:
                    # odd: RX-RZ-RX
                    phi_x1 = self._angle_from_map(self._mp_x1, head=0, layer=ell, qubit=qi, proj=y, s_layer=self._s_x_layers)
                    phi_z1 = self._angle_from_map(self._mp_z1, head=0, layer=ell, qubit=qi, proj=y, s_layer=self._s_z_layers)
                    phi_x2 = self._angle_from_map(self._mp_x2, head=0, layer=ell, qubit=qi, proj=y, s_layer=self._s_x2_layers)
                    if phi_x1 != 0.0:
                        qml.RX(phi=phi_x1, wires=w)
                    if phi_z1 != 0.0:
                        qml.RZ(phi=phi_z1, wires=w)
                    if phi_x2 != 0.0:
                        qml.RX(phi=phi_x2, wires=w)

            # Entangler for pass 1
            self._apply_ring_entangler(perm=self._perms_pass1[ell])

            # Head 1
            for qi, w in enumerate(self.work_wires):
                if (ell % 2) == 0:
                    # even: RZ-RX-RZ
                    phi_z1 = self._angle_from_map(self._mp_z1, head=1, layer=ell, qubit=qi, proj=y, s_layer=self._s_z_layers)
                    phi_x1 = self._angle_from_map(self._mp_x1, head=1, layer=ell, qubit=qi, proj=y, s_layer=self._s_x_layers)
                    phi_z2 = self._angle_from_map(self._mp_z2, head=1, layer=ell, qubit=qi, proj=y, s_layer=self._s_z2_layers)
                    if phi_z1 != 0.0:
                        qml.RZ(phi=phi_z1, wires=w)
                    if phi_x1 != 0.0:
                        qml.RX(phi=phi_x1, wires=w)
                    if phi_z2 != 0.0:
                        qml.RZ(phi=phi_z2, wires=w)
                else:
                    # odd: RX-RZ-RX
                    phi_x1 = self._angle_from_map(self._mp_x1, head=1, layer=ell, qubit=qi, proj=y, s_layer=self._s_x_layers)
                    phi_z1 = self._angle_from_map(self._mp_z1, head=1, layer=ell, qubit=qi, proj=y, s_layer=self._s_z_layers)
                    phi_x2 = self._angle_from_map(self._mp_x2, head=1, layer=ell, qubit=qi, proj=y, s_layer=self._s_x2_layers)
                    if phi_x1 != 0.0:
                        qml.RX(phi=phi_x1, wires=w)
                    if phi_z1 != 0.0:
                        qml.RZ(phi=phi_z1, wires=w)
                    if phi_x2 != 0.0:
                        qml.RX(phi=phi_x2, wires=w)

            # Entangler for pass 2 (use complementary permutation)
            self._apply_ring_entangler(perm=self._perms_pass2[ell])

    # ---------------------------
    # Internal helpers
    # ---------------------------
    def _prepare_features(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=float).reshape(-1)
        if arr.size < self._N_FEATURES:
            arr = np.pad(arr, (0, self._N_FEATURES - arr.size), mode="constant", constant_values=0.5)
        elif arr.size > self._N_FEATURES:
            arr = arr[: self._N_FEATURES]
        return arr - 0.5  # center to [-0.5, 0.5]

    def _build_slot_maps(
        self, Q: int, L: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Maps store OPS row indices (0..79), or -1 if unused
        mp_z1 = -np.ones((2, L, Q), dtype=int)
        mp_z2 = -np.ones((2, L, Q), dtype=int)
        mp_x1 = -np.ones((2, L, Q), dtype=int)
        mp_x2 = -np.ones((2, L, Q), dtype=int)

        # Deterministic affine maps for decorrelation between banks
        def map_x1_idx(t: int) -> int:
            return (37 * t + 17) % self._N_FEATURES

        def map_x2_idx(t: int) -> int:
            return (53 * t + 29) % self._N_FEATURES

        def map_z2_idx(t: int) -> int:
            return (11 * t + 23) % self._N_FEATURES

        S_total = 2 * L * Q
        n_assign = min(self._N_FEATURES, S_total)
        for t in range(n_assign):
            h = t % 2
            u = t // 2
            layer = u // Q
            qubit = u % Q
            # Primary Z assignment to (h, layer, qubit)
            mp_z1[h, layer, qubit] = t
            # Secondary Z uses decorrelated row on same slot
            mp_z2[h, layer, qubit] = map_z2_idx(t)

            # Primary X assigned to swapped head and same (layer, qubit)
            h_sw = 1 - h
            mp_x1[h_sw, layer, qubit] = map_x1_idx(t)
            # Secondary X assigned with additional qubit rotation to mitigate grouping
            qb2 = (qubit + (layer + 1)) % Q if Q > 0 else 0
            mp_x2[h_sw, layer, qb2] = map_x2_idx(t)
        return mp_z1, mp_z2, mp_x1, mp_x2

    def _angle_from_map(
        self,
        mp: np.ndarray,
        head: int,
        layer: int,
        qubit: int,
        proj: np.ndarray,
        s_layer: np.ndarray,
    ) -> float:
        idx = int(mp[head, layer, qubit])
        if idx < 0:
            return 0.0
        return float(s_layer[layer] * float(proj[idx]))

    def _apply_ring_entangler(self, perm: np.ndarray) -> None:
        Q = self.Q
        if Q <= 1:
            return
        for i in range(Q):
            c = self.work_wires[int(perm[i])]
            t = self.work_wires[int(perm[(i + 1) % Q])]
            qml.CNOT(wires=[c, t])

    def _build_entangler_permutations(self, Q: int, L: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        # Candidate permutations (deterministic, compact library)
        cands: List[np.ndarray] = []
        cands.append(np.arange(Q, dtype=int))  # identity
        if Q > 1:
            cands.append(np.arange(Q - 1, -1, -1, dtype=int))  # reverse
        if Q > 2:
            for k in [1, 2]:
                cands.append(np.array([(i + k) % Q for i in range(Q)], dtype=int))  # rotations
        if Q > 2:
            # perfect shuffle style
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

        # Greedy edge-balance for pass1
        edge_counts: Dict[Tuple[int, int], int] = {}

        def edges_for_perm(p: np.ndarray) -> List[Tuple[int, int]]:
            es = []
            for i in range(Q):
                a = int(p[i])
                b = int(p[(i + 1) % Q])
                es.append((min(a, b), max(a, b)))
            return es

        perms1: List[np.ndarray] = []
        for _ in range(L):
            best_score = None
            best_perm = None
            for p in cands:
                E = edges_for_perm(p)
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
            assert best_perm is not None
            perms1.append(best_perm.copy())
            for e in edges_for_perm(best_perm):
                edge_counts[e] = edge_counts.get(e, 0) + 1

        # Pass2 permutations: complementary (reverse direction ring) to mitigate ordering
        perms2: List[np.ndarray] = []
        if Q <= 1:
            perms2 = [np.arange(Q, dtype=int) for _ in range(L)]
        else:
            for p in perms1:
                # Reverse ring direction: apply permutation that walks p in reverse
                p_rev = p[::-1].copy()
                perms2.append(p_rev)
        return perms1, perms2

    @staticmethod
    def _bit_reverse(x: int, nbits: int) -> int:
        y = 0
        for _ in range(nbits):
            y = (y << 1) | (x & 1)
            x >>= 1
        return y

    def _compute_percentile_safe_scale(self) -> float:
        # Deterministic validation set in [0,1]^80 -> centered
        rng = np.random.RandomState(self._SCALE_SEED)
        Xv = rng.rand(self._VAL_M, self._N_FEATURES) - 0.5
        # OPS projections for all rows
        Y = Xv.dot(self._B.T)  # shape (M, 80)
        D = np.abs(Y).reshape(-1)

        q_p = float(np.percentile(D, self.percentile))
        q_max = float(np.max(D))

        s_var = float(np.sqrt(12.0 * max(1e-12, self.variance_target)))
        s_p = float(self.theta_cap / max(1e-12, q_p))
        s_max = float((np.pi - self._EPS_MARGIN) / max(1e-12, q_max))
        s = min(s_var, s_p, s_max)

        # Wrap detector and correction
        for _ in range(self._WRAP_ITERS):
            frac_wrap = float(np.mean((s * D) > np.pi))
            if frac_wrap <= self.wrap_tolerance:
                break
            s = s * float(np.sqrt(max(1e-12, self.wrap_tolerance) / max(1e-12, frac_wrap)))
        return float(s)

    @staticmethod
    def _dct_ortho(n: int) -> np.ndarray:
        # Orthonormal DCT-II (rows orthonormal)
        k = np.arange(n)[:, None]
        m = np.arange(n)[None, :]
        mat = np.cos(np.pi * (m + 0.5) * k / n)
        mat[0, :] *= (1.0 / np.sqrt(n))
        mat[1:, :] *= np.sqrt(2.0 / n)
        return mat
