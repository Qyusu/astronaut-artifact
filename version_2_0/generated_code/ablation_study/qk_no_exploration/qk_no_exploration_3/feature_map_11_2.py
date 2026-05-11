import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional, Dict
import pennylane as qml


class RR6PentaEcho2AxisXYZQCalv3FeatureMap(BaseFeatureMap):
    """RR6-PentaEcho-2Axis-XYZ-QCal-v3 feature map.

    Deterministic round-robin pair blocks with penta-echo ZZ evolutions and
    optional ladder-style ZZZ triads, using 2-axis local encoders (RZ then RY).
    Banks and scales are deterministically calibrated from fixed probe sets.

    Notes:
    - Works with any number of qubits (n_qubits >= 1).
    - No measurements are performed.
    - All angles are linear functionals of x and calibration is non-trainable.
    """

    # Fixed design constants
    _D_INPUT: int = 80
    _S_MAX: float = math.pi / 4.0
    _TAU_TRIM: float = 0.05  # winsorization trim fraction (used for robust q95)

    # Composite sizes and echo structure
    _PENTA_SEGMENTS: int = 5
    _MSEG_PAIR: int = _PENTA_SEGMENTS  # for theta95 scaling of pair ZZ segments
    _MSEG_TRIAD: int = 1

    # Bank strides (coprime with 80)
    _STRIDE_A: int = 31  # for phi^z
    _STRIDE_A2: int = 29  # for phi^y
    _STRIDE_B: int = 23  # for gamma_{ij}
    _STRIDE_C: int = 37  # for eta_{ijk}

    # Seeds for determinism
    _SEED_PERM: int = 17041
    _SEED_SIGNED_RAND: int = 9157

    # Diversity penalty for triad greedy selection
    _LAMBDA_DIV: float = 0.5

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        use_triads: bool = True,
        T_triads: int = 3,
        triad_density: float = 0.34,
    ) -> None:
        """Initialize the RR6-PentaEcho-2Axis-XYZ-QCal-v3 feature map.

        Args:
            n_qubits (int): number of qubits
            n_layers (Optional[int], optional): number of layers. Default is
                min(18, max(6, 2*ceil(sqrt(n_qubits)))) which works well at n=10.
            use_triads (bool, optional): enable ZZZ triads (ladder gadget). Default True.
            T_triads (int, optional): triads inserted every T_triads layers. Default 3.
            triad_density (float, optional): fraction of disjoint triads to keep per layer
                after scoring (0..1]. Default 0.34.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Layers default tuned for 10-qubit kernels
        if n_layers is None:
            self.n_layers: int = int(min(18, max(6, 2 * math.ceil(math.sqrt(max(1, n_qubits))))))
        else:
            self.n_layers = int(max(1, n_layers))

        self.use_triads: bool = bool(use_triads)
        self.T_triads: int = int(max(1, T_triads))
        self.triad_density: float = float(min(1.0, max(0.0, triad_density)))

        # Composite size adaptation (cheap, deterministic)
        self.m_comp: int = 5 if n_qubits <= 32 else 3

        # Determine banks and schedule
        self._d: int = self._D_INPUT
        self._perms: List[np.ndarray] = self._build_permutations(self._d)
        self._bank_A: np.ndarray = self._build_dct_bank(self._d)  # for single-qubit encoders
        self._bank_B: np.ndarray = self._build_dct_bank(self._d)  # for pairwise ZZ
        self._bank_C: np.ndarray = self._build_dct_bank(self._d)  # for triads
        self._matchings: List[List[Tuple[int, int]]] = self._round_robin_matchings(self.n_qubits)

        # Calibrate deterministic scales for angles
        self.s_phi_z, self.s_phi_y, self.s_pair, self.s_triad = self._calibrate_scales()

        # Precompute scored triad selections per layer (deterministic)
        self._triads_per_layer: Dict[int, List[Tuple[int, int, int]]] = {}
        if self.use_triads:
            for l in range(self.n_layers):
                if l % self.T_triads == 0:
                    self._triads_per_layer[l] = self._select_triads_for_layer(l)
                else:
                    self._triads_per_layer[l] = []
        else:
            for l in range(self.n_layers):
                self._triads_per_layer[l] = []

    # =====================
    # Quantum feature map
    # =====================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure input length is exactly _d by deterministic pad/truncate
        if x.shape[0] != self._d:
            if x.shape[0] > self._d:
                xp0 = x[: self._d]
            else:
                xp0 = np.zeros((self._d,), dtype=float)
                xp0[: x.shape[0]] = x
        else:
            xp0 = x

        # Initial Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # Layered encoding
        for l in range(self.n_layers):
            xp = self._apply_perm(xp0, l)

            # U_{2-axis}: per-qubit RZ then RY with linear angles
            for q in range(self.n_qubits):
                phi_z = self._phi_z(l, q, xp)
                phi_y = self._phi_y(l, q, xp)
                qml.RZ(phi=phi_z, wires=q)
                qml.RY(phi=phi_y, wires=q)

            # Pairwise penta-echo ZZ blocks for current matching
            pairs = self._matchings[l % len(self._matchings)] if len(self._matchings) > 0 else []
            for (i, j) in pairs:
                gamma = self._gamma_pair(l, i, j, xp)
                self._penta_echo_zz(i=i, j=j, theta=gamma)

            # Triads (ladder-style parity gadget) according to selection
            triads = self._triads_per_layer.get(l, [])
            for (i, j, k) in triads:
                eta = self._eta_triad(l, i, j, k, xp)
                self._ladder_zzz(i=i, j=j, k=k, theta=eta)

            # Light post mixing (palindromic-friendly)
            for q in range(self.n_qubits):
                qml.RZ(phi=0.25 * self._phi_z(l, q, xp), wires=q)

    # =====================
    # Deterministic helpers
    # =====================
    def _build_permutations(self, d: int) -> List[np.ndarray]:
        rng = np.random.default_rng(self._SEED_PERM)
        perm0 = np.arange(d, dtype=int)
        perm1 = np.roll(perm0, shift=13)
        perm2 = rng.permutation(d)
        return [perm0, perm1, perm2]

    def _apply_perm(self, x: np.ndarray, layer: int) -> np.ndarray:
        idx = (layer // 5) % len(self._perms)
        return x[self._perms[idx]]

    def _build_dct_bank(self, d: int) -> np.ndarray:
        C = np.zeros((d, d), dtype=float)
        n = np.arange(d, dtype=float)
        for k in range(d):
            alpha = math.sqrt(1.0 / d) if k == 0 else math.sqrt(2.0 / d)
            C[k] = alpha * np.cos(math.pi * (n + 0.5) * (k / d))
        return C

    def _round_robin_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        if n < 2:
            return []
        players = list(range(n))
        if n % 2 == 1:
            players.append(-1)
            n += 1
        half = n // 2
        schedule: List[List[Tuple[int, int]]] = []
        arr = players.copy()
        for _ in range(n - 1):
            round_pairs: List[Tuple[int, int]] = []
            for i in range(half):
                a = arr[i]
                b = arr[n - 1 - i]
                if a != -1 and b != -1:
                    round_pairs.append((a, b))
            schedule.append(round_pairs)
            arr = [arr[0]] + [arr[-1]] + arr[1:-1]
        return schedule

    # --------- composite linear functionals ---------
    def _composite_response(
        self,
        bank: np.ndarray,
        x: np.ndarray,
        base_idx: int,
        stride: int,
        weight_seed: int,
        m: int,
    ) -> float:
        d = bank.shape[0]
        acc = 0.0
        for t in range(m):
            r = (base_idx + (t + 1) * stride) % d
            w = 1.0 if ((weight_seed + t) % 2 == 0) else -1.0
            acc += w * float(np.dot(bank[r], x))
        return acc / math.sqrt(float(m))

    def _composite_vector(
        self,
        bank: np.ndarray,
        base_idx: int,
        stride: int,
        weight_seed: int,
        m: int,
    ) -> np.ndarray:
        d = bank.shape[0]
        v = np.zeros((d,), dtype=float)
        for t in range(m):
            r = (base_idx + (t + 1) * stride) % d
            w = 1.0 if ((weight_seed + t) % 2 == 0) else -1.0
            v += w * bank[r]
        return v / math.sqrt(float(m))

    # --------- angle channels ---------
    def _phi_z(self, l: int, q: int, x: np.ndarray) -> float:
        base = (l * 211 + 17 * (q + 1) + 7) % self._d
        raw = self._composite_response(
            bank=self._bank_A,
            x=x,
            base_idx=base,
            stride=self._STRIDE_A,
            weight_seed=l + q,
            m=self.m_comp,
        )
        return self.s_phi_z * raw

    def _phi_y(self, l: int, q: int, x: np.ndarray) -> float:
        base = (l * 223 + 19 * (q + 1) + 11) % self._d
        raw = self._composite_response(
            bank=self._bank_A,
            x=x,
            base_idx=base,
            stride=self._STRIDE_A2,
            weight_seed=l + q + 3,
            m=self.m_comp,
        )
        return self.s_phi_y * raw

    def _gamma_pair(self, l: int, i: int, j: int, x: np.ndarray) -> float:
        base_i = (l * 233 + 23 * (i + 1) + 13) % self._d
        base_j = (l * 239 + 29 * (j + 1) + 17) % self._d
        bi = self._composite_response(
            bank=self._bank_B,
            x=x,
            base_idx=base_i,
            stride=self._STRIDE_B,
            weight_seed=l + i,
            m=self.m_comp,
        )
        bj = self._composite_response(
            bank=self._bank_B,
            x=x,
            base_idx=base_j,
            stride=self._STRIDE_B,
            weight_seed=l + j + 1,
            m=self.m_comp,
        )
        p = (i + j + l) & 1
        mix = (bi + ((-1.0) ** p) * bj) / math.sqrt(2.0)
        return self.s_pair * mix

    def _eta_triad(self, l: int, i: int, j: int, k: int, x: np.ndarray) -> float:
        base_i = (l * 251 + 31 * (i + 1) + 19) % self._d
        base_j = (l * 257 + 37 * (j + 1) + 23) % self._d
        base_k = (l * 263 + 41 * (k + 1) + 29) % self._d
        ci = self._composite_response(
            bank=self._bank_C,
            x=x,
            base_idx=base_i,
            stride=self._STRIDE_C,
            weight_seed=l + i + 3,
            m=self.m_comp,
        )
        cj = self._composite_response(
            bank=self._bank_C,
            x=x,
            base_idx=base_j,
            stride=self._STRIDE_C,
            weight_seed=l + j + 5,
            m=self.m_comp,
        )
        ck = self._composite_response(
            bank=self._bank_C,
            x=x,
            base_idx=base_k,
            stride=self._STRIDE_C,
            weight_seed=l + k + 7,
            m=self.m_comp,
        )
        return self.s_triad * (ci + cj + ck) / math.sqrt(3.0)

    # --------- blocks: ZZ penta-echo and ZZZ ladder ---------
    def _zz_exp(self, i: int, j: int, theta: float) -> None:
        # exp(-i theta Z_i Z_j) using CNOT sandwich with RZ(2*theta) on target
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=2.0 * theta, wires=j)
        qml.CNOT(wires=[i, j])

    def _u2_premap(self, i: int, j: int, m: int) -> None:
        # Simple alternating local basis maps, invertible per segment
        if m % 2 == 0:
            qml.RX(phi=math.pi / 2.0, wires=i)
            qml.RY(phi=math.pi / 2.0, wires=j)
        else:
            qml.RY(phi=-math.pi / 2.0, wires=i)
            qml.RX(phi=math.pi / 2.0, wires=j)

    def _u2_postmap(self, i: int, j: int, m: int) -> None:
        # Inverse of _u2_premap
        if m % 2 == 0:
            qml.RY(phi=-math.pi / 2.0, wires=j)
            qml.RX(phi=-math.pi / 2.0, wires=i)
        else:
            qml.RX(phi=-math.pi / 2.0, wires=j)
            qml.RY(phi=math.pi / 2.0, wires=i)

    def _penta_echo_zz(self, i: int, j: int, theta: float) -> None:
        seg = self._PENTA_SEGMENTS
        sub = theta / float(seg)
        for m in range(seg):
            self._u2_premap(i=i, j=j, m=m)
            self._zz_exp(i=i, j=j, theta=sub)
            self._u2_postmap(i=i, j=j, m=m)

    def _ladder_zzz(self, i: int, j: int, k: int, theta: float) -> None:
        # Parity mapping on k: exp(-i theta Z_i Z_j Z_k)
        qml.CNOT(wires=[i, k])
        qml.CNOT(wires=[j, k])
        qml.RZ(phi=2.0 * theta, wires=k)
        qml.CNOT(wires=[j, k])
        qml.CNOT(wires=[i, k])

    # --------- triad selection (deterministic greedy with diversity) ---------
    def _select_triads_for_layer(self, l: int) -> List[Tuple[int, int, int]]:
        cands = self._disjoint_triads(self.n_qubits, offset=l)
        if len(cands) == 0:
            return []
        # Build composite vectors for each qubit (linear coefficients in R^80)
        vec_cache: Dict[int, np.ndarray] = {}
        for q in range(self.n_qubits):
            base = (l * 251 + 31 * (q + 1) + 19) % self._d
            vec_cache[q] = self._composite_vector(
                bank=self._bank_C,
                base_idx=base,
                stride=self._STRIDE_C,
                weight_seed=l + q + 3,
                m=self.m_comp,
            )
        # Triad candidate vectors and scores
        tri_vecs: List[np.ndarray] = []
        scores: List[float] = []
        for (i, j, k) in cands:
            u = (vec_cache[i] + vec_cache[j] + vec_cache[k]) / math.sqrt(3.0)
            tri_vecs.append(u)
            scores.append(float(np.dot(u, u)))
        # Greedy selection with diversity penalty
        K = int(math.ceil(self.triad_density * len(cands)))
        K = max(0, min(K, len(cands)))
        if K == 0:
            return []
        selected: List[int] = []
        u_norm = [v / (np.linalg.norm(v) + 1e-12) for v in tri_vecs]
        for _ in range(K):
            best_idx = -1
            best_gain = -1e99
            for idx in range(len(cands)):
                if idx in selected:
                    continue
                gain = scores[idx]
                if selected:
                    pen = 0.0
                    for s in selected:
                        pen += float(np.dot(u_norm[idx], u_norm[s]))
                    gain -= self._LAMBDA_DIV * pen
                if gain > best_gain + 1e-15:
                    best_gain = gain
                    best_idx = idx
            if best_idx >= 0:
                selected.append(best_idx)
            else:
                break
        return [cands[t] for t in selected]

    def _disjoint_triads(self, n: int, offset: int) -> List[Tuple[int, int, int]]:
        if n < 3:
            return []
        idx = [((k + offset) % n) for k in range(n)]
        triads: List[Tuple[int, int, int]] = []
        m = (n // 3) * 3
        for t in range(0, m, 3):
            triads.append((idx[t], idx[t + 1], idx[t + 2]))
        return triads

    # =====================
    # Calibration
    # =====================
    def _build_probes(self) -> List[np.ndarray]:
        d = self._d
        probes: List[np.ndarray] = []
        # Identity spikes
        probes.extend(np.eye(d, dtype=float))
        # DCT rows
        probes.extend(self._bank_A.copy())
        # One signed random vector
        rng = np.random.default_rng(self._SEED_SIGNED_RAND)
        probes.append(rng.choice([-1.0, 1.0], size=d).astype(float))
        return probes

    def _winsorized_q95(self, arr: List[float]) -> float:
        if len(arr) == 0:
            return 1.0
        a = np.asarray(arr, dtype=float)
        if len(a) < 4:
            return float(np.quantile(a, 0.95))
        lo = float(np.quantile(a, self._TAU_TRIM))
        hi = float(np.quantile(a, 1.0 - self._TAU_TRIM))
        a_w = np.clip(a, lo, hi)
        return float(np.quantile(a_w, 0.95))

    def _calibrate_scales(self) -> Tuple[float, float, float, float]:
        probes = self._build_probes()
        vals_phi_z: List[float] = []
        vals_phi_y: List[float] = []
        vals_pair: List[float] = []
        vals_triad: List[float] = []

        Qcal = min(self.n_qubits, 10)

        for l in range(self.n_layers):
            for v in probes:
                xp = self._apply_perm(v, l)
                # singles
                for q in range(Qcal):
                    vals_phi_z.append(abs(self._composite_response(
                        bank=self._bank_A,
                        x=xp,
                        base_idx=(l * 211 + 17 * (q + 1) + 7) % self._d,
                        stride=self._STRIDE_A,
                        weight_seed=l + q,
                        m=self.m_comp,
                    )))
                    vals_phi_y.append(abs(self._composite_response(
                        bank=self._bank_A,
                        x=xp,
                        base_idx=(l * 223 + 19 * (q + 1) + 11) % self._d,
                        stride=self._STRIDE_A2,
                        weight_seed=l + q + 3,
                        m=self.m_comp,
                    )))
                # pairs
                pairs = self._matchings[l % len(self._matchings)] if len(self._matchings) > 0 else []
                for (i, j) in pairs:
                    bi = self._composite_response(
                        bank=self._bank_B,
                        x=xp,
                        base_idx=(l * 233 + 23 * (i + 1) + 13) % self._d,
                        stride=self._STRIDE_B,
                        weight_seed=l + i,
                        m=self.m_comp,
                    )
                    bj = self._composite_response(
                        bank=self._bank_B,
                        x=xp,
                        base_idx=(l * 239 + 29 * (j + 1) + 17) % self._d,
                        stride=self._STRIDE_B,
                        weight_seed=l + j + 1,
                        m=self.m_comp,
                    )
                    p = (i + j + l) & 1
                    vals_pair.append(abs((bi + ((-1.0) ** p) * bj) / math.sqrt(2.0)))
                # triads
                if self.use_triads and (l % self.T_triads == 0):
                    triads = self._disjoint_triads(Qcal, offset=l)
                    for (i, j, k) in triads:
                        ci = self._composite_response(
                            bank=self._bank_C,
                            x=xp,
                            base_idx=(l * 251 + 31 * (i + 1) + 19) % self._d,
                            stride=self._STRIDE_C,
                            weight_seed=l + i + 3,
                            m=self.m_comp,
                        )
                        cj = self._composite_response(
                            bank=self._bank_C,
                            x=xp,
                            base_idx=(l * 257 + 37 * (j + 1) + 23) % self._d,
                            stride=self._STRIDE_C,
                            weight_seed=l + j + 5,
                            m=self.m_comp,
                        )
                        ck = self._composite_response(
                            bank=self._bank_C,
                            x=xp,
                            base_idx=(l * 263 + 41 * (k + 1) + 29) % self._d,
                            stride=self._STRIDE_C,
                            weight_seed=l + k + 7,
                            m=self.m_comp,
                        )
                        vals_triad.append(abs((ci + cj + ck) / math.sqrt(3.0)))

        q95_phi_z = max(self._winsorized_q95(vals_phi_z), 1e-12)
        q95_phi_y = max(self._winsorized_q95(vals_phi_y), 1e-12)
        q95_pair = max(self._winsorized_q95(vals_pair), 1e-12)
        q95_triad = max(self._winsorized_q95(vals_triad), 1e-12)

        # Target per-segment 95th-percentile angles
        theta95_pair_sub = 0.125 / float(self._MSEG_PAIR)
        theta95_triad_sub = 0.125 / float(self._MSEG_TRIAD)
        theta95_phi = 0.125  # per single-qubit axis

        s_phi_z = min(self._S_MAX, theta95_phi / q95_phi_z)
        s_phi_y = min(self._S_MAX, theta95_phi / q95_phi_y)
        s_pair = min(self._S_MAX, theta95_pair_sub / q95_pair)
        s_triad = min(self._S_MAX, 0.25 * theta95_triad_sub / q95_triad)  # conservative triad scale
        return s_phi_z, s_phi_y, s_pair, s_triad
