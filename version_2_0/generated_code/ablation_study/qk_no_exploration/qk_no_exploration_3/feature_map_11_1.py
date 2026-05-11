import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional
import pennylane as qml


class RRPalXYRZXYZQCalOBv3FeatureMap(BaseFeatureMap):
    """RR-PalXYRZ-XYZ-QCal-OB-v3 feature map.

    A deterministic round-robin, palindromic XYRZ feature map with anti-aliasing
    banks and offline quantile calibration.

    Only core hyperparameters are exposed; all other constants are fixed to
    deterministic defaults.
    """

    # Fixed deterministic design constants (non-essential hyperparameters)
    _D_INPUT: int = 80  # PCA-compressed input dimension
    _S_MAX: float = math.pi / 4.0
    _T_PERM: int = 5
    _F_SINGLE: float = 1.0
    _F_PAIR: float = 1.0
    _F_TRIAD_DEFAULT: float = 0.25
    _MSEG_SINGLE: int = 1
    _MSEG_PAIR: int = 3
    _MSEG_TRIAD: int = 1
    _EPS: float = 1e-12

    # Anti-aliasing bank strides (pairwise coprime with 80)
    _STRIDE_SINGLE: int = 31
    _STRIDE_PAIR: int = 29
    _STRIDE_TRIAD: int = 23

    # Seeds for deterministic components
    _SEED_PERM: int = 7331
    _SEED_SIGNED_RAND: int = 4242

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        use_triads: bool = True,
        T_triads: int = 2,
        f_triad: Optional[float] = None,
    ) -> None:
        """Initialize the RR-PalXYRZ-XYZ-QCal-OB-v3 feature map class.

        Args:
            n_qubits (int): number of qubits
            n_layers (Optional[int], optional): circuit depth in round-robin matchings.
                Default is the deterministic fallback k_safe = min(32, ceil(sqrt(n)), n-1).
            use_triads (bool, optional): enable 3-body ZZZ triads (validated policy).
                Defaults to True.
            T_triads (int, optional): insert triads every T_triads layers. Defaults to 2.
            f_triad (Optional[float], optional): triad calibration fraction multiplier.
                Defaults to 0.25 when None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Depth (deterministic fallback budget)
        if n_layers is None:
            self.n_layers: int = int(min(32, math.ceil(math.sqrt(max(1, n_qubits))), max(0, n_qubits - 1)))
        else:
            self.n_layers = int(n_layers)

        # Triad policy
        self.use_triads: bool = bool(use_triads)
        self.T_triads: int = int(max(1, T_triads))
        self.f_triad: float = float(self._F_TRIAD_DEFAULT if f_triad is None else f_triad)

        # Composite size adaptation
        self.m_comp: int = 5 if n_qubits <= 32 else 3

        # Build deterministic components once
        self._d: int = self._D_INPUT
        self._perms: List[np.ndarray] = self._build_permutations(self._d)
        self._bank_A: np.ndarray = self._build_dct_bank(self._d)  # for single-qubit encodings
        self._bank_B: np.ndarray = self._build_dct_bank(self._d)  # for pairwise encodings
        self._bank_C: np.ndarray = self._build_dct_bank(self._d)  # for triad encodings
        self._matchings: List[List[Tuple[int, int]]] = self._round_robin_matchings(self.n_qubits)

        # Quantile calibration for deterministic scaling
        self.s_single, self.s_pair, self.s_triad = self._calibrate_scales()

    # -----------------------
    # Public API: circuit body
    # -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Input guard (truncate or pad deterministically if dimension differs)
        if x.shape[0] != self._d:
            if x.shape[0] > self._d:
                x_eff = x[: self._d]
            else:
                x_eff = np.zeros((self._d,), dtype=float)
                x_eff[: x.shape[0]] = x
        else:
            x_eff = x

        # Initial layer of Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # Layered encoding
        for l in range(self.n_layers):
            xp = self._apply_perm(x_eff, l)

            # Pre-mixing (light) + local Z encodings
            for q in range(self.n_qubits):
                phi = self._single_phi(l, q, xp)
                # Light pre-mixing encourages expressivity with palindromic friendliness
                qml.RX(phi=0.25 * phi, wires=q)
                qml.RY(phi=0.125 * phi, wires=q)
                # Primary Z embedding
                qml.RZ(phi=phi, wires=q)

            # Pairwise palindromic XYRZ blocks via round-robin matching
            pairs = self._matchings[l % len(self._matchings)] if len(self._matchings) > 0 else []
            for (i, j) in pairs:
                gamma = self._pair_gamma(l, i, j, xp)
                # Palindromic block enabling peephole cancellations
                qml.CNOT(wires=[i, j])
                qml.RZ(phi=gamma, wires=j)
                qml.RX(phi=0.5 * gamma, wires=i)
                qml.RY(phi=-0.5 * gamma, wires=j)
                qml.CNOT(wires=[i, j])

            # Optional triads every T_triads layers
            if self.use_triads and (l % self.T_triads == 0):
                triads = self._disjoint_triads(self.n_qubits, offset=l)
                for (i, j, k) in triads:
                    eta = self._triad_eta(l, i, j, k, xp)
                    # Implement exp(-i * eta * Z_i Z_j Z_k) via parity mapping on k
                    qml.CNOT(wires=[i, k])
                    qml.CNOT(wires=[j, k])
                    qml.RZ(phi=2.0 * eta, wires=k)
                    qml.CNOT(wires=[j, k])
                    qml.CNOT(wires=[i, k])

            # Light post-mixing (palindromic structure encourages cancellations across layers)
            for q in range(self.n_qubits):
                phi = self._single_phi(l, q, xp)
                qml.RZ(phi=0.25 * phi, wires=q)

    # -----------------------
    # Deterministic helpers
    # -----------------------
    def _build_permutations(self, d: int) -> List[np.ndarray]:
        rng = np.random.default_rng(self._SEED_PERM)
        perm0 = np.arange(d, dtype=int)
        perm1 = np.roll(perm0, shift=7)
        perm2 = rng.permutation(d)
        return [perm0, perm1, perm2]

    def _apply_perm(self, x: np.ndarray, layer: int) -> np.ndarray:
        perm_idx = (layer // self._T_PERM) % len(self._perms)
        return x[self._perms[perm_idx]]

    def _build_dct_bank(self, d: int) -> np.ndarray:
        # DCT-II orthonormal basis (rows): C[k, n] = alpha_k * cos(pi*(n+0.5)*k/d)
        C = np.zeros((d, d), dtype=float)
        for k in range(d):
            alpha = math.sqrt(1.0 / d) if k == 0 else math.sqrt(2.0 / d)
            n = np.arange(d, dtype=float)
            C[k] = alpha * np.cos(math.pi * (n + 0.5) * (k / d))
        return C

    def _round_robin_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        if n < 2:
            return []
        # Standard round-robin tournament schedule
        players = list(range(n))
        if n % 2 == 1:
            players.append(-1)  # dummy bye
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
            # rotate
            arr = [arr[0]] + [arr[-1]] + arr[1:-1]
        return schedule

    def _disjoint_triads(self, n: int, offset: int) -> List[Tuple[int, int, int]]:
        if n < 3:
            return []
        idx = [((k + offset) % n) for k in range(n)]
        triads: List[Tuple[int, int, int]] = []
        m = (n // 3) * 3
        for t in range(0, m, 3):
            triads.append((idx[t], idx[t + 1], idx[t + 2]))
        return triads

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

    def _single_phi(self, l: int, q: int, xp: np.ndarray) -> float:
        base = (l * 131 + q * 17 + 7) % self._d
        raw = self._composite_response(
            bank=self._bank_A,
            x=xp,
            base_idx=base,
            stride=self._STRIDE_SINGLE,
            weight_seed=(l + q),
            m=self.m_comp,
        )
        return self.s_single * raw

    def _pair_gamma(self, l: int, i: int, j: int, xp: np.ndarray) -> float:
        base_i = (l * 193 + i * 19 + 11) % self._d
        base_j = (l * 197 + j * 23 + 13) % self._d
        bi = self._composite_response(
            bank=self._bank_B,
            x=xp,
            base_idx=base_i,
            stride=self._STRIDE_PAIR,
            weight_seed=(l + i),
            m=self.m_comp,
        )
        bj = self._composite_response(
            bank=self._bank_B,
            x=xp,
            base_idx=base_j,
            stride=self._STRIDE_PAIR,
            weight_seed=(l + j + 1),
            m=self.m_comp,
        )
        p = (i + j + l) & 1
        mix = (bi + ((-1.0) ** p) * bj) / math.sqrt(2.0)
        return self.s_pair * mix

    def _triad_eta(self, l: int, i: int, j: int, k: int, xp: np.ndarray) -> float:
        base_i = (l * 257 + i * 29 + 17) % self._d
        base_j = (l * 263 + j * 31 + 19) % self._d
        base_k = (l * 269 + k * 37 + 23) % self._d
        ci = self._composite_response(
            bank=self._bank_C,
            x=xp,
            base_idx=base_i,
            stride=self._STRIDE_TRIAD,
            weight_seed=(l + i + 3),
            m=self.m_comp,
        )
        cj = self._composite_response(
            bank=self._bank_C,
            x=xp,
            base_idx=base_j,
            stride=self._STRIDE_TRIAD,
            weight_seed=(l + j + 5),
            m=self.m_comp,
        )
        ck = self._composite_response(
            bank=self._bank_C,
            x=xp,
            base_idx=base_k,
            stride=self._STRIDE_TRIAD,
            weight_seed=(l + k + 7),
            m=self.m_comp,
        )
        raw = (ci + cj + ck) / math.sqrt(3.0)
        return self.s_triad * raw

    # -----------------------
    # Quantile calibration
    # -----------------------
    def _build_probes(self) -> List[np.ndarray]:
        d = self._d
        probes: List[np.ndarray] = []
        # Canonical spikes
        probes.extend(np.eye(d, dtype=float))
        # DCT basis rows
        probes.extend(self._bank_A.copy())
        # One signed random vector
        rng = np.random.default_rng(self._SEED_SIGNED_RAND)
        rand_signs = rng.choice([-1.0, 1.0], size=d).astype(float)
        probes.append(rand_signs)
        return probes

    def _calibrate_scales(self) -> Tuple[float, float, float]:
        probes = self._build_probes()
        # Collect absolute raw responses for 95th percentile
        vals_single: List[float] = []
        vals_pair: List[float] = []
        vals_triad: List[float] = []

        # Limit qubits in calibration for determinism and cost (still robust)
        Qcal = min(self.n_qubits, 10)

        for l in range(self.n_layers):
            for v in probes:
                xp = self._apply_perm(v, l)
                # single
                for q in range(Qcal):
                    raw = self._composite_response(
                        bank=self._bank_A,
                        x=xp,
                        base_idx=(l * 131 + q * 17 + 7) % self._d,
                        stride=self._STRIDE_SINGLE,
                        weight_seed=(l + q),
                        m=self.m_comp,
                    )
                    vals_single.append(abs(raw))
                # pair (use scheduled pairs for this layer)
                pairs = self._matchings[l % len(self._matchings)] if len(self._matchings) > 0 else []
                for (i, j) in pairs:
                    bi = self._composite_response(
                        bank=self._bank_B,
                        x=xp,
                        base_idx=(l * 193 + i * 19 + 11) % self._d,
                        stride=self._STRIDE_PAIR,
                        weight_seed=(l + i),
                        m=self.m_comp,
                    )
                    bj = self._composite_response(
                        bank=self._bank_B,
                        x=xp,
                        base_idx=(l * 197 + j * 23 + 13) % self._d,
                        stride=self._STRIDE_PAIR,
                        weight_seed=(l + j + 1),
                        m=self.m_comp,
                    )
                    p = (i + j + l) & 1
                    mix = (bi + ((-1.0) ** p) * bj) / math.sqrt(2.0)
                    vals_pair.append(abs(mix))
                # triad
                if self.use_triads and (l % self.T_triads == 0):
                    triads = self._disjoint_triads(Qcal, offset=l)
                    for (i, j, k) in triads:
                        ci = self._composite_response(
                            bank=self._bank_C,
                            x=xp,
                            base_idx=(l * 257 + i * 29 + 17) % self._d,
                            stride=self._STRIDE_TRIAD,
                            weight_seed=(l + i + 3),
                            m=self.m_comp,
                        )
                        cj = self._composite_response(
                            bank=self._bank_C,
                            x=xp,
                            base_idx=(l * 263 + j * 31 + 19) % self._d,
                            stride=self._STRIDE_TRIAD,
                            weight_seed=(l + j + 5),
                            m=self.m_comp,
                        )
                        ck = self._composite_response(
                            bank=self._bank_C,
                            x=xp,
                            base_idx=(l * 269 + k * 37 + 23) % self._d,
                            stride=self._STRIDE_TRIAD,
                            weight_seed=(l + k + 7),
                            m=self.m_comp,
                        )
                        vals_triad.append(abs((ci + cj + ck) / math.sqrt(3.0)))

        def q95(arr: List[float]) -> float:
            if len(arr) == 0:
                return 1.0
            return float(np.quantile(np.asarray(arr, dtype=float), 0.95))

        pool_q95_single = max(q95(vals_single), self._EPS)
        pool_q95_pair = max(q95(vals_pair), self._EPS)
        pool_q95_triad = max(q95(vals_triad), self._EPS)

        theta95_single_sub = 0.125 / float(self._MSEG_SINGLE)
        theta95_pair_sub = 0.125 / float(self._MSEG_PAIR)
        theta95_triad_sub = 0.125 / float(self._MSEG_TRIAD)

        s_single = min(self._S_MAX, (theta95_single_sub * self._F_SINGLE) / pool_q95_single)
        s_pair = min(self._S_MAX, (theta95_pair_sub * self._F_PAIR) / pool_q95_pair)
        s_triad = min(self._S_MAX, (theta95_triad_sub * self.f_triad) / pool_q95_triad)
        return s_single, s_pair, s_triad
