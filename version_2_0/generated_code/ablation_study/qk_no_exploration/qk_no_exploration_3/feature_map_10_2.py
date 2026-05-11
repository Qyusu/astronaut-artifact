import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple, Optional


class RR6PentaEchoTRIQ95FeatureMap(BaseFeatureMap):
    """RR6-PentaEcho-TRI-Q95 (final-refined) feature map.

    - Works for any number of qubits (dynamic wires).
    - Implements deterministic round-robin pairs and disjoint triads per macro-layer.
    - Faithful primitive decompositions: ZZ via 2 CNOTs + 1 RZ, ZZZ via 4 CNOTs + 1 RZ.
    - Penta-echo 2-qubit block: five sequential Pauli-coupling segments (XX/ZZ/YY/ZZ/XX) with echo signs.
    - Linear encodings with q95-like default scaling and small deterministic heterogeneity.

    Args:
        n_qubits (int): number of qubits
        depth (Optional[int]): macro-layer repetitions L; if None, chosen adaptively from input dim
        theta_single (float): base single-qubit strength; default 0.5
        m_pair (Optional[float]): pair-bank multiplier; default 1/sqrt(3)
        m_triad (Optional[float]): triad-bank multiplier; default 1/sqrt(3)
        hetero_amp (float): tiny deterministic heterogeneity magnitude; default 0.03
        triad_frame (str): 'mixed' (default), 'x', or 'y' frame for triad blocks
        layer_stride (Optional[int]): coprime layer stride for row mapping; if None, auto-select
        seed (int): deterministic seed-like knob for coprime stride preferences
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        theta_single: float = 0.5,
        m_pair: Optional[float] = None,
        m_triad: Optional[float] = None,
        hetero_amp: float = 0.03,
        triad_frame: str = "mixed",
        layer_stride: Optional[int] = None,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: Optional[int] = depth
        self.theta_single: float = float(theta_single)
        self.m_pair: float = float(1.0 / np.sqrt(3.0)) if m_pair is None else float(m_pair)
        self.m_triad: float = float(1.0 / np.sqrt(3.0)) if m_triad is None else float(m_triad)
        self.hetero_amp: float = float(hetero_amp)
        self.triad_frame: str = str(triad_frame).lower()
        self.layer_stride_pref: Optional[int] = layer_stride
        self._seed = int(seed)
        # preferred offsets and strides (adapted to M at runtime)
        self._offset_A_pref = 0
        self._offset_B_pref = 5
        self._offset_C_pref = 11
        self._sA_pref = 1
        self._sB_pref = 13
        self._sC_pref = 21
        # preferred intra-gate deltas for distinct 3-row combos (adapt to M)
        self._DeltaA_pref = (17, 33)
        self._DeltaB_pref = (19, 41)
        self._DeltaC_pref = (7, 29)

    # ------------------------- Helper utilities -------------------------
    @staticmethod
    def _coprime_stride(M: int, pref: int) -> int:
        if M <= 1:
            return 0
        s = max(1, pref % M)
        for _ in range(2 * M + 7):
            if gcd(s, M) == 1:
                return s
            s = (s + 1) % M
            if s == 0:
                s = 1
        return 1

    @staticmethod
    def _choose_deltas(M: int, d1_pref: int, d2_pref: int) -> Tuple[int, int]:
        if M <= 3:
            return (1 % max(1, M), 2 % max(1, M))
        d1 = d1_pref % M
        d2 = d2_pref % M
        if d1 == 0:
            d1 = 1
        if d2 == 0 or d2 == d1:
            d2 = (d1 + max(1, M // 3)) % M or 1
        if d1 == d2:
            d2 = (d1 + 1) % M or 1
        return (d1, d2)

    @staticmethod
    def _default_depth_from_dim(n_qubits: int, M: int) -> int:
        n = n_qubits
        # rows used per layer by each bank (each gate consumes 3 rows deterministically)
        rows_A = 3 * n
        rows_B = 3 * (n // 2)
        rows_C = 3 * (n // 3)
        def ceil_div(a, b):
            return (a + b - 1) // b if b > 0 else 1
        L = max(2, ceil_div(M, max(1, rows_A)), ceil_div(M, max(1, rows_B)), ceil_div(M, max(1, rows_C)))
        return int(min(L, 9))

    def _row_indices(self, g: int, l: int, M: int, s_layer: int,
                      s_bank: int, offset_bank: int, Delta12: Tuple[int, int]) -> Tuple[int, int, int]:
        base = (offset_bank + g * s_bank + l * s_layer) % M
        d1, d2 = Delta12
        r1 = base % M
        r2 = (base + d1) % M
        r3 = (base + d2) % M
        return (r1, r2, r3)

    # ---------------------- Scheduling helpers ----------------------
    def _rr_pairs(self, l: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        for k in range(n // 2):
            i = (2 * k + l) % n
            j = (2 * k + 1 + l) % n
            if i != j:
                pairs.append((i, j))
        return pairs

    def _triads(self, l: int) -> List[Tuple[int, int, int]]:
        n = self.n_qubits
        triads: List[Tuple[int, int, int]] = []
        for k in range(n // 3):
            a = (3 * k + l) % n
            b = (3 * k + 1 + l) % n
            c = (3 * k + 2 + l) % n
            if len({a, b, c}) == 3:
                triads.append((a, b, c))
        return triads

    # ---------------------- Primitive decompositions ----------------------
    @staticmethod
    def _zz_exp(i: int, j: int, theta: float) -> None:
        # e^{-i theta Z_i Z_j}
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=2.0 * theta, wires=j)
        qml.CNOT(wires=[i, j])

    @staticmethod
    def _zzz_exp(i: int, j: int, k: int, eta: float) -> None:
        # e^{-i eta Z_i Z_j Z_k}
        qml.CNOT(wires=[i, k])
        qml.CNOT(wires=[j, k])
        qml.RZ(phi=2.0 * eta, wires=k)
        qml.CNOT(wires=[j, k])
        qml.CNOT(wires=[i, k])

    @staticmethod
    def _to_frame_X(qubits: List[int]) -> None:
        for q in qubits:
            qml.Hadamard(wires=q)

    @staticmethod
    def _from_frame_X(qubits: List[int]) -> None:
        for q in qubits:
            qml.Hadamard(wires=q)

    @staticmethod
    def _to_frame_Y(qubits: List[int]) -> None:
        for q in qubits:
            qml.Hadamard(wires=q)
            qml.adjoint(qml.S)(wires=q)  # S† H

    @staticmethod
    def _from_frame_Y(qubits: List[int]) -> None:
        for q in qubits:
            qml.S(wires=q)
            qml.Hadamard(wires=q)  # (S† H)† = H S

    # ---------------------- Mixers ----------------------
    def _mixer_pre(self, l: int) -> None:
        for q in range(self.n_qubits):
            if ((q + l) & 1) == 0:
                qml.Hadamard(wires=q)
            else:
                qml.S(wires=q)

    def _mixer_post(self, l: int) -> None:
        for q in range(self.n_qubits):
            if ((q + l) & 1) == 0:
                qml.Hadamard(wires=q)
            else:
                qml.adjoint(qml.S)(wires=q)

    # ---------------------- Scales ----------------------
    def _scales(self) -> Tuple[float, float, float]:
        eps_A = 0.0
        eps_B = +self.hetero_amp
        eps_C = -0.5 * self.hetero_amp
        sA = self.theta_single * (1.0 + eps_A)
        sB = self.theta_single * self.m_pair * (1.0 + eps_B)
        sC = self.theta_single * self.m_triad * (1.0 + eps_C)
        return (sA, sB, sC)

    # ---------------------- Circuit stages ----------------------
    def _singles_stage(self, x: np.ndarray, l: int, M: int, s_layer: int,
                        sA_stride: int, offA: int, DeltaA: Tuple[int, int], sA: float) -> None:
        # Two linear encodings per qubit (RZ, RY) using 3-row balanced forms
        for q in range(self.n_qubits):
            r1, r2, r3 = self._row_indices(g=q, l=l, M=M, s_layer=s_layer,
                                           s_bank=sA_stride, offset_bank=offA, Delta12=DeltaA)
            z_form = (x[r1] - x[r2] + x[r3]) / np.sqrt(3.0)
            y_form = (x[r1] + x[r2] - x[r3]) / np.sqrt(3.0)
            qml.RZ(phi=float(sA * z_form), wires=q)
            qml.RY(phi=float(sA * y_form), wires=q)

    def _pair_penta_echo(self, x: np.ndarray, i: int, j: int, g_idx: int, l: int,
                          M: int, s_layer: int, sB_stride: int, offB: int, DeltaB: Tuple[int, int], sB: float) -> None:
        # three distinct rows per pair
        r1, r2, r3 = self._row_indices(g=g_idx, l=l, M=M, s_layer=s_layer,
                                       s_bank=sB_stride, offset_bank=offB, Delta12=DeltaB)
        # centered combos and differences
        u = (x[r1] - x[r2]) / np.sqrt(2.0)
        v = (x[r2] - x[r3]) / np.sqrt(2.0)
        w = ((x[r1] - 0.5) + (x[r2] - 0.5) + (x[r3] - 0.5)) / np.sqrt(3.0)
        th_x = float(sB * u)
        th_y = float(sB * v)
        th_z = float(0.5 * sB * w)
        # Segment 1: XX(+)
        self._to_frame_X([i, j])
        self._zz_exp(i=i, j=j, theta=th_x)
        self._from_frame_X([i, j])
        # Segment 2: ZZ(+)
        self._zz_exp(i=i, j=j, theta=th_z)
        # Segment 3: YY(+)
        self._to_frame_Y([i, j])
        self._zz_exp(i=i, j=j, theta=th_y)
        self._from_frame_Y([i, j])
        # Segment 4: ZZ(-)
        self._zz_exp(i=i, j=j, theta=-th_z)
        # Segment 5: XX(-)
        self._to_frame_X([i, j])
        self._zz_exp(i=i, j=j, theta=-th_x)
        self._from_frame_X([i, j])

    def _triad_block(self, x: np.ndarray, a: int, b: int, c: int, g_idx: int, l: int,
                      M: int, s_layer: int, sC_stride: int, offC: int, DeltaC: Tuple[int, int], sC: float) -> None:
        r1, r2, r3 = self._row_indices(g=g_idx, l=l, M=M, s_layer=s_layer,
                                       s_bank=sC_stride, offset_bank=offC, Delta12=DeltaC)
        eta = float(sC * (((x[r1] - 0.5) + (x[r2] - 0.5) + (x[r3] - 0.5)) / np.sqrt(3.0)))
        if self.triad_frame == 'x':
            self._to_frame_X([a, b, c])
            self._zzz_exp(i=a, j=b, k=c, eta=eta)
            self._from_frame_X([a, b, c])
        elif self.triad_frame == 'y':
            self._to_frame_Y([a, b, c])
            self._zzz_exp(i=a, j=b, k=c, eta=eta)
            self._from_frame_Y([a, b, c])
        else:
            if ((l + g_idx) & 1) == 0:
                self._to_frame_X([a, b, c])
                self._zzz_exp(i=a, j=b, k=c, eta=eta)
                self._from_frame_X([a, b, c])
            else:
                self._to_frame_Y([a, b, c])
                self._zzz_exp(i=a, j=b, k=c, eta=eta)
                self._from_frame_Y([a, b, c])

    # ---------------------- Main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for RR6-PentaEcho-TRI-Q95 feature map.

        Args:
            x (np.ndarray): input data shape (M,), typically M=80 with values in [0, 1].
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        M = int(x.shape[0])
        # depth selection
        L = int(self.depth) if (self.depth is not None and self.depth > 0) else self._default_depth_from_dim(self.n_qubits, M)
        # strides/deltas adapted to M
        s_layer_pref = 31 if self.layer_stride_pref is None else int(self.layer_stride_pref)
        s_layer = self._coprime_stride(M, s_layer_pref)
        sA_stride = self._coprime_stride(M, self._sA_pref)
        sB_stride = self._coprime_stride(M, self._sB_pref)
        sC_stride = self._coprime_stride(M, self._sC_pref)
        offA = self._offset_A_pref % max(1, M)
        offB = self._offset_B_pref % max(1, M)
        offC = self._offset_C_pref % max(1, M)
        DeltaA = self._choose_deltas(M, *self._DeltaA_pref)
        DeltaB = self._choose_deltas(M, *self._DeltaB_pref)
        DeltaC = self._choose_deltas(M, *self._DeltaC_pref)
        # scales
        sA, sB, sC = self._scales()

        # Initial H^{\otimes n}
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # Macro-layers
        for l in range(L):
            # Singles bank
            self._singles_stage(x=x, l=l, M=M, s_layer=s_layer,
                                sA_stride=sA_stride, offA=offA, DeltaA=DeltaA, sA=sA)

            # Pre mixer
            self._mixer_pre(l=l)

            # Pair penta-echo bank
            pairs = self._rr_pairs(l=l)
            for g_idx, (i, j) in enumerate(pairs):
                self._pair_penta_echo(x=x, i=i, j=j, g_idx=g_idx, l=l, M=M, s_layer=s_layer,
                                      sB_stride=sB_stride, offB=offB, DeltaB=DeltaB, sB=sB)

            # Triad bank
            triads = self._triads(l=l)
            for g_idx, (a, b, c) in enumerate(triads):
                self._triad_block(x=x, a=a, b=b, c=c, g_idx=g_idx, l=l, M=M, s_layer=s_layer,
                                  sC_stride=sC_stride, offC=offC, DeltaC=DeltaC, sC=sC)

            # Post mixer
            self._mixer_post(l=l)
