import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple


class RRPalXYRZTRIQ95v3FeatureMap(BaseFeatureMap):
    """RR-PalXYRZ-TRI-Q95-v3: Faithful palindromic XYRZ triad feature map.

    - Device-agnostic, works for any number of qubits dynamically.
    - Implements exact primitive decompositions for ZZ and ZZZ exponentials.
    - Uses deterministic distinct-3-row mapping per gate with round-robin (RR) pairing and triad partitioning.

    Args:
        n_qubits (int): number of qubits
        depth (int | None): macro-layer repetitions L; if None, chosen adaptively from input dimension M
        theta_single (float): base strength (q95-subscale) for singles; default 0.5
        m_pair (float | None): multiplier for pair bank relative to theta_single; default 1/sqrt(3)
        m_triad (float | None): multiplier for triad bank relative to theta_single; default 1/sqrt(3)
        hetero_amp (float): tiny deterministic heterogeneity magnitude; default 0.03
        triad_frame (str): 'mixed' (default), 'x', or 'y'
        layer_stride (int | None): preferred layer stride for row mapping; if None, selected coprime to M
        seed (int): preferred stride seed for banks (used to pick coprime strides deterministically)
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int | None = None,
        theta_single: float = 0.5,
        m_pair: float | None = None,
        m_triad: float | None = None,
        hetero_amp: float = 0.03,
        triad_frame: str = "mixed",
        layer_stride: int | None = None,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int | None = depth
        self.theta_single: float = float(theta_single)
        self.m_pair: float = float(1.0 / np.sqrt(3.0)) if m_pair is None else float(m_pair)
        self.m_triad: float = float(1.0 / np.sqrt(3.0)) if m_triad is None else float(m_triad)
        self.hetero_amp: float = float(hetero_amp)
        self.triad_frame: str = str(triad_frame).lower()
        self.layer_stride_pref: int | None = layer_stride
        # deterministic stride/offset preferences (adapted to M at runtime)
        self._seed = int(seed)
        self._offset_A_pref = 0
        self._offset_B_pref = 5
        self._offset_C_pref = 11
        # preferred intra-gate deltas (adapt to M if needed)
        self._DeltaA_pref = (17, 33)
        self._DeltaB_pref = (19, 41)
        self._DeltaC_pref = (7, 29)
        # preferred per-bank strides (will be made coprime to M)
        self._sA_pref = 1
        self._sB_pref = 13
        self._sC_pref = 21

    # ------------------------- Helper utilities -------------------------
    @staticmethod
    def _coprime_stride(M: int, pref: int) -> int:
        pref = int(pref) % max(1, M)
        if M <= 1:
            return 0
        if pref == 0:
            pref = 1
        s = pref
        # search upward for a stride coprime to M
        for _ in range(2 * M + 10):
            if gcd(s, M) == 1:
                return s
            s = (s + 1) % M if M > 0 else 1
            if s == 0:
                s = 1
        # fallback: 1 is always coprime to any M>1
        return 1

    @staticmethod
    def _choose_deltas(M: int, d1_pref: int, d2_pref: int) -> Tuple[int, int]:
        if M <= 3:
            return (1 % M, 2 % M)
        d1 = d1_pref % M
        d2 = d2_pref % M
        # ensure nonzero and distinct modulo M
        if d1 == 0:
            d1 = max(1, M // 5)
        if d2 == 0 or d2 == d1:
            d2 = max(2, (2 * M) // 5)
            if d2 == d1:
                d2 = (d1 + 1) % M or 1
        if d1 == d2:
            d2 = (d1 + 1) % M or 1
        return (d1, d2)

    @staticmethod
    def _default_depth_from_dim(n_qubits: int, M: int) -> int:
        # coverage-driven depth recommendation, capped for practicality
        n = n_qubits
        G_A_rows = 3 * n
        G_B_rows = 3 * (n // 2)
        G_C_rows = 3 * (n // 3)
        def ceil_div(a, b):
            return (a + b - 1) // b if b > 0 else 1
        L_A = ceil_div(M, max(1, G_A_rows))
        L_B = ceil_div(M, max(1, G_B_rows))
        L_C = ceil_div(M, max(1, G_C_rows))
        L = max(2, L_A, L_B, L_C)
        return int(min(L, 9))  # cap depth to avoid excessive cost by default

    def _row_indices(self, bank: str, g: int, l: int, M: int, s_layer: int,
                      s_bank: int, offset_bank: int, Delta12: Tuple[int, int]) -> Tuple[int, int, int]:
        base = (offset_bank + g * s_bank + l * s_layer) % M
        d1, d2 = Delta12
        r1 = base % M
        r2 = (base + d1) % M
        r3 = (base + d2) % M
        return (r1, r2, r3)

    # ---------------------- Scheduling helpers ----------------------
    def _rr_pairs(self, l: int) -> List[Tuple[int, int]]:
        # Disjoint pairs with cyclic shift by layer
        n = self.n_qubits
        pairs = []
        for k in range(n // 2):
            i = (2 * k + l) % n
            j = (2 * k + 1 + l) % n
            if i != j:
                pairs.append((i, j))
        return pairs

    def _triads(self, l: int) -> List[Tuple[int, int, int]]:
        # Disjoint triads with cyclic shift by layer
        n = self.n_qubits
        triads = []
        for k in range(n // 3):
            i = (3 * k + l) % n
            j = (3 * k + 1 + l) % n
            kq = (3 * k + 2 + l) % n
            # ensure distinct
            if len({i, j, kq}) == 3:
                triads.append((i, j, kq))
        return triads

    # ---------------------- Primitive decompositions ----------------------
    @staticmethod
    def _zz_exp(i: int, j: int, theta: float) -> None:
        # e^{-i theta Z_i Z_j} = CNOT(i->j); RZ_j(2 theta); CNOT(i->j)
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=2.0 * theta, wires=j)
        qml.CNOT(wires=[i, j])

    @staticmethod
    def _zzz_exp(i: int, j: int, k: int, eta: float) -> None:
        # e^{-i eta Z_i Z_j Z_k} via ladder onto k
        qml.CNOT(wires=[i, k])
        qml.CNOT(wires=[j, k])
        qml.RZ(phi=2.0 * eta, wires=k)
        qml.CNOT(wires=[j, k])
        qml.CNOT(wires=[i, k])

    @staticmethod
    def _apply_frame_X(qubits: List[int]) -> None:
        for q in qubits:
            qml.Hadamard(wires=q)

    @staticmethod
    def _unapply_frame_X(qubits: List[int]) -> None:
        for q in qubits:
            qml.Hadamard(wires=q)

    @staticmethod
    def _apply_frame_Y(qubits: List[int]) -> None:
        for q in qubits:
            qml.Hadamard(wires=q)
            qml.adjoint(qml.S)(wires=q)  # S† H

    @staticmethod
    def _unapply_frame_Y(qubits: List[int]) -> None:
        for q in qubits:
            qml.S(wires=q)
            qml.Hadamard(wires=q)  # (S† H)† = H S

    # ---------------------- Angle generators ----------------------
    def _scales(self) -> Tuple[float, float, float]:
        # small deterministic heterogeneity per bank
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
        # Apply two single-qubit rotations per qubit: RZ then RY
        for q in range(self.n_qubits):
            r1, r2, r3 = self._row_indices('A', g=q, l=l, M=M, s_layer=s_layer,
                                           s_bank=sA_stride, offset_bank=offA, Delta12=DeltaA)
            # balanced combinations in [-1, 1], normalized
            z_form = (x[r1] - x[r2] + x[r3]) / np.sqrt(3.0)
            y_form = (x[r1] + x[r2] - x[r3]) / np.sqrt(3.0)
            phi_z = sA * float(z_form)
            phi_y = sA * float(y_form)
            qml.RZ(phi=phi_z, wires=q)
            qml.RY(phi=phi_y, wires=q)

    def _pair_block(self, x: np.ndarray, i: int, j: int, g_idx: int, l: int,
                    M: int, s_layer: int, sB_stride: int, offB: int, DeltaB: Tuple[int, int], sB: float) -> None:
        # Three distinct rows per (i,j) gate
        r1, r2, r3 = self._row_indices('B', g=g_idx, l=l, M=M, s_layer=s_layer,
                                       s_bank=sB_stride, offset_bank=offB, Delta12=DeltaB)
        parity = (i + j + l) & 1
        # angles
        gamma_x = sB * float((x[r1] + ((-1.0) ** parity) * x[r2]) / np.sqrt(2.0))
        gamma_y = sB * float((x[r2] + ((-1.0) ** parity) * x[r1]) / np.sqrt(2.0))
        delta = sB * float(x[r3] - 0.5)  # center around 0
        # palindromic block: endpoints -> XX block -> flips -> YY block -> endpoints
        qml.RZ(phi=+delta, wires=i)
        qml.RZ(phi=-delta, wires=j)
        # conj to XX
        qml.Hadamard(wires=i)
        qml.Hadamard(wires=j)
        self._zz_exp(i=i, j=j, theta=gamma_x)
        qml.Hadamard(wires=i)
        qml.Hadamard(wires=j)
        # flips
        qml.RZ(phi=-delta, wires=i)
        qml.RZ(phi=+delta, wires=j)
        # conj to YY: S† H on each qubit
        qml.Hadamard(wires=i)
        qml.adjoint(qml.S)(wires=i)
        qml.Hadamard(wires=j)
        qml.adjoint(qml.S)(wires=j)
        self._zz_exp(i=i, j=j, theta=gamma_y)
        # deconjugate YY: H S
        qml.S(wires=i)
        qml.Hadamard(wires=i)
        qml.S(wires=j)
        qml.Hadamard(wires=j)
        # final endpoints
        qml.RZ(phi=+delta, wires=i)
        qml.RZ(phi=-delta, wires=j)

    def _triad_block(self, x: np.ndarray, i: int, j: int, k: int, g_idx: int, l: int,
                     M: int, s_layer: int, sC_stride: int, offC: int, DeltaC: Tuple[int, int], sC: float) -> None:
        r1, r2, r3 = self._row_indices('C', g=g_idx, l=l, M=M, s_layer=s_layer,
                                       s_bank=sC_stride, offset_bank=offC, Delta12=DeltaC)
        eta = sC * float((x[r1] + x[r2] + x[r3]) / np.sqrt(3.0))
        # frame selection
        if self.triad_frame == 'x':
            self._apply_frame_X([i, j, k])
            self._zzz_exp(i=i, j=j, k=k, eta=eta)
            self._unapply_frame_X([i, j, k])
        elif self.triad_frame == 'y':
            self._apply_frame_Y([i, j, k])
            self._zzz_exp(i=i, j=j, k=k, eta=eta)
            self._unapply_frame_Y([i, j, k])
        else:
            # mixed: alternate by (l + g_idx) parity
            if ((l + g_idx) & 1) == 0:
                self._apply_frame_X([i, j, k])
                self._zzz_exp(i=i, j=j, k=k, eta=eta)
                self._unapply_frame_X([i, j, k])
            else:
                self._apply_frame_Y([i, j, k])
                self._zzz_exp(i=i, j=j, k=k, eta=eta)
                self._unapply_frame_Y([i, j, k])

    # ---------------------- Main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the RR-PalXYRZ-TRI-Q95-v3 feature map.

        The input data is a sample of MNIST image data, PCA-compressed to M features in [0, 1].

        Args:
            x (np.ndarray): input data shape is (M,). M is typically 80.
        """
        # ensure 1D array
        x = np.asarray(x, dtype=float).reshape(-1)
        M = int(x.shape[0])
        # determine depth
        L = int(self.depth) if (self.depth is not None and self.depth > 0) else self._default_depth_from_dim(self.n_qubits, M)
        # strides and deltas adapted to M
        s_layer_pref = self.layer_stride_pref if self.layer_stride_pref is not None else 31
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

        # initial layer: H^{\otimes n}
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # macro-layers
        for l in range(L):
            # Singles bank A
            self._singles_stage(x=x, l=l, M=M, s_layer=s_layer,
                                sA_stride=sA_stride, offA=offA, DeltaA=DeltaA, sA=sA)

            # Pair palindromic bank B
            pairs = self._rr_pairs(l=l)
            for g_idx, (i, j) in enumerate(pairs):
                self._pair_block(x=x, i=i, j=j, g_idx=g_idx, l=l, M=M, s_layer=s_layer,
                                 sB_stride=sB_stride, offB=offB, DeltaB=DeltaB, sB=sB)

            # Triad bank C
            triads = self._triads(l=l)
            for g_idx, (i, j, k) in enumerate(triads):
                self._triad_block(x=x, i=i, j=j, k=k, g_idx=g_idx, l=l, M=M, s_layer=s_layer,
                                  sC_stride=sC_stride, offC=offC, DeltaC=DeltaC, sC=sC)
