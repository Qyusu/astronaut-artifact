import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml
import math


class XORTriadHDCTEC3FeatureMap(BaseFeatureMap):
    """XOR-Triad H/DCT + EC3 Dyadics feature map (device-agnostic, dynamic qubit count).

    Design summary:
    - Linear-only encoding via Z/X/Y triads per qubit and layer (angles are linear in input).
    - Deterministic, orthonormal pre-lift using DCT-II + bit-reversal + fixed Givens rotations.
    - Latin-stride scheduling to uniformly cover the 80 feature directions across qubits/layers.
    - Three-color (EC3) dyadic entanglers per layer with small, fixed angles.
    - Optional sparse micro-bus (controlled-phase) with small angle for long-range coupling.

    Args:
        n_qubits (int): number of qubits
        depth (Optional[int]): number of encoding/entangling layers; default ceil(80/(3*n_qubits))
        encoder_scale (float): global scale for input-to-angle mapping
        ec3_angle (float): base angle for EC3 IsingZZ entanglers
        bus_angle (Optional[float]): angle for sparse micro-bus controlled phase; if None -> 0.5*ec3_angle
        use_bus (bool): enable/disable micro-bus
        stride (int): Latin-stride step, must be coprime with 80 (default 79)
        axis_order (str): encode order per slot, any permutation of 'ZXY' (default 'ZXY')
        seed (int): deterministic seed to fix permutations/ordering

    Notes:
        - Input x is expected to be shape (80,) with values in [0, 1]. Internally centered to [-0.5, 0.5].
        - No measurements are applied here; BaseFeatureMap handles device/QNode context.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        encoder_scale: float = math.pi,
        ec3_angle: float = 0.16,
        bus_angle: Optional[float] = None,
        use_bus: bool = True,
        stride: int = 79,
        axis_order: str = "ZXY",
        seed: int = 2025,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        # derived defaults
        if depth is None:
            # First-pass coverage: ceil(80/(3*n)) ensures ~one coverage of all 80 feature directions
            depth = int(math.ceil(self.n_features / max(1, 3 * n_qubits)))
        self.depth: int = max(1, depth)
        self.encoder_scale: float = float(encoder_scale)
        self.ec3_angle: float = float(ec3_angle)
        self.use_bus: bool = bool(use_bus)
        self.bus_angle: float = float(0.5 * ec3_angle if bus_angle is None else bus_angle)
        self.stride: int = int(stride)
        self.axis_order: str = axis_order
        self.seed: int = int(seed)

        # fixed axis weights (slightly decaying to limit over-rotation while preserving linearity)
        self._axis_weights = {
            "Z": 1.00,
            "X": 0.85,
            "Y": 0.70,
        }
        # per-layer amplitude attenuation to mitigate kernel drift
        self._layer_gain = np.array([1.0 / math.sqrt(l + 1) for l in range(self.depth)], dtype=float)

        # validate stride coprimality with 80
        if math.gcd(self.stride, self.n_features) != 1:
            # pick nearest odd < 80 that is coprime with 80
            self.stride = 79

        # deterministic permutation via bit-reversal on 7 bits (mod 80)
        self._perm80: np.ndarray = self._bitrev_perm(self.n_features, bits=7)
        # precompute schedule indices mapping (layer, qubit, axis) -> feature index
        self._schedule: np.ndarray = self._build_schedule()
        # precompute EC3 color matchings for entanglers
        self._ec3_edges: List[List[Tuple[int, int]]] = self._build_ec3_edges(self.n_qubits)

    # ---------- public API ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare lifted features (deterministic linear transform)
        x80 = self._prepare_input(x)
        c = self._lift_features(x80)  # length 80

        # optional: fixed mixers Q_ell per layer (device-agnostic, input-independent)
        # small layer-dependent rotations to create a stable baseline K_ref
        for w in range(self.n_qubits):
            qml.RY(phi=0.15 * self._layer_gain[0], wires=w)

        # encoding layers with XOR-triad schedule and EC3 dyadics
        for ell in range(self.depth):
            gain = float(self._layer_gain[ell])
            # per-qubit triads
            for q in range(self.n_qubits):
                # order: axis_order (default Z, then X, then Y)
                for a_idx, a in enumerate(self.axis_order):
                    fidx = int(self._schedule[ell, q, a_idx])
                    val = c[fidx]
                    ang = self.encoder_scale * gain * self._axis_weights[a] * float(val)
                    if a == "Z":
                        qml.RZ(phi=ang, wires=q)
                    elif a == "X":
                        qml.RX(phi=ang, wires=q)
                    else:  # "Y"
                        qml.RY(phi=ang, wires=q)

            # three-color EC3 entanglers with small fixed angle per color
            theta_l = self.ec3_angle * gain
            if theta_l != 0.0:
                for color_edges in self._ec3_edges:
                    for (i, j) in color_edges:
                        qml.IsingZZ(phi=theta_l, wires=[i, j])

            # sparse GHZ-like micro-bus via controlled phases across spaced pairs
            if self.use_bus and (self.bus_angle != 0.0):
                phi_bus = self.bus_angle * gain
                skip = 3 if self.n_qubits >= 6 else 2
                span = self.n_qubits // 2 if self.n_qubits > 2 else 1
                for i in range(0, self.n_qubits, max(1, skip)):
                    j = (i + span) % self.n_qubits
                    if i != j:
                        qml.ControlledPhaseShift(phi=phi_bus, wires=[i, j])

    # ---------- helpers ----------
    def _prepare_input(self, x: np.ndarray) -> np.ndarray:
        """Ensure (80,) shape and center to [-0.5, 0.5]."""
        v = np.asarray(x, dtype=float).reshape(-1)
        if v.size < self.n_features:
            pad = np.zeros(self.n_features - v.size, dtype=float)
            v = np.concatenate([v, pad], axis=0)
        elif v.size > self.n_features:
            v = v[: self.n_features]
        # center from [0,1] -> [-0.5, 0.5]
        v = v - 0.5
        return v

    def _lift_features(self, x: np.ndarray) -> np.ndarray:
        """Deterministic, orthonormal lift: DCT-II -> bit-reversal -> fixed Givens cascade.
        All steps are linear; returning c in R^{80}.
        """
        # DCT-II (orthonormal)
        y = self._dct2_ortho(x)
        # bit-reversal permutation
        y = y[self._perm80]
        # fixed Givens rotations sequence (deterministic angles)
        y = self._givens_mix(y)
        return y

    def _dct2_ortho(self, v: np.ndarray) -> np.ndarray:
        n = v.shape[0]
        k = np.arange(n, dtype=float)
        j = np.arange(n, dtype=float)
        # cos(pi*(j+0.5)*k/n) for all (k,j)
        # compute via outer product
        angles = (np.pi / n) * np.outer(k, (j + 0.5))
        C = np.cos(angles)
        y = C @ v
        y[0] *= math.sqrt(1.0 / n)
        if n > 1:
            y[1:] *= math.sqrt(2.0 / n)
        return y

    def _bitrev_perm(self, m: int, bits: int = 7) -> np.ndarray:
        """Bit-reversal permutation truncated to first m indices from range(2^bits)."""
        def bitrev(i: int, b: int) -> int:
            r = 0
            for _ in range(b):
                r = (r << 1) | (i & 1)
                i >>= 1
            return r

        seq = []
        for i in range(1 << bits):
            j = bitrev(i, bits)
            if j < m:
                seq.append(j)
                if len(seq) == m:
                    break
        # ensure it is a permutation of 0..m-1
        if len(seq) < m:
            # fallback to identity if needed (should not happen with bits=7, m=80)
            seq = list(range(m))
        return np.array(seq, dtype=int)

    def _givens_mix(self, y: np.ndarray) -> np.ndarray:
        """Apply a deterministic cascade of Givens rotations to y (orthonormal linear transform)."""
        n = y.shape[0]
        out = y.astype(float).copy()
        # pair function: j = (7*k + 13) % n; angle phi_k = 2*pi*(k+1)/128
        for k in range(n):
            i = k
            j = (7 * k + 13) % n
            if i == j:
                continue
            phi = 2.0 * math.pi * float(k + 1) / 128.0
            c = math.cos(phi)
            s = math.sin(phi)
            yi, yj = out[i], out[j]
            out[i] = c * yi + s * yj
            out[j] = -s * yi + c * yj
        return out

    def _build_schedule(self) -> np.ndarray:
        """Latin-stride schedule mapping (layer, qubit, axis) -> feature index in [0, 80)."""
        L = self.depth
        n = self.n_qubits
        U = np.arange(self.n_features, dtype=int)[self._perm80]
        # fixed co-prime stride
        s0 = self.stride

        # axis-dependent base constants (co-prime blends)
        base_A = {"Z": 17, "X": 37, "Y": 61}
        B = 31
        C = 43

        sched = np.zeros((L, n, 3), dtype=int)
        for ell in range(L):
            for q in range(n):
                for a_idx, a in enumerate(self.axis_order):
                    base = (base_A[a] + B * q + C * ell) % self.n_features
                    # slot rank t across this layer
                    t = (3 * q + a_idx)
                    idx = U[(base + (t * s0) % self.n_features) % self.n_features]
                    sched[ell, q, a_idx] = int(idx)
        return sched

    def _build_ec3_edges(self, n: int) -> List[List[Tuple[int, int]]]:
        """Three disjoint matchings (approximate) for EC3 dyadics on a ring.
        Greedy construction using deltas {1,2,3} per color; within a color, pairs are disjoint.
        """
        colors: List[List[Tuple[int, int]]] = []
        deltas = [1, 2, 3]
        for d in deltas:
            used = set()
            col: List[Tuple[int, int]] = []
            for i in range(n):
                if i in used:
                    continue
                j = (i + d) % n
                if j in used or i == j:
                    continue
                col.append((i, j))
                used.add(i)
                used.add(j)
            colors.append(col)
        return colors
