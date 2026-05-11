import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple


class STEPGRACEFeatureMap(BaseFeatureMap):
    """STEP-GRACE feature map (routing-aware, staged twirl + asymmetric echo, Pauli control).

    - Angles are strictly linear functions of the input x.
    - Routing-aware via block-preserving remaps realized as logical index permutations (no SWAPs inserted).
    - Pauli-weight control via distance-scaled ZZ couplings and parity gadgets.

    Args:
        n_qubits (int): number of qubits.
        depth (int, optional): number of micro layers. Defaults to 4.
        slope (float, optional): linear layer multiplier slope in m_l = 1 + slope*l. Defaults to 0.2.
        block_size (int, optional): block size for block-preserving logical remaps. Defaults to 8.
        R_macro (int, optional): remap period in layers. Defaults to 4.
        include_local_ent (bool, optional): include nearest-neighbor ring entanglement. Defaults to True.
        include_long_ent (bool, optional): include long-range ZZ couplings. Defaults to True.
        long_steps (Tuple[int, ...], optional): chord distances for long-range couplings. Defaults to (2, 4).
        alpha2 (float, optional): scale factor for step=2 ZZ couplings. Defaults to 0.7.
        alpha4 (float, optional): scale factor for step=4 ZZ couplings. Defaults to 0.5.
        k_parity (int, optional): parity gadget size (local Z...Z PauliRot). Defaults to 3.
        inverse_echo_M (int, optional): every M layers apply inverse of longest-range couplers only. Defaults to 2.
        twirl (bool, optional): apply staged Clifford twirl around entanglers. Defaults to True.
        autocalibrate_on_first_sample (bool, optional): calibrate angle scales from first sample. Defaults to True.
        tau_target (float, optional): target std (radians) for calibrated angles. Defaults to 0.7.
        theta_min (float, optional): min angle scale during calibration. Defaults to 0.2*np.pi.
        theta_max (float, optional): max angle scale during calibration. Defaults to 0.9*np.pi.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        slope: float = 0.2,
        block_size: int = 8,
        R_macro: int = 4,
        include_local_ent: bool = True,
        include_long_ent: bool = True,
        long_steps: Tuple[int, ...] = (2, 4),
        alpha2: float = 0.7,
        alpha4: float = 0.5,
        k_parity: int = 3,
        inverse_echo_M: int = 2,
        twirl: bool = True,
        autocalibrate_on_first_sample: bool = True,
        tau_target: float = 0.7,
        theta_min: float = 0.2 * np.pi,
        theta_max: float = 0.9 * np.pi,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.slope: float = float(slope)
        self.block_size: int = int(block_size) if block_size > 0 else max(1, n_qubits)
        self.R_macro: int = max(1, int(R_macro))
        self.include_local_ent: bool = bool(include_local_ent)
        self.include_long_ent: bool = bool(include_long_ent)
        self.long_steps: Tuple[int, ...] = tuple(sorted(set(int(s) for s in long_steps if int(s) > 0)))
        self.alpha2: float = float(alpha2)
        self.alpha4: float = float(alpha4)
        self.k_parity: int = max(2, int(k_parity))
        self.inverse_echo_M: int = max(1, int(inverse_echo_M))
        self.twirl: bool = bool(twirl)
        self.autocalibrate_on_first_sample: bool = bool(autocalibrate_on_first_sample)
        self.tau_target: float = float(tau_target)
        self.theta_min: float = float(theta_min)
        self.theta_max: float = float(theta_max)

        # deterministic macro shift sequence (coprime strides)
        self._macro_shifts: Tuple[int, ...] = (1, 3, 7, 11)

        # internal state
        self._A_rows: Optional[np.ndarray] = None  # (R, d)
        self._d_features: Optional[int] = None
        self._theta_x: Optional[float] = None
        self._theta_z: Optional[float] = None
        self._theta_parity: Optional[float] = None
        self._calibrated: bool = False

        # row index mapping params
        self._phi_x: int = 7
        self._phi_z: int = 11
        self._psi: int = 5
        self._kappa_x: int = 0
        self._kappa_z: int = 2

    # ----------------------------- helpers: row bank -----------------------------
    @staticmethod
    def _l1_normalize(row: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        s = float(np.sum(np.abs(row)))
        return row if s < eps else row / s

    @staticmethod
    def _kernel_row(d: int, offsets: List[int], weights: List[float], shift: int) -> np.ndarray:
        r = np.zeros(d, dtype=float)
        for off, w in zip(offsets, weights):
            r[(shift + off) % d] += w
        return r

    @staticmethod
    def _dct_rows(d: int, K: int = 4) -> np.ndarray:
        # First K low-frequency DCT-II rows
        j = np.arange(d, dtype=float)
        rows = []
        for k in range(min(K, d)):
            r = np.cos(np.pi / d * (j + 0.5) * k)
            rows.append(STEPGRACEFeatureMap._l1_normalize(r))
        return np.stack(rows, axis=0) if rows else np.zeros((0, d))

    def _build_row_bank(self, d: int) -> np.ndarray:
        # Multi-scale contrast rows + amplitude + few DCT anchors
        rows: List[np.ndarray] = []
        rows.append(self._l1_normalize(np.ones(d, dtype=float)))  # amplitude
        scales = [1, 2, 4]
        for s in scales:
            for shift in range(d):
                # first derivative [+1, -1]
                rD = self._kernel_row(d, [0, s % d], [1.0, -1.0], shift)
                rows.append(self._l1_normalize(rD))
                # second derivative [1, -2, 1]
                rL = self._kernel_row(d, [0, s % d, (2 * s) % d], [1.0, -2.0, 1.0], shift)
                rows.append(self._l1_normalize(rL))
        rows.append(self._l1_normalize(np.arange(d, dtype=float) - (d - 1) / 2.0))  # linear ramp
        A = np.stack(rows, axis=0)
        A = np.concatenate([A, self._dct_rows(d, K=min(6, d))], axis=0)
        return A

    def _ensure_row_bank(self, x: np.ndarray) -> None:
        d = int(x.shape[0])
        if self._A_rows is not None and self._d_features == d:
            return
        A = self._build_row_bank(d)
        # final L1 normalization safety
        A = np.stack([self._l1_normalize(r) for r in A], axis=0)
        self._A_rows = A
        self._d_features = d
        self._calibrated = False

    def _layer_multiplier(self, l: int) -> float:
        return float(1.0 + self.slope * l)

    def _row_index(self, R: int, l: int, q: int, phi: int, kappa: int) -> int:
        return int((phi * (l + 1) + self._psi * q + kappa) % max(R, 1))

    def _alpha_for_step(self, step: int) -> float:
        if step == 1:
            return 1.0
        if step == 2:
            return self.alpha2
        if step == 4:
            return self.alpha4
        # gentle decay for other steps
        return float(1.0 / (1.0 + 0.3 * step))

    def _calibrate_if_needed(self, x: np.ndarray) -> None:
        if self._calibrated or not self.autocalibrate_on_first_sample:
            return
        if self._A_rows is None:
            return
        # empirical std over projections on first sample's bank
        p = self._A_rows @ x
        sigma = float(np.std(p))
        m_bar = float(np.mean([self._layer_multiplier(l) for l in range(self.depth)]))
        base = self.tau_target / max(m_bar * sigma, 1e-12)
        base = float(np.clip(base, self.theta_min, self.theta_max))
        self._theta_x = base
        self._theta_z = base
        self._theta_parity = 0.5 * base
        self._calibrated = True

    # ----------------------------- helpers: routing map -----------------------------
    def _initial_wire_map(self) -> List[int]:
        return list(range(self.n_qubits))

    def _block_partition(self, n: int) -> List[int]:
        k = max(1, min(self.block_size, n))
        B = n // k
        r = n - B * k
        sizes = [k] * B
        if r > 0:
            sizes.append(r)
        return sizes if sizes else [n]

    def _apply_block_shift(self, wire_map: List[int], shift_blocks: int) -> List[int]:
        # Rotate blocks by shift_blocks (cyclic)
        sizes = self._block_partition(len(wire_map))
        blocks = []
        idx = 0
        for sz in sizes:
            blocks.append(wire_map[idx : idx + sz])
            idx += sz
        B = len(blocks)
        if B <= 1:
            return wire_map
        s = shift_blocks % B
        if s == 0:
            return wire_map
        rotated = blocks[-s:] + blocks[:-s]
        # flatten
        new_map: List[int] = []
        for b in rotated:
            new_map.extend(b)
        return new_map

    # ----------------------------- main circuit -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for STEP-GRACE feature map.

        Args:
            x (np.ndarray): input data shape is (d,), typically 80-D in [0,1].
        """
        self._ensure_row_bank(x)
        self._calibrate_if_needed(x)
        assert self._A_rows is not None
        A = self._A_rows
        R, _ = A.shape
        n = self.n_qubits

        # defaults if calibration disabled
        if self._theta_x is None:
            self._theta_x = float(np.clip(0.7, self.theta_min, self.theta_max))
        if self._theta_z is None:
            self._theta_z = float(np.clip(0.7, self.theta_min, self.theta_max))
        if self._theta_parity is None:
            self._theta_parity = 0.5 * self._theta_z

        # start in Hadamard superposition
        for w in range(n):
            qml.H(wires=w)

        wire_map = self._initial_wire_map()

        for l in range(self.depth):
            # block-preserving remap at macro boundaries (logical index permutation only)
            if l > 0 and (l % self.R_macro) == 0:
                macro_idx = l // self.R_macro
                stride = self._macro_shifts[macro_idx % len(self._macro_shifts)]
                wire_map = self._apply_block_shift(wire_map, shift_blocks=stride)

            m_l = self._layer_multiplier(l)

            # staged pre-twirl (deterministic)
            if self.twirl and (l % 2 == 0):
                for qi in range(n):
                    w = wire_map[qi]
                    if (qi % 2) == 0:
                        qml.H(wires=w)
                    else:
                        qml.S(wires=w)

            # single-qubit linear embeddings
            for qi in range(n):
                w = wire_map[qi]
                # RX channel
                r_idx_x = self._row_index(R=R, l=l, q=qi, phi=self._phi_x, kappa=self._kappa_x)
                ang_x = m_l * self._theta_x * float(np.dot(A[r_idx_x], x))
                qml.RX(phi=ang_x, wires=w)
                # RZ channel
                r_idx_z = self._row_index(R=R, l=l, q=qi, phi=self._phi_z, kappa=self._kappa_z)
                ang_z = m_l * self._theta_z * float(np.dot(A[r_idx_z], x))
                qml.RZ(phi=ang_z, wires=w)

            # parity gadgets (local Z...Z rotations)
            if self.k_parity <= n:
                for start in range(0, n - self.k_parity + 1, self.k_parity):
                    wires_block = [wire_map[start + t] for t in range(self.k_parity)]
                    # one linear angle per gadget
                    r_idx_p = self._row_index(R=R, l=l, q=start, phi=13, kappa=1)
                    ang_p = m_l * self._theta_parity * float(np.dot(A[r_idx_p], x))
                    qml.PauliRot(theta=ang_p, pauli_word="Z" * self.k_parity, wires=wires_block)

            # entanglement: local ring
            if self.include_local_ent and n > 1:
                for i in range(n):
                    a = wire_map[i]
                    b = wire_map[(i + 1) % n]
                    qml.CZ(wires=[a, b])

            # entanglement: long-range ZZ with distance-dependent scaling
            if self.include_long_ent and len(self.long_steps) > 0 and n > 2:
                used = set()
                for step in self.long_steps:
                    alpha = self._alpha_for_step(step)
                    for i in range(n):
                        j = (i + step) % n
                        a, b = wire_map[i], wire_map[j]
                        pair = (min(a, b), max(a, b))
                        if a == b or pair in used:
                            continue
                        used.add(pair)
                        r_idx_pair = self._row_index(R=R, l=l, q=i, phi=17 + step, kappa=step % 5)
                        ang_pair = m_l * self._theta_z * alpha * float(np.dot(A[r_idx_pair], x))
                        qml.PauliRot(theta=ang_pair, pauli_word="ZZ", wires=[a, b])

                # asymmetric echo: cancel only the longest step every M layers
                if (l + 1) % self.inverse_echo_M == 0 and len(self.long_steps) > 0:
                    max_step = max(self.long_steps)
                    alpha = self._alpha_for_step(max_step)
                    for i in range(n):
                        j = (i + max_step) % n
                        a, b = wire_map[i], wire_map[j]
                        if a == b:
                            continue
                        r_idx_e = self._row_index(R=R, l=l, q=i, phi=23 + max_step, kappa=(max_step + 1) % 7)
                        ang_e = -m_l * self._theta_z * alpha * float(np.dot(A[r_idx_e], x))
                        qml.PauliRot(theta=ang_e, pauli_word="ZZ", wires=[a, b])

            # staged post-twirl (partial undo for asymmetry)
            if self.twirl and (l % 2 == 0):
                for qi in range(n):
                    w = wire_map[qi]
                    if (qi % 2) == 0:
                        # partial undo: only S^\u2020, keep H uncomputed to break symmetry
                        qml.adjoint(qml.S)(wires=w)
                    else:
                        # leave S in place (asymmetry)
                        pass
