import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Sequence


class OPS2HLatinPB3ALTMBv3FeatureMap(BaseFeatureMap):
    """OPS-2H-Latin-PB3-ALTMB-v3 feature map.

    Canonical logical two-head feature map with explicit layering (L), DCT-based
    deterministic linear forms, PB3 entangler cycles, and ancilla mixers built from
    real DCT-II vectors. Designed to be independent of the number of physical qubits.

    Args:
        n_qubits (int): number of device qubits (>=1). If >=2, last wire is ancilla.
        q_target (int, optional): logical width (number of logical qubits). Defaults to 40.
        layers (int, optional): explicit logical-layer count L. Defaults to 4.
        support_size (int, optional): f, number of coordinates used per linear form. Defaults to 3.
        delta_base (float, optional): base ancilla mixer scale. Defaults to np.pi/128.
        mixer_k_indices (Sequence[int] | None, optional): DCT indices for mixer basis. Defaults to [1,5,11,23].

    Notes:
        - No measurements are included.
        - Works for any n_qubits>=1. If n_qubits>=2, uses an ancilla on the last wire.
        - Angles are data-dependent and non-trainable.
    """

    def __init__(
        self,
        n_qubits: int,
        q_target: int = 40,
        layers: int = 4,
        support_size: int = 3,
        delta_base: float = float(np.pi / 128.0),
        mixer_k_indices: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.q_target: int = int(q_target)
        self.layers: int = int(layers)
        self.support_size: int = int(support_size)
        self.delta_base: float = float(delta_base)
        if mixer_k_indices is None:
            mixer_k_indices = [1, 5, 11, 23]
        # keep within [0..79] but k>=1 for DCT-II rows; sanitize
        self.mixer_k_indices: List[int] = [int(max(1, k % 80)) for k in mixer_k_indices]

        # fixed deterministic constants
        self._data_dim: int = 80
        self._support_step: int = 7  # difference-set step g
        self._data_perm_shift: int = 13  # permutation Π as rotation by 13 on coordinates
        self._eps_denom: float = 1e-9
        # micro-block scales (kept conservative to avoid phase wrapping)
        self._scale_rx: float = float(np.pi / 2 * 0.7)
        self._scale_rz: float = float(np.pi / 2 * 0.7)
        # entangler wire permutation shift for PB3 (on physical register)
        self._wire_rot: int = 1

    # -------------------------- helper construction utilities --------------------------
    def _dct_row(self, k: int) -> np.ndarray:
        """Return normalized real DCT-II row (length D=80), index k>=0.
        k==0 gives DC row; for this map we use k>=1.
        """
        D = self._data_dim
        j = np.arange(D, dtype=float)
        if k == 0:
            row = np.ones(D, dtype=float) * np.sqrt(1.0 / D)
        else:
            row = np.sqrt(2.0 / D) * np.cos(np.pi * (j + 0.5) * (float(k)) / D)
        # L2 normalize defensively
        nrm = float(np.linalg.norm(row))
        if nrm > 0:
            row = row / nrm
        return row

    def _permute_coords(self, vec: np.ndarray, shift: int) -> np.ndarray:
        """Apply cyclic rotation Π to coordinate axis (deterministic permutation)."""
        D = vec.shape[0]
        idx = (np.arange(D) - (shift % D)) % D
        return vec[idx]

    def _bank_vec(self, axis: str, head: int, row_id: int) -> np.ndarray:
        """Return bank vector v \in R^{80} for given axis in {"z","x"}, head in {0,1},
        and row_id selecting one of 40 rows per bank (modded).
        """
        rid = int(row_id) % 40
        if axis == "z":
            # Z-banks: DCT rows 1..40 for head 0, 41..80 for head 1
            k = 1 + rid if head == 0 else 41 + rid
            v = self._dct_row(k)
            return v
        elif axis == "x":
            # X-banks: permuted DCT rows with Π applied to coordinates
            k = 1 + rid if head == 0 else 41 + rid
            v = self._dct_row(k)
            v = self._permute_coords(v, self._data_perm_shift)
            return v
        else:
            raise ValueError("axis must be 'z' or 'x'")

    def _support_indices(self, seed: int, f: int) -> List[int]:
        """Deterministic cyclic-difference support of size f with step g (mod 80)."""
        D = self._data_dim
        start = int(seed) % D
        g = self._support_step
        return [int((start + m * g) % D) for m in range(f)]

    def _signed_linear_form(self, v: np.ndarray, x_tilde: np.ndarray, seed: int, f: int) -> float:
        """Compute normalized signed-subsampled dot: sum_{j in S} s_j v_j x_j / ||v_S||.
        Signs are balanced (+,-,+,...) deterministically over the ordered support.
        """
        S = self._support_indices(seed=seed, f=f)
        signs = np.array([1.0 if (m % 2 == 0) else -1.0 for m in range(f)], dtype=float)
        vS = v[S]
        xS = x_tilde[S]
        denom = float(np.linalg.norm(vS))
        if denom < self._eps_denom:
            denom = self._eps_denom
        val = float(np.dot(signs * vS, xS) / denom)
        return val

    def _ring_cnot(self, wire_order: List[int]) -> None:
        """Apply closed-ring CNOT entangler along the given wire order."""
        n = len(wire_order)
        if n <= 1:
            return
        for i in range(n):
            c = wire_order[i]
            t = wire_order[(i + 1) % n]
            qml.CNOT(wires=[c, t])

    def _pb3_entangler(self, reg_wires: List[int], pattern_idx: int) -> None:
        """PB3 entangler cycle via conjugation by simple permutations on the wire order."""
        n = len(reg_wires)
        if n <= 1:
            return
        if pattern_idx % 3 == 0:
            order = list(reg_wires)
        elif pattern_idx % 3 == 1:
            # bit-reversal surrogate: reversed order
            order = list(reversed(reg_wires))
        else:
            # rotation on wires (cyclic shift)
            s = self._wire_rot % n
            order = [reg_wires[(i + s) % n] for i in range(n)]
        self._ring_cnot(order)

    # ------------------------------- main circuit --------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the OPS-2H-Latin-PB3-ALTMB-v3 feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        # 1) preprocess input
        if x is None:
            raise ValueError("x must be provided")
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != self._data_dim:
            raise ValueError(f"x must have shape ({self._data_dim},)")
        x_tilde = x - 0.5

        # 2) wire layout
        wires_all = list(range(self.n_qubits))
        if len(wires_all) >= 2:
            ancilla = wires_all[-1]
            reg_wires = wires_all[:-1]
        else:
            ancilla = None
            reg_wires = wires_all
        n_phys = len(reg_wires)
        if n_phys < 1 and ancilla is None:
            return  # nothing to do

        # 3) initial layer: H on register and ancilla
        for w in reg_wires:
            qml.H(wires=w)
        if ancilla is not None:
            qml.H(wires=ancilla)

        # local utilities bound to this call (capture x_tilde)
        def angle(axis: str, head: int, seed: int) -> float:
            v = self._bank_vec(axis=axis, head=head, row_id=seed)
            return self._signed_linear_form(v=v, x_tilde=x_tilde, seed=seed, f=self.support_size)

        def head_block(pass_index: int, head_id: int) -> None:
            # two micro-patterns alternate per layer
            for ell in range(self.layers):
                layer_scale = 1.0 + 0.02 * float(ell + 1)
                pattern = "XZX" if (ell % 2 == 0) else "ZXZ"
                # three distinct seeds per logical index to avoid repetition
                for q in range(self.q_target):
                    wire = reg_wires[q % max(1, n_phys)]
                    base_seed = pass_index * (self.q_target * 3 * self.layers) + ell * (self.q_target * 3) + q * 3
                    # seeds for three micro-rotations
                    s1 = base_seed + 0
                    s2 = base_seed + 1
                    s3 = base_seed + 2
                    if pattern == "XZX":
                        th1 = self._scale_rx * layer_scale * angle(axis="x", head=head_id, seed=s1)
                        th2 = self._scale_rz * layer_scale * angle(axis="z", head=head_id, seed=s2)
                        th3 = self._scale_rx * layer_scale * angle(axis="x", head=head_id, seed=s3)
                        qml.RX(phi=float(th1), wires=wire)
                        qml.RZ(phi=float(th2), wires=wire)
                        qml.RX(phi=float(th3), wires=wire)
                    else:  # ZXZ
                        th1 = self._scale_rz * layer_scale * angle(axis="z", head=head_id, seed=s1)
                        th2 = self._scale_rx * layer_scale * angle(axis="x", head=head_id, seed=s2)
                        th3 = self._scale_rz * layer_scale * angle(axis="z", head=head_id, seed=s3)
                        qml.RZ(phi=float(th1), wires=wire)
                        qml.RX(phi=float(th2), wires=wire)
                        qml.RZ(phi=float(th3), wires=wire)
                # PB3 entangler cycle for this layer
                self._pb3_entangler(reg_wires=reg_wires, pattern_idx=ell % 3)

        # 4) first controlled head pass
        if ancilla is not None:
            qml.ctrl(head_block, control=[ancilla], control_values=[0])(0, 0)
            qml.ctrl(head_block, control=[ancilla], control_values=[1])(0, 1)
        else:
            # fallback: apply both heads sequentially without control when no ancilla
            head_block(0, 0)
            head_block(0, 1)

        # 5) ancilla mixers between head passes
        if ancilla is not None:
            for ell in range(self.layers):
                for k in self.mixer_k_indices:
                    w = self._dct_row(int(k))
                    dot = float(np.dot(w, x_tilde))
                    phi = self.delta_base * (1.0 + 0.02 * float(ell + 1)) * dot
                    qml.H(wires=ancilla)
                    qml.RZ(phi=float(phi), wires=ancilla)
                    qml.H(wires=ancilla)

        # 6) second controlled head pass
        if ancilla is not None:
            qml.ctrl(head_block, control=[ancilla], control_values=[0])(1, 0)
            qml.ctrl(head_block, control=[ancilla], control_values=[1])(1, 1)
        else:
            head_block(1, 0)
            head_block(1, 1)

        # end of feature map (no measurements)