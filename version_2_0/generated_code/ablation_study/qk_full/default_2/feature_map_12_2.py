import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class OPS2HHLCDualPhaseNonCommAncillaPB3ZXZv2FeatureMap(BaseFeatureMap):
    """OPS-2H-HLC-DualPhase-NonCommAncilla-PB3-ZXZ-v2 feature map.

    Two-head logical encoder with ZXZ micro-blocks, PB3 entanglers, and a dual-phase
    non-commuting ancilla mixer M_A(x)=H RZ(α(x)) RX(γ) RZ(β(x)) H. Linear, non-trainable angles.

    Defaults are chosen for strong expressivity on noiseless simulators.

    Args:
        n_qubits (int): number of device qubits. If >=2, last qubit is ancilla.
        layers (Optional[int]): logical depth L per pass. If None, set to ceil(80/Q).
        support_size_sparse (int): sparse support size f for non-global layers. Default 4.
        global_damping (float): damping on global-slot angles (0<λ≤1). Default 0.85.
        anc_gamma (float): fixed ancilla RX angle γ. Default π/4.
        anc_alpha_scale (float): scale for α(x). Default π/128.
        anc_beta_scale (float): scale for β(x). Default π/128.
        enable_ancilla_cx (bool): add deterministic ancilla→data CNOTs inside mixer. Default False.
        r_rand (int): number of deterministic ±1 random bank rows per head and axis. Default 2.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        support_size_sparse: int = 4,
        global_damping: float = 0.85,
        anc_gamma: float = float(np.pi / 4.0),
        anc_alpha_scale: float = float(np.pi / 128.0),
        anc_beta_scale: float = float(np.pi / 128.0),
        enable_ancilla_cx: bool = False,
        r_rand: int = 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self._D: int = 80

        # register size Q (logical work wires)
        self._reg_wires: List[int] = list(range(max(0, n_qubits - 1))) if n_qubits >= 2 else list(range(n_qubits))
        self._anc_wire: Optional[int] = (n_qubits - 1) if n_qubits >= 2 else None
        self._Q: int = len(self._reg_wires)

        # depth L
        if layers is None:
            self.layers: int = int(np.ceil(self._D / max(1, self._Q)))
        else:
            self.layers: int = int(layers)

        # hyperparameters
        self.support_size_sparse: int = int(support_size_sparse)
        self.global_damping: float = float(global_damping)
        self.anc_gamma: float = float(anc_gamma)
        self.anc_alpha_scale: float = float(anc_alpha_scale)
        self.anc_beta_scale: float = float(anc_beta_scale)
        self.enable_ancilla_cx: bool = bool(enable_ancilla_cx)
        self.r_rand: int = int(r_rand)

        # fixed constants
        self._eps: float = 1e-9
        self._g_step: int = 7  # cyclic-difference support step
        self._scale_rx: float = float(np.pi * 0.6)
        self._scale_rz: float = float(np.pi * 0.6)

    # ------------------------ helpers ------------------------
    def _dct_row(self, k: int) -> np.ndarray:
        D = self._D
        j = np.arange(D, dtype=float)
        if k <= 0:
            row = np.ones(D, dtype=float) * np.sqrt(1.0 / D)
        else:
            row = np.sqrt(2.0 / D) * np.cos(np.pi * (j + 0.5) * (float(k)) / D)
        nrm = float(np.linalg.norm(row))
        return row / (nrm if nrm > 0 else 1.0)

    def _rand_pm1_row(self, seed: int) -> np.ndarray:
        rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
        v = rng.choice([-1.0, 1.0], size=self._D).astype(float)
        return v / float(np.linalg.norm(v))

    def _bank_vectors(self, axis: str, head: int) -> List[np.ndarray]:
        # 2 deterministic low-frequency DCT rows + r_rand ±1 rows (deterministic)
        if axis not in {"z", "x"}:
            raise ValueError("axis must be 'z' or 'x'")
        if head not in {0, 1}:
            raise ValueError("head must be 0 or 1")
        if axis == "z":
            dct_ks = [1, 2] if head == 0 else [3, 4]
        else:  # axis == "x"
            dct_ks = [5, 6] if head == 0 else [7, 8]
        vecs = [self._dct_row(k) for k in dct_ks]
        base = 13741 + 251 * (0 if axis == "z" else 1) + 101 * head
        for r in range(self.r_rand):
            vecs.append(self._rand_pm1_row(seed=base + 17 * r))
        return vecs

    def _support_indices(self, start: int, f: int) -> np.ndarray:
        D = self._D
        return np.array([((start + m * self._g_step) % D) for m in range(f)], dtype=int)

    def _linear_form_sparse(self, v: np.ndarray, x_tilde: np.ndarray, start: int, f: int) -> float:
        idx = self._support_indices(start=start, f=f)
        signs = np.where((np.arange(f) % 2) == 0, 1.0, -1.0)
        contrib = float(np.dot(signs * v[idx], x_tilde[idx]))
        return contrib / np.sqrt(float(f))

    def _linear_form_global(self, v_mix: np.ndarray, x_tilde: np.ndarray) -> float:
        # balanced alternating signs to reduce concentration
        signs = np.where((np.arange(self._D) % 2) == 0, 1.0, -1.0)
        val = float(np.dot(signs * v_mix, x_tilde))
        return val / np.sqrt(float(self._D))

    def _global_mix_vec(self, axis: str, head: int) -> np.ndarray:
        vecs = self._bank_vectors(axis=axis, head=head)
        # fixed convex-like mix; emphasizes first two (DCT), small weight on ±1 rows
        coeffs = np.array([0.5, 0.3] + [0.1 for _ in range(max(0, len(vecs) - 2))], dtype=float)
        coeffs = coeffs / (np.linalg.norm(coeffs) + self._eps)
        v = np.zeros(self._D, dtype=float)
        for c, u in zip(coeffs, vecs):
            v += float(c) * u
        nrm = float(np.linalg.norm(v))
        return v / (nrm if nrm > 0 else 1.0)

    def _pb3_entangler(self, wires: List[int], layer_idx: int) -> None:
        n = len(wires)
        if n <= 1:
            return
        # permutation: 0 identity, 1 reverse, 2 rotate by 1
        mode = layer_idx % 3
        if mode == 0:
            order = list(wires)
            step = 1
        elif mode == 1:
            order = list(reversed(wires))
            step = 2 if n > 2 else 1
        else:
            order = [wires[(i + 1) % n] for i in range(n)]
            step = 3 if n > 3 else 1
        # ring with step
        for i in range(n):
            c = order[i]
            t = order[(i + step) % n]
            if c != t:
                qml.CNOT(wires=[c, t])

    def _ancilla_mixer(self, x_tilde: np.ndarray) -> None:
        if self._anc_wire is None:
            return
        # α, β from two orthogonal DCT rows; L1 normalization
        w1 = self._dct_row(1)
        w2 = self._dct_row(5)
        l1_1 = float(np.sum(np.abs(w1))) + self._eps
        l1_2 = float(np.sum(np.abs(w2))) + self._eps
        alpha = self.anc_alpha_scale * float(np.dot(w1, x_tilde)) / l1_1
        beta = self.anc_beta_scale * float(np.dot(w2, x_tilde)) / l1_2
        qml.H(wires=self._anc_wire)
        qml.RZ(phi=float(alpha), wires=self._anc_wire)
        qml.RX(phi=float(self.anc_gamma), wires=self._anc_wire)
        if self.enable_ancilla_cx and self._Q >= 2:
            q1 = self._reg_wires[self._Q // 4]
            q2 = self._reg_wires[(3 * self._Q) // 4]
            if q1 != self._anc_wire:
                qml.CNOT(wires=[self._anc_wire, q1])
            if q2 != self._anc_wire and q2 != q1:
                qml.CNOT(wires=[self._anc_wire, q2])
        qml.RZ(phi=float(beta), wires=self._anc_wire)
        qml.H(wires=self._anc_wire)

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        if x is None:
            raise ValueError("x must be provided")
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != self._D:
            raise ValueError(f"x must have shape ({self._D},)")
        x_tilde = x - 0.5

        reg_wires = self._reg_wires
        anc = self._anc_wire
        Q = self._Q
        L = self.layers

        # init superposition
        for w in reg_wires:
            qml.H(wires=w)
        if anc is not None:
            qml.H(wires=anc)

        # prepare banks per axis/head
        banks = {
            ("z", 0): self._bank_vectors(axis="z", head=0),
            ("z", 1): self._bank_vectors(axis="z", head=1),
            ("x", 0): self._bank_vectors(axis="x", head=0),
            ("x", 1): self._bank_vectors(axis="x", head=1),
        }
        bank_sizes = {k: len(v) for k, v in banks.items()}

        def zxz_layer(pass_id: int, head_id: int) -> None:
            if Q == 0:
                return
            global_layer = L // 2
            for ell in range(L):
                is_global = (ell == global_layer)
                for qi in range(Q):
                    w = reg_wires[qi]
                    # select bank vectors (different seeds per angle)
                    vz1 = banks[("z", head_id)][(qi + ell) % bank_sizes[("z", head_id)]]
                    vx = banks[("x", head_id)][(qi + 2 * ell + 1) % bank_sizes[("x", head_id)]]
                    vz2 = banks[("z", head_id)][(qi + 3 * ell + 5) % bank_sizes[("z", head_id)]]

                    if is_global:
                        vg_z = self._global_mix_vec(axis="z", head=head_id)
                        vg_x = self._global_mix_vec(axis="x", head=head_id)
                        th_z1 = self._scale_rz * self.global_damping * self._linear_form_global(v_mix=vg_z, x_tilde=x_tilde)
                        th_x = self._scale_rx * self.global_damping * self._linear_form_global(v_mix=vg_x, x_tilde=x_tilde)
                        th_z2 = self._scale_rz * self.global_damping * self._linear_form_global(v_mix=vg_z, x_tilde=x_tilde)
                    else:
                        start1 = (pass_id + 11 * ell + 3 * qi + 1) % self._D
                        startx = (pass_id + 13 * ell + 5 * qi + 2) % self._D
                        start2 = (pass_id + 17 * ell + 7 * qi + 3) % self._D
                        th_z1 = self._scale_rz * self._linear_form_sparse(v=vz1, x_tilde=x_tilde, start=start1, f=self.support_size_sparse)
                        th_x = self._scale_rx * self._linear_form_sparse(v=vx, x_tilde=x_tilde, start=startx, f=self.support_size_sparse)
                        th_z2 = self._scale_rz * self._linear_form_sparse(v=vz2, x_tilde=x_tilde, start=start2, f=self.support_size_sparse)

                    qml.RZ(phi=float(th_z1), wires=w)
                    qml.RX(phi=float(th_x), wires=w)
                    qml.RZ(phi=float(th_z2), wires=w)
                # PB3 entangler per layer
                self._pb3_entangler(wires=reg_wires, layer_idx=ell)

        # pass 1 controlled by ancilla (two heads)
        if anc is not None:
            qml.ctrl(zxz_layer, control=[anc], control_values=[0])(0, 0)
            qml.ctrl(zxz_layer, control=[anc], control_values=[1])(0, 1)
        else:
            zxz_layer(0, 0)
            zxz_layer(0, 1)

        # ancilla mixer between passes
        if anc is not None:
            self._ancilla_mixer(x_tilde=x_tilde)

        # pass 2 controlled by ancilla (two heads)
        if anc is not None:
            qml.ctrl(zxz_layer, control=[anc], control_values=[0])(1, 0)
            qml.ctrl(zxz_layer, control=[anc], control_values=[1])(1, 1)
        else:
            zxz_layer(1, 0)
            zxz_layer(1, 1)
        # no measurements
