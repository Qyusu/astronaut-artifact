import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple
from math import gcd


class NCM2HLatinPB3AXOv3FeatureMap(BaseFeatureMap):
    """NCM-2H-Latin-PB3-AXO-v3 feature map.

    Two-head, ancilla-controlled, pairwise-balanced entanglers with deterministic
    Latin-style singleton coverage and sparse mixing fallback.

    Defaults target a 10-qubit noiseless simulator but work for any qubit count.
    One ancilla (if available) controls the head unitaries and hosts the mixer.

    Args:
        n_qubits (int): total number of qubits available on the device.
        L (Optional[int]): circuit depth (per pass). If None, set to max(ceil(80/(2*Q)), 3).
        expressive (bool): if True, enables a bounded use of an incommensurate ancilla angle.
        f_mix (int): support size for non-singleton slots (sparse mix size).
        seed (int): deterministic seed controlling permutations/schedules.
        entangler_mode (str): entangler selection policy: 'cycle' or 'ring'.
    """

    def __init__(
        self,
        n_qubits: int,
        L: Optional[int] = None,
        expressive: bool = False,
        f_mix: int = 3,
        seed: int = 777,
        entangler_mode: str = "cycle",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.expressive: bool = bool(expressive)
        self.f_mix: int = int(max(1, f_mix))
        self.seed: int = int(seed)
        self.entangler_mode: str = entangler_mode

        # wiring: use one ancilla if possible
        self.use_ancilla: bool = self.n_qubits >= 2
        self.ancilla_wire: Optional[int] = 0 if self.use_ancilla else None
        self.data_wires: List[int] = (
            list(range(1, self.n_qubits)) if self.use_ancilla else list(range(self.n_qubits))
        )
        self.Q: int = len(self.data_wires)

        # depth (per pass)
        if L is None:
            L_eff = 3
            if self.Q > 0:
                L_eff = max(int(np.ceil(80 / (2 * self.Q))), 3)
            self.L: int = L_eff
        else:
            self.L = int(max(1, L))

        # two heads
        self.H_heads: int = 2

        # alphabet for T-bounded variant (rational multiples of pi)
        self.A_default: Tuple[float, ...] = (
            np.pi / 4,
            np.pi / 6,
            np.pi / 5,
            3 * np.pi / 10,
            np.pi / 8,
        )
        # expressive option: a single incommensurate angle (bounded use on ancilla)
        self.gamma_irr: float = np.pi * np.sqrt(2) / 10.0

        # per-slot schedules and supports (deterministic)
        self._prepare_slot_assignments()
        # entangler schedule per layer (deterministic)
        self._prepare_entangler_schedule()

    # ---------------------- utilities / schedules ----------------------
    def _prepare_slot_assignments(self) -> None:
        """Create deterministic singleton coverage, sparse supports, and per-slot coefficients."""
        self.S_tot: int = self.H_heads * self.L * max(self.Q, 1)
        rng = np.random.default_rng(self.seed)
        # singleton coverage permutation over slots
        perm = rng.permutation(self.S_tot)
        take = min(80, self.S_tot)
        singleton_slots = set(perm[:take].tolist())

        # per-slot supports and scalings
        self.slot_support_z: List[List[int]] = []
        self.slot_support_x: List[List[int]] = []
        self.slot_alpha: List[float] = []
        self.slot_beta: List[float] = []

        # cycle through alphabet deterministically
        for t in range(self.S_tot):
            # coefficients from alphabet schedule
            a_coeff = self.A_default[t % len(self.A_default)]
            b_coeff = self.A_default[(t + 1) % len(self.A_default)]
            self.slot_alpha.append(float(a_coeff))
            self.slot_beta.append(float(b_coeff))

            if t in singleton_slots:
                j = list(singleton_slots).index(t)  # deterministic but O(n); S_tot is small
                j = int(j % 80)
                self.slot_support_z.append([j])
                self.slot_support_x.append([j])
            else:
                # sparse mix: deterministic stride selection of f_mix features
                f = self.f_mix
                # choose start tied to slot index and seed
                start = (t * 7 + self.seed) % 80
                step = max(1, 80 // (f + 1))
                idxs = [int((start + k * step) % 80) for k in range(f)]
                self.slot_support_z.append(idxs)
                # slightly offset for x-head to decorrelate
                idxs_x = [int((start + 3 + k * step) % 80) for k in range(f)]
                self.slot_support_x.append(idxs_x)

        self.slot_support_z = [list(s) for s in self.slot_support_z]
        self.slot_support_x = [list(s) for s in self.slot_support_x]
        self.slot_alpha = np.asarray(self.slot_alpha, dtype=float)
        self.slot_beta = np.asarray(self.slot_beta, dtype=float)

    def _prepare_entangler_schedule(self) -> None:
        """Prepare a per-layer entangler pattern and conjugation shift."""
        self.layer_patterns: List[str] = []
        self.layer_shifts: List[int] = []
        if self.Q <= 1:
            self.layer_patterns = ["none"] * self.L
            self.layer_shifts = [0] * self.L
            return

        patterns_cycle = ["ring", "dist2", "coprime"]
        for ell in range(self.L):
            if self.entangler_mode == "ring":
                pat = "ring"
            else:
                pat = patterns_cycle[ell % len(patterns_cycle)]
            self.layer_patterns.append(pat)
            # deterministic rotation shift for balancing
            self.layer_shifts.append(ell % self.Q)

        # precompute a coprime chord length for the current Q
        self.coprime_r: int = 3
        for r in range(2, max(4, self.Q)):
            if gcd(r, max(1, self.Q)) == 1:
                self.coprime_r = r
                break

    def _slot_index(self, h: int, ell: int, q: int) -> int:
        # flatten to slot index; guard Q>=1
        Q_eff = max(self.Q, 1)
        return (h * self.L + ell) * Q_eff + q

    def _theta_pair(self, x_tilde: np.ndarray, h: int, ell: int, q: int) -> Tuple[float, float]:
        """Compute (theta_z, theta_x) for a given head, layer, qubit."""
        if self.Q == 0:
            return 0.0, 0.0
        t = self._slot_index(h=h, ell=ell, q=q)
        # supports
        Sz = self.slot_support_z[t]
        Sx = self.slot_support_x[t]
        # signed sums (deterministic sign pattern via index parity)
        vz = 0.0
        if len(Sz) > 0:
            signs_z = np.array([1.0 if (j % 2 == 0) else -1.0 for j in Sz], dtype=float)
            vz = float(np.dot(signs_z, x_tilde[Sz]) / np.sqrt(len(Sz)))
        vx = 0.0
        if len(Sx) > 0:
            signs_x = np.array([1.0 if ((j + 1) % 3 == 0) else -1.0 for j in Sx], dtype=float)
            vx = float(np.dot(signs_x, x_tilde[Sx]) / np.sqrt(len(Sx)))

        theta_z = self.slot_alpha[t] * vz
        theta_x = self.slot_beta[t] * vx
        return theta_z, theta_x

    def _apply_entangler(self, ell: int) -> None:
        if self.Q <= 1:
            return
        pat = self.layer_patterns[ell]
        sft = self.layer_shifts[ell]
        wires = self.data_wires
        Q = self.Q
        if pat == "none":
            return
        if pat == "ring":
            pairs = [((i + sft) % Q, ((i + 1) % Q + sft) % Q) for i in range(Q)]
        elif pat == "dist2":
            pairs = [((i + sft) % Q, ((i + 2) % Q + sft) % Q) for i in range(Q)]
        else:  # coprime chord
            r = self.coprime_r
            pairs = [((i + sft) % Q, ((i + r) % Q + sft) % Q) for i in range(Q)]
        # apply CZ for unique undirected edges
        seen = set()
        for a, b in pairs:
            if a == b:
                continue
            u, v = (a, b) if a < b else (b, a)
            if (u, v) in seen:
                continue
            seen.add((u, v))
            qml.CZ(wires=[wires[u], wires[v]])

    def _ancilla_mixer_layer(self, x_tilde: np.ndarray, ell: int) -> None:
        if not self.use_ancilla:
            return
        a_idx = (2 * ell) % 80
        b_idx = (2 * ell + 1) % 80
        # DCT-II row weights (unnormalized); j from 0..79
        j = np.arange(80, dtype=float)
        w_a = np.cos(np.pi * (j + 0.5) * float(a_idx) / 80.0)
        w_b = np.cos(np.pi * (j + 0.5) * float(b_idx) / 80.0)
        l1a = float(np.sum(np.abs(w_a))) + 1e-9
        l1b = float(np.sum(np.abs(w_b))) + 1e-9
        phi_a = float(np.dot(w_a, x_tilde) / l1a)
        phi_b = float(np.dot(w_b, x_tilde) / l1b)

        # choose bounded ancilla rotation gamma per layer
        if self.expressive and ell == 0:
            gamma = self.gamma_irr  # bounded use: at most one layer uses irr angle
        else:
            gamma = self.A_default[(ell + 2) % len(self.A_default)]

        # M_A layer: H RZ RX RZ H
        qml.Hadamard(wires=self.ancilla_wire)
        qml.RZ(phi=phi_a, wires=self.ancilla_wire)
        qml.RX(phi=gamma, wires=self.ancilla_wire)
        qml.RZ(phi=phi_b, wires=self.ancilla_wire)
        qml.Hadamard(wires=self.ancilla_wire)

    def _head_pass(self, h: int, x_tilde: np.ndarray, pass_index: int) -> None:
        # per-layer encoding + entangler
        for ell in range(self.L):
            # local encodings
            for qi, w in enumerate(self.data_wires):
                thz, thx = self._theta_pair(x_tilde=x_tilde, h=h, ell=ell, q=qi)
                # alternate micro-block ordering by (layer + head) parity
                if ((ell + h) % 2) == 0:
                    qml.RZ(phi=thz, wires=w)
                    if h == 0:
                        qml.RX(phi=thx, wires=w)
                    else:
                        qml.RY(phi=thx, wires=w)
                else:
                    if h == 0:
                        qml.RX(phi=thx, wires=w)
                    else:
                        qml.RY(phi=thx, wires=w)
                    qml.RZ(phi=thz, wires=w)
            # entangler
            self._apply_entangler(ell=ell)

    # --------------------------- main API ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data of shape (80,), values in [0, 1].
        """
        # centering
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != 80:
            # best-effort: pad or truncate deterministically
            if x.size < 80:
                x = np.pad(x, (0, 80 - x.size), mode="constant")
            else:
                x = x[:80]
        x_tilde = x - 0.5

        # initial layer: |+>^{data} and ancilla |+>
        if self.Q > 0:
            for w in self.data_wires:
                qml.Hadamard(wires=w)
        if self.use_ancilla:
            qml.Hadamard(wires=self.ancilla_wire)

        # Build controlled head circuits if ancilla exists; otherwise apply sequentially
        if self.use_ancilla:
            # pass 1
            ctrl0 = qml.ctrl(lambda x_in, p: self._head_pass(0, x_in, p), control=self.ancilla_wire, control_values=[False])
            ctrl1 = qml.ctrl(lambda x_in, p: self._head_pass(1, x_in, p), control=self.ancilla_wire, control_values=[True])
            ctrl0(x_tilde, 1)
            ctrl1(x_tilde, 1)
            # ancilla mixer (product over layers)
            for ell in range(self.L):
                self._ancilla_mixer_layer(x_tilde=x_tilde, ell=ell)
            # pass 2
            ctrl0 = qml.ctrl(lambda x_in, p: self._head_pass(0, x_in, p), control=self.ancilla_wire, control_values=[False])
            ctrl1 = qml.ctrl(lambda x_in, p: self._head_pass(1, x_in, p), control=self.ancilla_wire, control_values=[True])
            ctrl0(x_tilde, 2)
            ctrl1(x_tilde, 2)
        else:
            # fallback: no ancilla, interleave both heads per pass
            self._head_pass(h=0, x_tilde=x_tilde, pass_index=1)
            self._head_pass(h=1, x_tilde=x_tilde, pass_index=1)
            self._head_pass(h=0, x_tilde=x_tilde, pass_index=2)
            self._head_pass(h=1, x_tilde=x_tilde, pass_index=2)

        # no measurements here (QSVM kernel evaluated outside)
        return None
