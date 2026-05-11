import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple
from math import gcd


class NCM2HHLCPB3ALTZXv3FeatureMap(BaseFeatureMap):
    """NCM-2H-HLC-PB3-ALTZX-v3 feature map.

    Two-head encoding with ancilla-compressed mixer (rank-2 by construction),
    head-local singleton coverage, QR-orthonormalized banks, alternating ZXZ/XZX
    microblocks, and pairwise-balanced entanglers.

    Defaults target n_qubits=10 noiseless but work for any n_qubits.

    Args:
        n_qubits (int): total qubits on the device.
        L (Optional[int]): layers per pass; default ceil(80 / Q) with Q data wires, min 3.
        f_mix (int): support size for non-singleton fallback mixing.
        seed (int): deterministic seed for all schedules.
        entangler_mode (str): 'cycle' (ring,dist2,coprime) or 'ring'.
        angle_scale (float): global scale factor for all data-dependent angles.
    """

    def __init__(
        self,
        n_qubits: int,
        L: Optional[int] = None,
        f_mix: int = 3,
        seed: int = 1337,
        entangler_mode: str = "cycle",
        angle_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.f_mix: int = int(max(1, f_mix))
        self.seed: int = int(seed)
        self.entangler_mode: str = entangler_mode
        self.angle_scale: float = float(angle_scale)

        # ancilla handling: use one ancilla when possible
        self.use_ancilla: bool = self.n_qubits >= 2
        self.ancilla_wire: Optional[int] = 0 if self.use_ancilla else None
        self.data_wires: List[int] = (
            list(range(1, self.n_qubits)) if self.use_ancilla else list(range(self.n_qubits))
        )
        self.Q: int = len(self.data_wires)

        # layers per pass
        if L is None:
            L_eff = max(int(np.ceil(80 / max(self.Q, 1))), 3)
            self.L: int = L_eff
        else:
            self.L = int(max(1, L))

        # constants
        self.H_heads: int = 2
        self.kappa_repeat: float = 0.5  # third rotation scaling in ZXZ/XZX

        # T-bounded angle alphabet (rational multiples of pi)
        self.A_default: Tuple[float, ...] = (
            np.pi / 6,
            np.pi / 5,
            np.pi / 4,
            3 * np.pi / 10,
            np.pi / 8,
        )

        # precompute schedules, banks, and supports
        self._prepare_banks_and_singletons()
        self._prepare_slot_supports_and_coeffs()
        self._prepare_entangler_schedule()
        self._prepare_ancilla_mixer_consts()

    # ------------------------ bank and supports ------------------------
    def _dct_row(self, k: int) -> np.ndarray:
        j = np.arange(80, dtype=float)
        # DCT-II style (excluding DC row)
        return np.cos(np.pi * (j + 0.5) * float(k + 1) / 80.0)

    def _walsh_like_row(self, m: int) -> np.ndarray:
        # Deterministic +/-1 pattern via cos sign; QR will orthonormalize later
        j = np.arange(80, dtype=float)
        return np.sign(np.cos(2.0 * np.pi * float(m + 1) * (j + 0.5) / 80.0))

    def _householder_qr_rows(self, B: np.ndarray) -> np.ndarray:
        # Orthonormalize rows by QR on B^T
        Qm, _ = np.linalg.qr(B.T, mode="reduced")  # shape (80, R)
        Bout = Qm.T
        # normalize rows and fix deterministic sign (first nonzero >= 0)
        for i in range(Bout.shape[0]):
            nrm = float(np.linalg.norm(Bout[i]))
            if nrm > 0:
                Bout[i] = Bout[i] / nrm
            # sign convention
            nz = np.flatnonzero(np.abs(Bout[i]) > 1e-12)
            if nz.size > 0 and Bout[i, nz[0]] < 0:
                Bout[i] = -Bout[i]
        return Bout

    def _build_orthonormal_bank(self, R: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        B = np.zeros((R, 80), dtype=float)
        # fill with DCT-like rows cycling frequencies
        for r in range(R):
            B[r] = self._dct_row(k=r % 40)  # use up to 40 distinct frequencies >0
        # replace 10% evenly spaced rows with Walsh-like patterns
        mrep = max(1, int(np.floor(0.10 * R)))
        if mrep > 0:
            idxs = np.linspace(0, R - 1, num=mrep, dtype=int)
            for t, i in enumerate(idxs):
                B[i] = self._walsh_like_row(m=t)
        # add tiny deterministic jitter to avoid exact collinearity before QR
        B += 1e-9 * rng.standard_normal(B.shape)
        # orthonormalize rows
        return self._householder_qr_rows(B)

    def _prepare_banks_and_singletons(self) -> None:
        # total slots across 2 heads, L layers, Q qubits
        self.S_tot: int = self.H_heads * self.L * max(self.Q, 1)
        self.R_bank: int = min(self.S_tot, 80) if self.S_tot > 0 else 1
        # axis banks (individually orthonormal)
        self.bank_Z: np.ndarray = self._build_orthonormal_bank(self.R_bank, seed=self.seed)
        self.bank_X: np.ndarray = self._build_orthonormal_bank(self.R_bank, seed=self.seed + 17)
        # ancilla compression vectors u1,u2 (orthonormal)
        U_base = np.vstack([self._dct_row(0), self._dct_row(2)])  # two distinct DCT rows
        self.U_anc: np.ndarray = self._householder_qr_rows(U_base.copy())[:2]

        # deterministic singleton assignment: permutation over slots
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(self.S_tot) if self.S_tot > 0 else np.array([], dtype=int)
        take = min(80, self.S_tot)
        self.singleton_slots: List[int] = perm[:take].tolist()
        # bijection feature_index -> slot in order of perm
        self.slot_to_feature: dict = {}
        for j, t in enumerate(self.singleton_slots):
            self.slot_to_feature[int(t)] = int(j)

    def _slot_index(self, h: int, ell: int, q: int) -> int:
        Qeff = max(self.Q, 1)
        return (h * self.L + ell) * Qeff + q

    def _prepare_slot_supports_and_coeffs(self) -> None:
        self.support_z: List[List[int]] = []
        self.support_x: List[List[int]] = []
        self.alpha_slots: np.ndarray = np.zeros(self.S_tot, dtype=float)
        self.beta_slots: np.ndarray = np.zeros(self.S_tot, dtype=float)

        for t in range(self.S_tot):
            # coefficients schedule (cycled)
            self.alpha_slots[t] = self.angle_scale * float(self.A_default[(2 * t) % len(self.A_default)])
            self.beta_slots[t] = self.angle_scale * float(self.A_default[(2 * t + 1) % len(self.A_default)])
            # supports
            if t in self.slot_to_feature:
                j = self.slot_to_feature[t]
                self.support_z.append([j])
                self.support_x.append([j])
            else:
                # choose top-|f_mix| magnitude indices from the corresponding bank row
                rz = self.bank_Z[t % self.R_bank]
                rx = self.bank_X[t % self.R_bank]
                idx_z = np.argsort(-np.abs(rz))[: self.f_mix].astype(int).tolist()
                idx_x = np.argsort(-np.abs(rx))[: self.f_mix].astype(int).tolist()
                self.support_z.append(idx_z)
                self.support_x.append(idx_x)

    # ------------------------- entangler schedule -------------------------
    def _prepare_entangler_schedule(self) -> None:
        self.layer_patterns: List[str] = []
        self.layer_shifts: List[int] = []
        if self.Q <= 1:
            self.layer_patterns = ["none"] * self.L
            self.layer_shifts = [0] * self.L
            self.coprime_r: int = 1
            return
        patterns_cycle = ["ring", "dist2", "coprime"]
        for ell in range(self.L):
            if self.entangler_mode == "ring":
                pat = "ring"
            else:
                pat = patterns_cycle[ell % len(patterns_cycle)]
            self.layer_patterns.append(pat)
            self.layer_shifts.append(ell % self.Q)
        # choose a small chord length coprime with Q
        self.coprime_r: int = 3
        for r in range(2, max(4, self.Q)):
            if gcd(r, self.Q) == 1:
                self.coprime_r = r
                break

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
        # unique edges
        seen = set()
        for a, b in pairs:
            if a == b:
                continue
            u, v = (a, b) if a < b else (b, a)
            if (u, v) in seen:
                continue
            seen.add((u, v))
            qml.CZ(wires=[wires[u], wires[v]])

    # --------------------------- ancilla mixer ---------------------------
    def _prepare_ancilla_mixer_consts(self) -> None:
        # sequences c_l, t_l, c'_l, t'_l, gamma_l from low-discrepancy cycle over alphabet
        self.c_l: List[float] = []
        self.t_l: List[float] = []
        self.cp_l: List[float] = []
        self.tp_l: List[float] = []
        self.gamma_l: List[float] = []
        for ell in range(self.L):
            self.c_l.append(self.angle_scale * float(self.A_default[(3 * ell + 0) % len(self.A_default)]))
            self.t_l.append(self.angle_scale * float(self.A_default[(3 * ell + 1) % len(self.A_default)]))
            self.cp_l.append(self.angle_scale * float(self.A_default[(3 * ell + 2) % len(self.A_default)]))
            self.tp_l.append(self.angle_scale * float(self.A_default[(3 * ell + 3) % len(self.A_default)]))
            self.gamma_l.append(float(self.A_default[(2 * ell + 1) % len(self.A_default)]))

    def _ancilla_mixer(self, x_tilde: np.ndarray) -> None:
        if not self.use_ancilla:
            return
        # rank-2 compression scalars s1,s2 from orthonormal U_anc rows
        s1 = float(np.dot(self.U_anc[0], x_tilde))
        s2 = float(np.dot(self.U_anc[1], x_tilde))
        for ell in range(self.L):
            phi1 = self.c_l[ell] * s1 + self.t_l[ell] * s2
            phi2 = self.cp_l[ell] * s1 + self.tp_l[ell] * s2
            qml.Hadamard(wires=self.ancilla_wire)
            qml.RZ(phi=phi1, wires=self.ancilla_wire)
            qml.RX(phi=self.gamma_l[ell], wires=self.ancilla_wire)
            qml.RZ(phi=phi2, wires=self.ancilla_wire)
            qml.Hadamard(wires=self.ancilla_wire)

    # ----------------------------- encoding -----------------------------
    def _theta_pair(self, x_tilde: np.ndarray, t: int) -> Tuple[float, float]:
        # supports
        Sz = self.support_z[t]
        Sx = self.support_x[t]
        vz = 0.0
        if len(Sz) > 0:
            rowz = self.bank_Z[t % self.R_bank][Sz]
            vz = float(np.dot(rowz, x_tilde[Sz]) / np.sqrt(len(Sz)))
        vx = 0.0
        if len(Sx) > 0:
            rowx = self.bank_X[t % self.R_bank][Sx]
            vx = float(np.dot(rowx, x_tilde[Sx]) / np.sqrt(len(Sx)))
        thz = self.alpha_slots[t] * vz
        thx = self.beta_slots[t] * vx
        return thz, thx

    def _apply_microblock(self, w: int, thz: float, thx: float, head: int, even_layer: bool) -> None:
        # Alternate ZXZ and XZX; head 0 uses X rotations, head 1 uses Y rotations
        if even_layer:
            # ZXZ
            qml.RZ(phi=thz, wires=w)
            if head == 0:
                qml.RX(phi=thx, wires=w)
                qml.RZ(phi=self.kappa_repeat * thz, wires=w)
            else:
                qml.RY(phi=thx, wires=w)
                qml.RZ(phi=self.kappa_repeat * thz, wires=w)
        else:
            # XZX / YZY
            if head == 0:
                qml.RX(phi=thx, wires=w)
                qml.RZ(phi=thz, wires=w)
                qml.RX(phi=self.kappa_repeat * thx, wires=w)
            else:
                qml.RY(phi=thx, wires=w)
                qml.RZ(phi=thz, wires=w)
                qml.RY(phi=self.kappa_repeat * thx, wires=w)

    def _head_pass(self, h: int, x_tilde: np.ndarray) -> None:
        if self.Q == 0:
            return
        for ell in range(self.L):
            for qi, w in enumerate(self.data_wires):
                t = self._slot_index(h=h, ell=ell, q=qi)
                thz, thx = self._theta_pair(x_tilde=x_tilde, t=t)
                self._apply_microblock(w=w, thz=thz, thx=thx, head=h, even_layer=((ell % 2) == 0))
            self._apply_entangler(ell=ell)

    # ------------------------------ API ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        # center and shape
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != 80:
            if x.size < 80:
                x = np.pad(x, (0, 80 - x.size), mode="constant")
            else:
                x = x[:80]
        x_tilde = x - 0.5

        # initialize |+> on data and ancilla
        for w in self.data_wires:
            qml.Hadamard(wires=w)
        if self.use_ancilla:
            qml.Hadamard(wires=self.ancilla_wire)

        if self.use_ancilla:
            # define head blocks capturing x_tilde
            def head0():
                self._head_pass(h=0, x_tilde=x_tilde)

            def head1():
                self._head_pass(h=1, x_tilde=x_tilde)

            # pass 1 (controlled on ancilla |0> and |1>)
            qml.ctrl(head0, control=self.ancilla_wire, control_values=[False])()
            qml.ctrl(head1, control=self.ancilla_wire, control_values=[True])()
            # ancilla mixer
            self._ancilla_mixer(x_tilde=x_tilde)
            # pass 2
            qml.ctrl(head0, control=self.ancilla_wire, control_values=[False])()
            qml.ctrl(head1, control=self.ancilla_wire, control_values=[True])()
        else:
            # no ancilla: sequential heads and two passes
            self._head_pass(h=0, x_tilde=x_tilde)
            self._head_pass(h=1, x_tilde=x_tilde)
            self._head_pass(h=0, x_tilde=x_tilde)
            self._head_pass(h=1, x_tilde=x_tilde)

        # no measurements here
        return None
