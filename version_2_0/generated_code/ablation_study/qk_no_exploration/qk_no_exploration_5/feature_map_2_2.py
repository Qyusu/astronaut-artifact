import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Dict
import pennylane as qml


class PDSDQSV2FeatureMap(BaseFeatureMap):
    """PD-ΣΔ-QS v2.0 — Collision-free Slot-Mapping, Pass-breaking Offsets, and Validation-driven Pruning (feature-map core).

    Deterministic slot-filling mapping of 80 PCA features to n qubits across passes and layers,
    with RX–RZ–RX–RY local encoding and checkerboarded IsingZZ entanglers using Σ/Δ linear forms.

    Args:
        n_qubits (int): number of qubits.
        passes (int, optional): number of passes P. Depth scales linearly with P. Default 2.
        amp_x (float, optional): RX data angle scale. Default 0.9.
        amp_z (float, optional): RZ data angle scale. Default 1.1.
        amp_sigma (float, optional): Σ RZZ angle scale. Default 0.85.
        amp_delta (float, optional): Δ RZZ angle scale. Default 1.2.
        j0 (int, optional): base RX index offset J0. Default 40.
        k_step (int, optional): RX pass offset step K (coprime to M=80 preferred). Default 3.
        r_step (int, optional): pass slot shift step R_step; if None, chosen smallest coprime to S_slots. Default None.
    """

    # fixed constants
    _M: int = 80  # feature count
    _TILT_RY: float = np.pi / 16.0
    _D_FEATURE: Tuple[int, int] = (7, 11)  # preferred feature-domain leaps

    def __init__(
        self,
        n_qubits: int,
        passes: int = 2,
        amp_x: float = 0.9,
        amp_z: float = 1.1,
        amp_sigma: float = 0.85,
        amp_delta: float = 1.2,
        j0: int = 40,
        k_step: int = 3,
        r_step: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.passes: int = max(1, int(passes))
        self.amp_x: float = float(amp_x)
        self.amp_z: float = float(amp_z)
        self.amp_sigma: float = float(amp_sigma)
        self.amp_delta: float = float(amp_delta)
        self.j0: int = int(j0) % self._M
        self.k_step: int = int(k_step) % self._M

        # derived layer counts
        self.L_base: int = int(math.ceil(self._M / max(1, self.n_qubits)))
        self.S_slots: int = self.L_base * max(1, self.n_qubits)

        # choose r_step if not provided, prefer smallest coprime to S_slots
        if r_step is None or math.gcd(int(r_step), self.S_slots) != 1:
            self.r_step: int = self._smallest_coprime(max(1, self.S_slots))
        else:
            self.r_step = int(r_step) % max(1, self.S_slots)

    # ------------------------------- helpers -------------------------------
    @staticmethod
    def _smallest_coprime(n: int) -> int:
        if n <= 1:
            return 1
        for r in range(1, n + 1):
            if math.gcd(r, n) == 1:
                return r
        return 1

    def _pass_offset(self, p: int) -> int:
        # p is 0-based
        return (p * self.r_step) % self.S_slots

    def _J0_p(self, p: int) -> int:
        return (self.j0 + p * self.k_step) % self._M

    def _i_index(self, q: int, l: int, p: int) -> int:
        # 0-based indices, row-major slot filling with pass offset
        slot_s = l * self.n_qubits + q
        gslot = (slot_s + self._pass_offset(p)) % self.S_slots
        return gslot % self._M

    def _j_index(self, i_index: int, p: int) -> int:
        return (i_index + self._J0_p(p)) % self._M

    def _assign_pairs_checkerboard(
        self,
        i_layer: List[int],
        substep: int,
    ) -> List[Tuple[int, int]]:
        """Build collision-free pairs for a layer using Σ/Δ leap targets with fallback.

        Args:
            i_layer: length-n list of feature indices for this layer (0-based).
            substep: 0 for even anchors, 1 for odd anchors.
        Returns:
            List of disjoint (q, q_partner) pairs.
        """
        n = self.n_qubits
        used = [False] * n
        pairs: List[Tuple[int, int]] = []

        # map feature->qubit for quick lookup (unique for n<=M in a layer; if not, pick first)
        feat_to_q: Dict[int, int] = {}
        for q in range(n):
            f = i_layer[q]
            if f not in feat_to_q:
                feat_to_q[f] = q

        # preferred displacements in feature domain
        leaps = list(self._D_FEATURE)
        # deterministic qubit-hop fallback distances, odd to reduce cycles
        hop = 3 if substep == 0 else 5

        anchors = range(substep, n, 2)
        for q in anchors:
            if used[q]:
                continue
            iq = i_layer[q]
            partner_q = None
            # try preferred feature-domain leaps
            for t in leaps:
                target_feat = (iq + t) % self._M
                cand = feat_to_q.get(target_feat, None)
                if cand is not None and (not used[cand]) and cand != q:
                    partner_q = cand
                    break
            # fallback: fixed hop on ring
            if partner_q is None:
                cand = (q + hop) % n
                if not used[cand] and cand != q:
                    partner_q = cand
            if partner_q is None:
                # final fallback: next free neighbor clockwise
                for dd in range(1, n):
                    cand = (q + dd) % n
                    if not used[cand] and cand != q:
                        partner_q = cand
                        break
            if partner_q is not None:
                used[q] = True
                used[partner_q] = True
                pairs.append((q, partner_q))
        return pairs

    # ------------------------------- circuit -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of PD-ΣΔ-QS v2.0 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._M:
            if x.size < self._M:
                reps = int(np.ceil(self._M / max(1, x.size)))
                x = np.tile(x, reps)[: self._M]
            else:
                x = x[: self._M]

        n = self.n_qubits
        if n <= 0:
            return

        # passes and layers
        for p in range(self.passes):
            J0p = self._J0_p(p)
            for l in range(self.L_base):
                # compute feature indices per qubit for this layer
                i_layer = [self._i_index(q=q, l=l, p=p) for q in range(n)]
                j_layer = [(i_layer[q] + J0p) % self._M for q in range(n)]

                # local non-commuting sandwich RX–RZ–RX–RY
                for q in range(n):
                    phi_x = 2.0 * np.pi * self.amp_x * float(x[j_layer[q]])
                    phi_z = 2.0 * np.pi * self.amp_z * float(x[i_layer[q]])
                    qml.RX(phi=phi_x, wires=q)
                    qml.RZ(phi=phi_z, wires=q)
                    qml.RX(phi=phi_x, wires=q)
                    qml.RY(phi=self._TILT_RY, wires=q)

                if n < 2:
                    continue

                # entanglers: alternate Σ and Δ by layer parity
                use_sigma = (l % 2 == 0)

                # two checkerboard substeps for collision-free scheduling
                for sub in (0, 1):
                    pairs = self._assign_pairs_checkerboard(i_layer=i_layer, substep=sub)
                    for (qa, qb) in pairs:
                        ia = i_layer[qa]
                        ib = i_layer[qb]
                        if use_sigma:
                            theta = 2.0 * np.pi * self.amp_sigma * 0.5 * (float(x[ia]) + float(x[ib]))
                        else:
                            theta = 2.0 * np.pi * self.amp_delta * (float(x[ia]) - float(x[ib]))
                        qml.IsingZZ(phi=theta, wires=[qa, qb])
