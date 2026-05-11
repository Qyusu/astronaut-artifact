import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional
import pennylane as qml


class SLiMPaXHISv13(BaseFeatureMap):
    """SLiM‑PaX‑HIS v1.3 (stabilized+spectral) feature map.

    Implements deterministic cyclic kappa scheduling, incommensurate scaling palette,
    optional X-gadget (star fan-in/out) and brickwork entanglers. Fully linear in inputs.
    Works for any number of qubits; defaults target n_qubits=10.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 6,
        x_gadget_mode: str = "sparse",  # options: "off", "sparse", "enhanced_a", "ry_inject"
        x_star_size: int = 3,
        use_cyclic_kappa: bool = True,
        constant_kappa: float = math.pi / 3,
        x_gadget_blocks: Optional[List[int]] = None,
    ) -> None:
        """Initialize the SLiM‑PaX‑HIS v1.3 feature map.

        Args:
            n_qubits (int): number of qubits.
            depth (int, optional): number of logical blocks B. Defaults to 6.
            x_gadget_mode (str, optional): X-gadget policy. Defaults to "sparse".
            x_star_size (int, optional): star size m for sparse gadget. Defaults to 3.
            use_cyclic_kappa (bool, optional): use cyclic kappa schedule. Defaults to True.
            constant_kappa (float, optional): fallback constant kappa when cyclic is False. Defaults to pi/3.
            x_gadget_blocks (Optional[List[int]], optional): blocks to apply gadget; default is odd blocks.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.use_cyclic_kappa: bool = bool(use_cyclic_kappa)
        self.constant_kappa: float = float(constant_kappa)

        # cyclic kappa schedule (primary spectral shaper)
        self._kappa_cycle: Tuple[float, float, float, float] = (
            math.pi / 4.0,
            math.pi / 3.0,
            math.pi / 2.0,
            math.pi / 3.0,
        )
        # incommensurate scaling palette s_b
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self._s_palette: Tuple[float, float, float, float] = (
            1.0,
            1.0 / math.sqrt(2.0),
            1.0 / phi,
            1.0 / math.pi,
        )

        # X-gadget controls
        self.x_gadget_mode: str = str(x_gadget_mode).lower()
        if self.x_gadget_mode not in {"off", "sparse", "enhanced_a", "ry_inject"}:
            self.x_gadget_mode = "sparse"
        self.x_star_size: int = max(2, int(x_star_size))
        if x_gadget_blocks is None:
            # default: apply on odd-indexed blocks (1-based human odd -> 0-based b % 2 == 1)
            self.x_gadget_blocks = [b for b in range(self.depth) if (b % 2 == 1)]
        else:
            self.x_gadget_blocks = [int(b) for b in x_gadget_blocks if 0 <= int(b) < self.depth]

        # entangler specifics
        self._ring_on_odd_b: bool = True  # fixed policy per idea

    # ------------------------ helper schedules and primitives ------------------------
    def _kappa(self, b: int) -> float:
        if self.use_cyclic_kappa:
            return self._kappa_cycle[b % len(self._kappa_cycle)]
        return self.constant_kappa

    def _s(self, b: int) -> float:
        return self._s_palette[b % len(self._s_palette)]

    def _angle_from_x(self, kappa: float, s: float, x: np.ndarray, idx: int) -> float:
        M = int(x.shape[0])
        j = int(idx) % M
        return float(kappa * s * float(x[j]))

    def _sigma_tau_indices(self, b: int, q: int, M: int) -> Tuple[int, int, int]:
        # σ_b(q), τ_b(q), τ2_b(q)
        o_b = (11 * b) % M
        sigma = (o_b + 7 * q) % M
        d1_b = (pow(7, b, M) + 13) % M
        d2_b = (pow(7, b + 37, M) + 29) % M
        tau = (sigma + d1_b) % M
        tau2 = (sigma + d2_b) % M
        return sigma, tau, tau2

    def _tauX_index(self, b: int, ell: int, M: int) -> int:
        # τX_b(ell): deterministic, incommensurate to others
        o_b = (11 * b) % M
        dX_b = (pow(5, b + 3, M) + 17) % M
        return (o_b + 7 * ell + dX_b) % M

    def _parity_tree_edges(self, wires: List[int]) -> List[Tuple[int, int]]:
        # build balanced binary CNOT tree: store edges (control, target) for forward compute
        current = list(wires)
        edges: List[Tuple[int, int]] = []
        while len(current) > 1:
            nxt: List[int] = []
            i = 0
            L = len(current)
            while i + 1 < L:
                a = current[i]
                b = current[i + 1]
                # compute parity into a via CNOT(b -> a)
                edges.append((b, a))
                nxt.append(a)
                i += 2
            if i < L:
                nxt.append(current[i])
            current = nxt
        return edges

    def _apply_U_M(self, wires: List[int], forward: bool = True) -> None:
        edges = self._parity_tree_edges(wires)
        seq = edges if forward else list(reversed(edges))
        for control, target in seq:
            qml.CNOT(wires=[control, target])

    def _brickwork_entangler(self, b: int, wires: List[int]) -> None:
        Q = len(wires)
        # layer 1: (0,1),(2,3),...
        for i in range(0, Q - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])
        # layer 2: (1,2),(3,4),...
        for i in range(1, Q - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])
        # optional ring closure on odd b
        if self._ring_on_odd_b and (b % 2 == 1) and Q > 2:
            qml.CZ(wires=[wires[-1], wires[0]])

    def _star_compute(self, leader: int, group: List[int]) -> None:
        # fan-out from leader across group (excluding leader)
        for t in group:
            if t == leader:
                continue
            qml.CNOT(wires=[leader, t])

    def _star_uncompute(self, leader: int, group: List[int]) -> None:
        # reverse order for uncompute
        for t in reversed(group):
            if t == leader:
                continue
            qml.CNOT(wires=[leader, t])

    def _apply_x_gadget(self, b: int, kappa: float, s: float, x: np.ndarray, wires: List[int]) -> None:
        if b not in self.x_gadget_blocks:
            return
        Q = len(wires)
        if self.x_gadget_mode == "off" or Q == 0:
            return

        M = int(x.shape[0])

        if self.x_gadget_mode == "sparse":
            m = min(self.x_star_size, Q)
            leader = wires[b % Q]
            # build S_b set: leader plus next m-1 cyclic neighbors
            S: List[int] = [leader]
            for j in range(1, m):
                S.append(wires[(wires.index(leader) + j) % Q])
            # H on star set
            for i in S:
                qml.Hadamard(wires=i)
            # compute -> RZ on leader -> uncompute
            self._star_compute(leader=leader, group=S)
            idx = self._tauX_index(b=b, ell=0, M=M)
            qml.RZ(phi=self._angle_from_x(kappa, s, x, idx), wires=leader)
            self._star_uncompute(leader=leader, group=S)
            # closing H
            for i in reversed(S):
                qml.Hadamard(wires=i)
            return

        if self.x_gadget_mode == "enhanced_a":
            # multifocal 2×3-star (or smaller if Q<3)
            m = min(3, Q)
            # choose two disjoint leaders
            leader1 = wires[b % Q]
            leader2 = wires[(b + Q // 2) % Q] if Q > 1 else leader1

            def one_star(leader: int, ell_label: int) -> None:
                # local S set
                S_local: List[int] = [leader]
                # pick next neighbors deterministically
                base_idx = wires.index(leader)
                for j in range(1, m):
                    S_local.append(wires[(base_idx + j) % Q])
                for i in S_local:
                    qml.Hadamard(wires=i)
                self._star_compute(leader=leader, group=S_local)
                idxL = self._tauX_index(b=b, ell=ell_label, M=M)
                qml.RZ(phi=self._angle_from_x(kappa, s, x, idxL), wires=leader)
                self._star_uncompute(leader=leader, group=S_local)
                for i in reversed(S_local):
                    qml.Hadamard(wires=i)

            one_star(leader1, 0)
            if Q > 1:
                one_star(leader2, 1)
            return

        if self.x_gadget_mode == "ry_inject":
            # low-cost distributed single-qubit RY uploads
            k = min(2, Q) if Q > 0 else 0
            for j in range(k):
                w = wires[(b + j * (Q // max(1, k))) % Q]
                sigma, _, _ = self._sigma_tau_indices(b=b, q=w % self.n_qubits, M=M)
                qml.RY(phi=self._angle_from_x(kappa, s, x, sigma), wires=w)
            return

    # ------------------------------- main feature map -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = int(self.n_qubits)
        wires = list(range(Q))
        M = int(x.shape[0])

        for b in range(self.depth):
            kappa_b = self._kappa(b)
            s_b = self._s(b)

            # H^{\otimes Q}
            for q in wires:
                qml.Hadamard(wires=q)
            # E_b: two CZ brickwork layers (+ optional ring on odd b)
            self._brickwork_entangler(b=b, wires=wires)
            # H^{\otimes Q}
            for q in wires:
                qml.Hadamard(wires=q)

            # X gadget (optional)
            self._apply_x_gadget(b=b, kappa=kappa_b, s=s_b, x=x, wires=wires)

            # U_M^\dagger
            self._apply_U_M(wires=wires, forward=False)
            # \prod_q RZ(kappa_b * s_b * x_{tau2_b(q)})
            for q in wires:
                _, _, tau2 = self._sigma_tau_indices(b=b, q=q, M=M)
                qml.RZ(phi=self._angle_from_x(kappa_b, s_b, x, tau2), wires=q)
            # U_M
            self._apply_U_M(wires=wires, forward=True)

            # (\prod_q RZ(kappa_b * s_b * x_{tau_b(q)}) A_{b,q}(kappa_b * s_b * x_{sigma_b(q)}))
            for q in wires:
                sigma, tau, _ = self._sigma_tau_indices(b=b, q=q, M=M)
                # RZ upload on each wire
                qml.RZ(phi=self._angle_from_x(kappa_b, s_b, x, tau), wires=q)
                # Checkerboard A_{b,q} in {RX, RY}
                angle_A = self._angle_from_x(kappa_b, s_b, x, sigma)
                if ((b + q) % 2) == 0:
                    qml.RX(phi=angle_A, wires=q)
                else:
                    qml.RY(phi=angle_A, wires=q)
