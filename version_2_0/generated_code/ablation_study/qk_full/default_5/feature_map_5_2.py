import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional

try:
    import pennylane as qml
except Exception as _:
    qml = None  # type: ignore


class mDAXGMEv12FeatureMap(BaseFeatureMap):
    """mDAX-GME v1.2 — canonical logical mapping, HS twirl fix, and prescriptive presets.

    Design highlights implemented
    - Canonical logical qubits n0=16 with deterministic folding when n_phys<n0.
    - Twirl set {I, H, HS} with HS implemented as H followed by S, and conjugation B^\dag RZ B.
    - Deterministic LCG schedule for twirl assignment.
    - Presets: for n_phys<=12 (default case n=10), L=6, no long-chord E2 (rho=0), two parity blocks per layer.
    - All upload angles are linear forms in x with L1-normalized rows and layer multiplier m_l=1+0.2 l (capped).

    No mid-circuit measurements are used and the implementation is qubit-count agnostic.
    """

    def __init__(
        self,
        n_qubits: int,
        L: Optional[int] = None,
        rho: Optional[float] = None,
        theta_safe_z: float = 0.9,
        theta_safe_y: float = 0.7,
        theta_safe_echo: float = 0.6,
        theta_safe_par: float = 0.35,
        R_par: int = 5,
    ) -> None:
        """Initialize the feature map with deterministic presets.

        Args:
            n_qubits (int): number of physical qubits (wires).
            L (Optional[int], optional): circuit depth (layers). If None, preset is chosen by n_qubits.
            rho (Optional[float], optional): E2 chord density in [0,1]. If None, preset is chosen by n_qubits.
            theta_safe_z (float, optional): base safety for Z-channel uploads. Defaults to 0.9.
            theta_safe_y (float, optional): base safety for Y-channel uploads. Defaults to 0.7.
            theta_safe_echo (float, optional): base safety for echo uploads (X/Y). Defaults to 0.6.
            theta_safe_par (float, optional): safety for parity block RZ uploads. Defaults to 0.35.
            R_par (int, optional): every R_par layers use one size-4 parity block instead of size-3. Defaults to 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)

        # canonical constants
        self._n0: int = 16  # logical qubits
        self._d_default: int = 80  # expected input dimension (PCA80)
        self._alpha: int = 17  # coprime with 80
        self._beta: int = 31
        # five scales and corresponding ϕ_s (all coprime with 80)
        self._S_set: Tuple[int, ...] = (1, 2, 3, 5, 8)
        self._phi_list: Tuple[int, ...] = (7, 11, 13, 23, 29)

        # LCG for twirl assignment (mod 1021) and mapping to {I,H,HS}
        self._a_t: int = 5
        self._b_t: int = 7
        self._c_t: int = 11
        self._M_t: int = 1021

        # safety scales and layer cap
        self.theta_safe_z: float = float(theta_safe_z)
        self.theta_safe_y: float = float(theta_safe_y)
        self.theta_safe_echo: float = float(theta_safe_echo)
        self.theta_safe_par: float = float(theta_safe_par)
        self.R_par: int = int(R_par)
        self._m_cap: float = 2.2  # cap for m_l

        # presets based on n_qubits
        if L is None or rho is None:
            if self.n_qubits <= 12:
                L_p, rho_p = 6, 0.0
            elif self.n_qubits <= 20:
                L_p, rho_p = 6, 1.0
            else:
                L_p, rho_p = 4, max(0.0, np.log2(max(2, self.n_qubits)) / 4.0)
            if L is None:
                L = L_p
            if rho is None:
                rho = rho_p
        self.L: int = int(L)
        self.rho: float = float(np.clip(rho, 0.0, 1.0))

        # cache for per-dimension row templates (lazy)
        self._row_cache: Dict[int, Dict[str, object]] = {}

    # ---------------------------
    # helpers: indices and rows
    # ---------------------------
    def _r_index(self, d: int, l: int, q_log: int, s_idx: int, tau: int) -> int:
        phi_s = self._phi_list[s_idx % len(self._phi_list)]
        return int((phi_s * l + self._alpha * q_log + self._beta * tau) % d)

    def _row_vector_sum(
        self,
        d: int,
        l: int,
        q_log: int,
        tau_list: Tuple[int, ...],
        use_scales: Tuple[int, ...],
    ) -> np.ndarray:
        # Deterministic signed multi-hot vector built from r_{l,q_log,s,tau}
        u = np.zeros(d, dtype=np.float64)
        for s_i, _s_val in enumerate(use_scales):
            for tau in tau_list:
                idx = self._r_index(d=d, l=l, q_log=q_log, s_idx=s_i, tau=tau)
                sign = 1.0 if ((l + q_log + s_i + tau) % 2 == 0) else -1.0
                u[idx] += sign
        return u

    def _aggregate_phys_row(
        self,
        d: int,
        l: int,
        q_phys: int,
        tau_list: Tuple[int, ...],
        use_scales: Tuple[int, ...],
    ) -> np.ndarray:
        # Fold canonical logical rows onto physical wire q_phys deterministically
        n_active = min(self.n_qubits, self._n0)
        u_sum = np.zeros(d, dtype=np.float64)
        if n_active <= 0:
            return u_sum
        if self.n_qubits < self._n0:
            # fold: all q_log congruent to q_phys mod n_active
            for q_log in range(self._n0):
                if (q_log % n_active) == q_phys:
                    u_sum += self._row_vector_sum(d=d, l=l, q_log=q_log, tau_list=tau_list, use_scales=use_scales)
        else:
            # direct map for q_phys< n0, idle otherwise
            if q_phys < self._n0:
                u_sum = self._row_vector_sum(d=d, l=l, q_log=q_phys, tau_list=tau_list, use_scales=use_scales)
        return u_sum

    @staticmethod
    def _angle_from_row(u: np.ndarray, x: np.ndarray, base_scale: float, m_l: float) -> float:
        # L1-normalize row for deterministic safety
        L1 = float(np.sum(np.abs(u)))
        if L1 == 0.0:
            return 0.0
        s_u = base_scale / L1
        val = float(np.dot(u, x))
        m_eff = float(min(m_l, 2.2))
        return m_eff * s_u * val

    # ---------------------------
    # helpers: entanglers and parity
    # ---------------------------
    def _E1_ring(self, n_active: int) -> None:
        for i in range(n_active):
            j = (i + 1) % n_active
            qml.CZ(wires=[i, j])

    def _E2_chords_edges(self, n_active: int, layer: int) -> List[Tuple[int, int]]:
        if n_active <= 1 or self.rho <= 0.0:
            return []
        D = (n_active // 3, (2 * n_active) // 3, max(1, n_active // 5))
        delta = D[layer % len(D)]
        edges = [(q, (q + delta) % n_active) for q in range(n_active)]
        k = int(np.floor(self.rho * n_active))
        return edges[:k] if k < len(edges) else edges

    @staticmethod
    def _greedy_color_edges(n: int, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        # simple greedy edge coloring: partition into conflict-free batches
        colors: List[List[Tuple[int, int]]] = []
        for (u, v) in sorted(edges, key=lambda e: min(e[0], e[1])):
            placed = False
            for bucket in colors:
                if all((u not in e and v not in e) for edge in bucket for e in edge):  # type: ignore
                    bucket.append((u, v))
                    placed = True
                    break
            if not placed:
                colors.append([(u, v)])
        return colors

    def _apply_E2(self, n_active: int, layer: int) -> None:
        edges = self._E2_chords_edges(n_active=n_active, layer=layer)
        if not edges:
            return
        # conservatively apply sequentially (deterministic). Coloring logic kept simple for clarity.
        for (u, v) in edges:
            qml.CZ(wires=[u, v])

    def _apply_parity_block(self, wires_block: List[int], angle: float) -> None:
        if len(wires_block) <= 1:
            if len(wires_block) == 1 and angle != 0.0:
                qml.RZ(phi=angle, wires=wires_block[0])
            return
        target = wires_block[0]
        # compute parity onto target
        for w in wires_block[1:]:
            qml.CNOT(wires=[w, target])
        qml.RZ(phi=angle, wires=target)
        # uncompute
        for w in reversed(wires_block[1:]):
            qml.CNOT(wires=[w, target])

    def _parity_blocks_for_layer(self, n_active: int, layer: int) -> List[List[int]]:
        blocks: List[List[int]] = []
        if n_active <= 2:
            return blocks
        b = 2  # up to two blocks per layer for small/medium presets
        size_main = 4 if (self.R_par > 0 and (layer % self.R_par) == 0) else 3
        used = set()
        starts = [int((3 * layer + 5 * k) % n_active) for k in range(4)]
        for s in starts:
            if len(blocks) >= b:
                break
            # find next non-overlapping start
            base = s
            for _ in range(n_active):
                block = [(base + t) % n_active for t in range(size_main)]
                if all(q not in used for q in block):
                    blocks.append(block)
                    used.update(block)
                    break
                base = (base + 1) % n_active
        return blocks

    # ---------------------------
    # helpers: twirl and conjugation
    # ---------------------------
    def _twirl_gate_kind(self, l: int, q_log: int, s_idx: int) -> int:
        t = (self._a_t * l + self._b_t * q_log + self._c_t * s_idx) % self._M_t
        return int(t % 3)  # 0->I, 1->H, 2->HS

    def _apply_conjugated_RZ(self, wire: int, theta: float, l: int, q_log: int) -> None:
        # choose s_idx deterministically
        s_idx = (l + q_log) % len(self._S_set)
        kind = self._twirl_gate_kind(l=l, q_log=q_log, s_idx=s_idx)
        if kind == 0:  # I
            qml.RZ(phi=theta, wires=wire)
        elif kind == 1:  # H
            qml.H(wires=wire)
            qml.RZ(phi=theta, wires=wire)
            qml.H(wires=wire)
        else:  # HS (apply S after H), so B^dag = S^dag H
            qml.adjoint(qml.S)(wires=wire)
            qml.H(wires=wire)
            qml.RZ(phi=theta, wires=wire)
            qml.H(wires=wire)
            qml.S(wires=wire)

    # ---------------------------
    # feature map circuit
    # ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if qml is None:
            raise RuntimeError("PennyLane is required to build the circuit.")

        x = np.asarray(x, dtype=np.float64)
        d = int(x.shape[0])
        if d <= 0:
            return

        n_active = min(self.n_qubits, self._n0)
        if n_active <= 0:
            return

        # Per-layer build
        for l in range(1, self.L + 1):
            m_l = 1.0 + 0.2 * float(l)
            if m_l > self._m_cap:
                m_l = self._m_cap

            # Parity blocks (two per layer; size-4 every R_par layers)
            blocks = self._parity_blocks_for_layer(n_active=n_active, layer=l)
            for bi, block in enumerate(blocks):
                # Build deterministic parity upload row for the block
                # Map to a canonical logical representative (first wire of block)
                q_phys_anchor = block[0]
                # use tau pattern dependent on block id and layer
                tau_list_par = (4 + (bi % 2), 6 + (l % 2))
                u_par = self._aggregate_phys_row(
                    d=d, l=l, q_phys=q_phys_anchor, tau_list=tau_list_par, use_scales=self._S_set
                )
                theta_par = self._angle_from_row(u=u_par, x=x, base_scale=self.theta_safe_par, m_l=m_l)
                self._apply_parity_block(wires_block=block, angle=theta_par)

            # Y-channel uploads on each active wire
            for q in range(n_active):
                u_y = self._aggregate_phys_row(
                    d=d, l=l, q_phys=q, tau_list=(2, 3), use_scales=self._S_set
                )
                theta_y = self._angle_from_row(u=u_y, x=x, base_scale=self.theta_safe_y, m_l=m_l)
                if theta_y != 0.0:
                    qml.RY(phi=theta_y, wires=q)

            # Conjugated Z uploads per wire (with twirl {I,H,HS})
            for q in range(n_active):
                # determine logical index representative for twirl
                if self.n_qubits < self._n0:
                    # pick smallest logical index mapped to q
                    q_logs = [ql for ql in range(self._n0) if (ql % n_active) == q]
                    q_log_rep = q_logs[0]
                else:
                    q_log_rep = q  # direct map
                u_z = self._aggregate_phys_row(
                    d=d, l=l, q_phys=q, tau_list=(0, 1), use_scales=self._S_set
                )
                theta_z = self._angle_from_row(u=u_z, x=x, base_scale=self.theta_safe_z, m_l=m_l)
                if theta_z != 0.0:
                    self._apply_conjugated_RZ(wire=q, theta=theta_z, l=l, q_log=q_log_rep)

            # Echo/effective additional uploads interleaved with entanglers
            if (l % 2) == 0:
                # even: E2 -> RX echo -> E1
                self._apply_E2(n_active=n_active, layer=l)
                for q in range(n_active):
                    u_e1 = self._aggregate_phys_row(
                        d=d, l=l, q_phys=q, tau_list=(5,), use_scales=self._S_set
                    )
                    theta_x = self._angle_from_row(u=u_e1, x=x, base_scale=self.theta_safe_echo, m_l=m_l)
                    if theta_x != 0.0:
                        qml.RX(phi=theta_x, wires=q)
                self._E1_ring(n_active=n_active)
            else:
                # odd: E1 -> RY echo -> E2
                self._E1_ring(n_active=n_active)
                for q in range(n_active):
                    u_e2 = self._aggregate_phys_row(
                        d=d, l=l, q_phys=q, tau_list=(7,), use_scales=self._S_set
                    )
                    theta_y2 = self._angle_from_row(u=u_e2, x=x, base_scale=self.theta_safe_echo, m_l=m_l)
                    if theta_y2 != 0.0:
                        qml.RY(phi=theta_y2, wires=q)
                self._apply_E2(n_active=n_active, layer=l)

        # Physical wires beyond n_active remain idle by design (canonical mapping).
