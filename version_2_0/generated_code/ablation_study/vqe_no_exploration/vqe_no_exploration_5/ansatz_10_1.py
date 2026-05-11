from typing import cast, List

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JCRUXCLoc(BaseVQEAnsatz):
    r"""S2-BE-2J-CRU-XCLoc ansatz (Routing-aware CRU with locality-aware directions).

    Hyperparameters are chosen to give a strong diagonal-correlation backbone with mild
    mixers, suitable as a high-accuracy default while remaining device-agnostic.

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Defaults to 2.
        m_max (int, optional): number of CRU ranks. Defaults to 4.
        lam_pt (float, optional): echo scale 0<lam_pt<1 for partial time-reversal. Defaults to 0.5.
        eps_loc (float, optional): locality truncation on u-vectors (retain >= 1-eps_loc L2 mass). Defaults to 1e-4.
        pair_topology (str, optional): cross-interaction topology: 'ring' or 'full'. Defaults to 'ring'.
        tiny_phase_trunc (float, optional): drop very small phases for gate pruning. Defaults to 1e-10.

    Notes:
        - Number operator used per spin-orbital qubit: n_j = (I - Z_j)/2.
        - e^{-i theta (\sum_p u_p n_p)^2} implemented exactly via commuting Z, ZZ phases.
        - HF reference state prepared from electron count (active if available).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        m_max: int = 4,
        lam_pt: float = 0.5,
        eps_loc: float = 1e-4,
        pair_topology: str = "ring",
        tiny_phase_trunc: float = 1e-10,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # hyperparameters
        self.L = max(1, int(L))
        self.m_max = max(1, int(m_max))
        self.lam_pt = float(lam_pt)
        self.eps_loc = float(eps_loc)
        self.pair_topology = pair_topology if pair_topology in ("ring", "full") else "ring"
        self.tiny_phase_trunc = float(tiny_phase_trunc)

        # build locality-aware CRU directions u^{(k)} (size n_qubits each), normalized
        self._u_dirs: List[qml.numpy.ndarray] = self._build_u_basis(self.n_qubits, self.m_max, self.eps_loc)

        # precompute cross edges and weights
        self._cross_edges = self._build_cross_edges(self.n_qubits, self.pair_topology)
        self._cross_weights = {(i, j): 1.0 for (i, j) in self._cross_edges}

        # parameter layout per layer:
        # [gammaA, epsilon, kappa, gammaB, zeta, chi, s] + [theta1_k]*m_max + [theta2_k]*m_max
        per_layer_scalars = 7
        per_layer_thetas = 2 * self.m_max
        self._per_layer = per_layer_scalars + per_layer_thetas

        # global alphas (rank mixers): [alpha_k]*m_max
        self._alphas = self.m_max

        self.n_params = self.L * self._per_layer + self._alphas

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-CRU-XCLoc ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # 1) Prepare HF reference in computational basis (first n_occ spin orbitals occupied)
        occ = self._active_electrons_clipped()
        if occ > 0:
            bitstring = qml.numpy.zeros(self.n_qubits, dtype=int)
            bitstring[: min(occ, self.n_qubits)] = 1
            qml.BasisState(state=bitstring, wires=range(self.n_qubits))

        # 2) Decode global rank-mixing alphas
        alpha_start = self.L * self._per_layer
        alpha_vals = [0.0] * self.m_max
        for k in range(self.m_max):
            alpha_vals[k] = params[alpha_start + k]

        # 3) Build mixed CRU directions \tilde u^{(k)} = cos(a_k) u^{(k)} + sin(a_k) u^{(k+1)}
        mixed_dirs: List[qml.numpy.ndarray] = []
        for k in range(self.m_max):
            u_k = self._u_dirs[k]
            u_next = self._u_dirs[(k + 1) % self.m_max]
            ak = alpha_vals[k]
            mixed = qml.numpy.cos(ak) * u_k + qml.numpy.sin(ak) * u_next
            # renormalize and optionally truncate tiny components
            norm = qml.numpy.linalg.norm(mixed) + 1e-12
            mixed = mixed / norm
            mixed_dirs.append(mixed)

        # 4) Layered structure
        for layer in range(self.L):
            base = layer * self._per_layer
            gammaA = params[base + 0]
            epsilon = params[base + 1]
            kappa = params[base + 2]
            gammaB = params[base + 3]
            zeta = params[base + 4]
            chi = params[base + 5]
            s = params[base + 6]
            th1_start = base + 7
            th2_start = th1_start + self.m_max

            # U_mixA
            self._apply_mixerA(gamma=gammaA)

            # PT-echo kicker around the leading CRU direction u^{(1)} (index 0 in mixed_dirs)
            self._apply_PT(kappa=kappa)
            self._apply_cru(theta=epsilon, u_vec=mixed_dirs[0])
            self._apply_PT(kappa=-kappa)
            self._apply_cru(theta=-epsilon, u_vec=mixed_dirs[0])

            # U_PT({kappa}) then rank bank 1
            self._apply_PT(kappa=kappa)
            for k in range(self.m_max):
                theta_1k = params[th1_start + k]
                if abs(theta_1k) > self.tiny_phase_trunc:
                    self._apply_cru(theta=theta_1k, u_vec=mixed_dirs[k])

            # U_PT(-lam * {kappa})
            self._apply_PT(kappa=-(self.lam_pt * kappa))

            # U_mixB
            self._apply_mixerB(gamma=gammaB)

            # Diagonal Jastrow: e^{-i zeta sum (n_j - 1)^2} = const * e^{+i zeta sum n_j}
            self._apply_jastrow(zeta=zeta)

            # Cross N N interactions on chosen topology
            if abs(chi) > self.tiny_phase_trunc and len(self._cross_edges) > 0:
                self._apply_cross(chi=chi)

            # Twist, second CRU bank, and twist^dagger
            self._apply_twist(s=s)
            for k in range(self.m_max):
                theta_2k = params[th2_start + k]
                if abs(theta_2k) > self.tiny_phase_trunc:
                    self._apply_cru(theta=theta_2k, u_vec=mixed_dirs[k])
            self._apply_twist(s=-s)

    # ------------------------ helpers ------------------------
    def _active_electrons_clipped(self) -> int:
        # prefer active electrons if provided (>0), else total electrons
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
        except Exception:  # pragma: no cover (defensive)
            ne_act = 0
        try:
            ne_tot = int(self.hamiltonian.get_electrons())
        except Exception:  # pragma: no cover
            ne_tot = 0
        ne = ne_act if ne_act > 0 else ne_tot
        if ne <= 0:
            return 0
        return int(min(ne, self.n_qubits))

    def _build_cross_edges(self, n: int, topo: str) -> List[tuple]:
        if n < 2:
            return []
        if topo == "full":
            return [(i, j) for i in range(n) for j in range(i + 1, n)]
        # ring
        return [(i, (i + 1) % n) for i in range(n)]

    def _build_u_basis(self, n: int, m: int, eps_loc: float) -> List[qml.numpy.ndarray]:
        # Use orthogonal sine modes (DVR-like), then locality truncation to keep >=1-eps_loc energy
        u_dirs: List[qml.numpy.ndarray] = []
        for k in range(1, m + 1):
            # sine mode index k: u_p = sin(pi * k * (p+1)/(n+1))
            p = qml.numpy.arange(1, n + 1, dtype=float)
            vec = qml.numpy.sin(qml.numpy.pi * k * p / (n + 1))
            # normalize
            vec = vec / (qml.numpy.linalg.norm(vec) + 1e-12)
            # locality truncation by keeping largest entries until cumulative mass >= 1 - eps_loc
            if n > 1 and eps_loc > 0.0:
                idx = qml.numpy.argsort(qml.numpy.abs(vec))[::-1]
                v2 = (qml.numpy.abs(vec) ** 2)[idx]
                csum = qml.numpy.cumsum(v2)
                cutoff_idx = int(qml.numpy.searchsorted(csum, 1.0 - eps_loc)) + 1
                keep = idx[:cutoff_idx]
                mask = qml.numpy.zeros_like(vec)
                mask = mask.astype(float)
                mask = mask.at[keep].set(1.0) if hasattr(mask, "at") else qml.numpy.where(
                    qml.numpy.isin(qml.numpy.arange(n), keep), 1.0, 0.0
                )
                vec = vec * mask
                vec = vec / (qml.numpy.linalg.norm(vec) + 1e-12)
            u_dirs.append(vec)
        return u_dirs

    def _apply_mixerA(self, gamma: float) -> None:
        # hardware-efficient shallow entangler: ring CRX plus small on-site RX
        if self.n_qubits == 0:
            return
        for w in range(self.n_qubits):
            qml.RX(phi=0.5 * gamma, wires=w)
        if self.n_qubits > 1 and abs(gamma) > self.tiny_phase_trunc:
            for i in range(self.n_qubits):
                j = (i + 1) % self.n_qubits
                qml.CRX(phi=gamma, wires=[i, j])

    def _apply_mixerB(self, gamma: float) -> None:
        # complementary entangler orientation
        if self.n_qubits <= 1 or abs(gamma) <= self.tiny_phase_trunc:
            return
        for i in range(self.n_qubits):
            j = (i - 1) % self.n_qubits
            qml.CRX(phi=gamma, wires=[i, j])

    def _apply_PT(self, kappa: float) -> None:
        # PT unit: nearest-neighbor CRX ladder (inverse achieved by -kappa)
        if self.n_qubits <= 1 or abs(kappa) <= self.tiny_phase_trunc:
            return
        for i in range(self.n_qubits - 1):
            qml.CRX(phi=kappa, wires=[i, i + 1])

    def _apply_jastrow(self, zeta: float) -> None:
        # e^{-i zeta (n-1)^2} = const * e^{+i zeta n} => RZ( zeta ) on each qubit (global phase ignored)
        if abs(zeta) <= self.tiny_phase_trunc:
            return
        for w in range(self.n_qubits):
            qml.RZ(phi=zeta, wires=w)

    def _zz_phase_via_cnot(self, ctrl: int, targ: int, phi: float) -> None:
        # Implements exp(-i phi/2 Z_c Z_t) using CX-RZ-CX
        qml.CNOT(wires=[ctrl, targ])
        qml.RZ(phi=phi, wires=targ)
        qml.CNOT(wires=[ctrl, targ])

    def _apply_np(self, A: float, wire: int) -> None:
        # Implements exp(-i A n_wire) = global * RZ(-A)
        if abs(A) <= self.tiny_phase_trunc:
            return
        qml.RZ(phi=-A, wires=wire)

    def _apply_npnp(self, B: float, p: int, q: int) -> None:
        # Implements exp(-i B n_p n_q) exactly (up to global phase):
        # = exp(i B/4 Z_p) exp(i B/4 Z_q) exp(-i B/4 Z_p Z_q)
        if abs(B) <= self.tiny_phase_trunc:
            return
        qml.RZ(phi=-(B / 2.0), wires=p)  # exp(i B/4 Z_p)
        qml.RZ(phi=-(B / 2.0), wires=q)  # exp(i B/4 Z_q)
        self._zz_phase_via_cnot(ctrl=p, targ=q, phi=(B / 2.0))  # exp(-i (B/4) Z_p Z_q)

    def _apply_cru(self, theta: float, u_vec: qml.numpy.ndarray) -> None:
        # Apply exp(-i theta (sum_p u_p n_p)^2) = exp(-i theta sum u_p^2 n_p) * prod_{p<q} exp(-i 2 theta u_p u_q n_p n_q)
        if abs(theta) <= self.tiny_phase_trunc or self.n_qubits == 0:
            return
        # one-body contributions
        for p in range(self.n_qubits):
            up = u_vec[p]
            A_p = theta * (up * up)
            self._apply_np(A=A_p, wire=p)
        # two-body contributions
        for p in range(self.n_qubits):
            up = u_vec[p]
            if abs(up) <= self.tiny_phase_trunc:
                continue
            for q in range(p + 1, self.n_qubits):
                uq = u_vec[q]
                if abs(uq) <= self.tiny_phase_trunc:
                    continue
                B_pq = 2.0 * theta * up * uq
                self._apply_npnp(B=B_pq, p=p, q=q)

    def _apply_cross(self, chi: float) -> None:
        # Apply exp(-i chi sum_{(i,j)} w_{ij} n_i n_j)
        for (i, j) in self._cross_edges:
            wij = float(self._cross_weights[(i, j)])
            self._apply_npnp(B=chi * wij, p=i, q=j)

    def _apply_twist(self, s: float) -> None:
        if abs(s) <= self.tiny_phase_trunc:
            return
        for w in range(self.n_qubits):
            qml.RX(phi=s, wires=w)
