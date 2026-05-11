from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress deprecated NumPy 2.0 __array_wrap__ warnings
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__.*return_scalar.*",
)


class S2BE2JPGCRUPTmaxLite(BaseVQEAnsatz):
    """S2-BE-2J-PG-CRU-PTmaxLite (Conservative-Scheduler & Symmetry-Verified, lite build).

    Deterministic, connectivity-agnostic implementation of the PT-echoed, double-Jastrow CRU ansatz.
    The design uses commuting diagonal evolutions implemented with Z and ZZ phases, shallow mixers,
    and a conservative rank fallback based on a routed-depth estimate. Defaults target high
    accuracy while keeping depth within budget on 2D-nearest-neighbor.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Default: 2
        m_max (int | None, optional): requested number of CRU ranks; if None, set by N. Default: None
        lam_pt (float, optional): echo scaling (0<lambda<1). Default: 0.5
        eps_loc (float, optional): locality truncation mass drop for u-vectors (retain >= 1-eps_loc). Default: 1e-4
        pair_topology (str, optional): topology for cross N N terms: 'ring' or 'full'. Default: 'ring'
        tiny_phase_trunc (float, optional): magnitude threshold to drop tiny phases. Default: 1e-10
        # Conservative 2D scheduling estimator (deterministic)
        conservative_2d (bool, optional): enable conservative depth fallback. Default: True
        bits_precision (int, optional): logical precision proxy b for cost model. Default: 12
        D_target (int, optional): target routed depth budget (CX layers). Default: 500
        cx_alpha (float, optional): per-rank CX constant alpha in C_rank=alpha*N*b. Default: 2.0
        cx_concurrency (float, optional): effective concurrency c_cx on 2D grid. Default: 0.33
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        m_max: int | None = None,
        lam_pt: float = 0.5,
        eps_loc: float = 1e-4,
        pair_topology: str = "ring",
        tiny_phase_trunc: float = 1e-10,
        conservative_2d: bool = True,
        bits_precision: int = 12,
        D_target: int = 500,
        cx_alpha: float = 2.0,
        cx_concurrency: float = 0.33,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L = max(1, int(L))
        self.lam_pt = float(lam_pt)
        self.eps_loc = float(eps_loc)
        self.pair_topology = pair_topology if pair_topology in ("ring", "full") else "ring"
        self.tiny_phase_trunc = float(tiny_phase_trunc)

        # Conservative estimator settings
        self.conservative_2d = bool(conservative_2d)
        self.bits_precision = int(bits_precision)
        self.D_target = int(D_target)
        self.cx_alpha = float(cx_alpha)
        self.cx_concurrency = float(cx_concurrency)

        # Determine default m_max if None (conservative rule)
        if m_max is None:
            self.m_requested = 1 if self.n_qubits >= 12 else 2
        else:
            self.m_requested = max(1, int(m_max))

        # Deterministic depth estimate and fallback to choose active m
        self.m = self._deterministic_rank_choice(
            n=self.n_qubits,
            L=self.L,
            m_req=self.m_requested,
            b=self.bits_precision,
            D_target=self.D_target,
            alpha=self.cx_alpha,
            c_cx=self.cx_concurrency,
        )

        # Build u^{(k)} directions (size n_qubits each) with locality truncation
        self._u_dirs: List[qml.numpy.ndarray] = self._build_u_basis(
            n=self.n_qubits, m=self.m, eps_loc=self.eps_loc
        )

        # Precompute cross edges and weights
        self._cross_edges = self._build_cross_edges(self.n_qubits, self.pair_topology)
        self._cross_weights = {(i, j): 1.0 for (i, j) in self._cross_edges}

        # Parameter layout per layer (PTmaxLite):
        # [gammaA, kappa, gammaB, zeta, chi, s] + [theta1_k]*m + [theta2_k]*m
        self._per_layer_scalars = 6
        self._per_layer_thetas = 2 * self.m
        self._per_layer = self._per_layer_scalars + self._per_layer_thetas

        # Total parameters
        self.n_params = self.L * self._per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-PG-CRU-PTmaxLite ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        # 1) Prepare Hartree-Fock reference as computational basis
        occ = self._active_electrons_clipped()
        if occ > 0:
            bitstring = qml.numpy.zeros(self.n_qubits, dtype=int)
            bitstring[: min(occ, self.n_qubits)] = 1
            qml.BasisState(state=bitstring, wires=range(self.n_qubits))

        # 2) Layered construction
        for layer in range(self.L):
            base = layer * self._per_layer
            gammaA = params[base + 0]
            kappa = params[base + 1]
            gammaB = params[base + 2]
            zeta = params[base + 3]
            chi = params[base + 4]
            s = params[base + 5]
            th1_start = base + self._per_layer_scalars
            th2_start = th1_start + self.m

            # U_mixA
            self._apply_mixerA(gamma=gammaA)

            # U_PT(kappa): conservative nearest-neighbor CRX ladder
            self._apply_PT(kappa=kappa)

            # First CRU bank
            for k in range(self.m):
                theta_1k = params[th1_start + k]
                if qml.math.abs(theta_1k) > self.tiny_phase_trunc:
                    self._apply_cru(theta=theta_1k, u_vec=self._u_dirs[k])

            # U_PT(-lambda * kappa)
            self._apply_PT(kappa=-(self.lam_pt * kappa))

            # U_mixB
            self._apply_mixerB(gamma=gammaB)

            # Diagonal Jastrow on-site: exp(-i zeta sum (n-1)^2)
            self._apply_jastrow(zeta=zeta)

            # Cross N N interactions
            if qml.math.abs(chi) > self.tiny_phase_trunc and len(self._cross_edges) > 0:
                self._apply_cross(chi=chi)

            # Twist, second CRU bank, inverse twist
            self._apply_twist(s=s)
            for k in range(self.m):
                theta_2k = params[th2_start + k]
                if qml.math.abs(theta_2k) > self.tiny_phase_trunc:
                    self._apply_cru(theta=theta_2k, u_vec=self._u_dirs[k])
            self._apply_twist(s=-s)

    # ------------------------ helpers ------------------------
    def _active_electrons_clipped(self) -> int:
        # prefer active electrons if available; else total electrons
        ne = 0
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
            ne = ne_act
        except Exception:
            ne = 0
        if ne <= 0:
            try:
                ne = int(self.hamiltonian.get_electrons())
            except Exception:
                ne = 0
        return int(max(0, min(ne, self.n_qubits)))

    def _build_cross_edges(self, n: int, topo: str) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        if topo == "full":
            return [(i, j) for i in range(n) for j in range(i + 1, n)]
        # ring topology
        return [(i, (i + 1) % n) for i in range(n)]

    def _build_u_basis(self, n: int, m: int, eps_loc: float) -> List[qml.numpy.ndarray]:
        # Deterministic orthogonal sine modes with optional locality truncation
        u_dirs: List[qml.numpy.ndarray] = []
        if n <= 0:
            return u_dirs
        p = qml.numpy.arange(1, n + 1, dtype=float)
        for k in range(1, m + 1):
            vec = qml.numpy.sin(qml.numpy.pi * k * p / (n + 1))
            vec = vec / (qml.numpy.linalg.norm(vec) + 1e-12)
            if n > 1 and eps_loc > 0.0:
                # keep largest entries until cumulative mass >= 1 - eps_loc
                order = qml.numpy.argsort(qml.numpy.abs(vec))[::-1]
                v2 = (qml.numpy.abs(vec) ** 2)[order]
                csum = qml.numpy.cumsum(v2)
                cutoff_idx = int(qml.numpy.searchsorted(csum, 1.0 - eps_loc)) + 1
                keep_idx = set(order[:cutoff_idx].tolist())
                mask = qml.numpy.array([1.0 if i in keep_idx else 0.0 for i in range(n)], dtype=float)
                vec = vec * mask
                vec = vec / (qml.numpy.linalg.norm(vec) + 1e-12)
            u_dirs.append(vec)
        return u_dirs

    def _deterministic_rank_choice(
        self, n: int, L: int, m_req: int, b: int, D_target: int, alpha: float, c_cx: float
    ) -> int:
        if not self.conservative_2d or n <= 1:
            return max(1, m_req)
        # Conservative depth model
        def depth_for(m_val: int) -> int:
            C_rank = alpha * n * b  # CX per rank
            C_total = C_rank * (2 * m_val)  # two banks per layer
            N_eff = max(1, int(c_cx * n))
            D_j = (C_total + N_eff - 1) // N_eff
            D_transport = 120
            D_layer = D_j + D_transport
            return int(L * D_layer)

        m_active = max(1, m_req)
        while m_active > 1 and depth_for(m_active) > D_target:
            m_active -= 1
        return m_active

    # ---- Gate building blocks ----
    def _apply_mixerA(self, gamma: float) -> None:
        if self.n_qubits == 0:
            return
        # on-site RX and ring CRX for mild entanglement
        for w in range(self.n_qubits):
            qml.RX(phi=0.5 * gamma, wires=w)
        if self.n_qubits > 1 and qml.math.abs(gamma) > self.tiny_phase_trunc:
            for i in range(self.n_qubits):
                j = (i + 1) % self.n_qubits
                qml.CRX(phi=gamma, wires=[i, j])

    def _apply_mixerB(self, gamma: float) -> None:
        if self.n_qubits <= 1 or qml.math.abs(gamma) <= self.tiny_phase_trunc:
            return
        for i in range(self.n_qubits):
            j = (i - 1) % self.n_qubits
            qml.CRX(phi=gamma, wires=[i, j])

    def _apply_PT(self, kappa: float) -> None:
        if self.n_qubits <= 1 or qml.math.abs(kappa) <= self.tiny_phase_trunc:
            return
        for i in range(self.n_qubits - 1):
            qml.CRX(phi=kappa, wires=[i, i + 1])

    def _apply_jastrow(self, zeta: float) -> None:
        # exp(-i zeta (n-1)^2) = global * exp(+i zeta n) => RZ(+zeta)
        if qml.math.abs(zeta) <= self.tiny_phase_trunc:
            return
        for w in range(self.n_qubits):
            qml.RZ(phi=zeta, wires=w)

    def _zz_phase_via_cnot(self, ctrl: int, targ: int, phi: float) -> None:
        # Implements exp(-i (phi/2) Z_c Z_t) via CX-RZ-CX with RZ(phi)
        qml.CNOT(wires=[ctrl, targ])
        qml.RZ(phi=phi, wires=targ)
        qml.CNOT(wires=[ctrl, targ])

    def _apply_np(self, A: float, wire: int) -> None:
        # exp(-i A n) = global * RZ(-A)
        if qml.math.abs(A) <= self.tiny_phase_trunc:
            return
        qml.RZ(phi=-A, wires=wire)

    def _apply_npnp(self, B: float, p: int, q: int) -> None:
        # exp(-i B n_p n_q) = global * RZ(-B/2)_p * RZ(-B/2)_q * exp(-i (B/4) Z_p Z_q)
        if qml.math.abs(B) <= self.tiny_phase_trunc:
            return
        qml.RZ(phi=-(B / 2.0), wires=p)
        qml.RZ(phi=-(B / 2.0), wires=q)
        self._zz_phase_via_cnot(ctrl=p, targ=q, phi=(B / 2.0))

    def _apply_cru(self, theta: float, u_vec: qml.numpy.ndarray) -> None:
        if qml.math.abs(theta) <= self.tiny_phase_trunc or self.n_qubits == 0:
            return
        # one-body: exp(-i theta sum u_p^2 n_p)
        for p in range(self.n_qubits):
            up = float(u_vec[p])
            if abs(up) <= self.tiny_phase_trunc:
                continue
            self._apply_np(A=theta * (up * up), wire=p)
        # two-body: exp(-i 2 theta sum_{p<q} u_p u_q n_p n_q)
        for p in range(self.n_qubits):
            up = float(u_vec[p])
            if abs(up) <= self.tiny_phase_trunc:
                continue
            for q in range(p + 1, self.n_qubits):
                uq = float(u_vec[q])
                if abs(uq) <= self.tiny_phase_trunc:
                    continue
                self._apply_npnp(B=2.0 * theta * up * uq, p=p, q=q)

    def _apply_cross(self, chi: float) -> None:
        for (i, j) in self._cross_edges:
            wij = float(self._cross_weights[(i, j)])
            self._apply_npnp(B=chi * wij, p=i, q=j)

    def _apply_twist(self, s: float) -> None:
        if qml.math.abs(s) <= self.tiny_phase_trunc:
            return
        for w in range(self.n_qubits):
            qml.RX(phi=s, wires=w)
