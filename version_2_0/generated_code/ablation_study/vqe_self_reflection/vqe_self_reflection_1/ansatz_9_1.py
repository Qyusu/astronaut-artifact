from typing import Dict, List, Optional, Tuple, Set, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class H2GuardedXYLockedHybridXEchoGJRingAnsatz(BaseVQEAnsatz):
    """H2-Guarded XY-Locked Hybrid-XEcho GJ-Ring (NOized + Pareto-Tuned) ansatz.

    This ansatz preserves particle number and S_z by using spin-preserving XY couplings
    and diagonal ZZ/Jastrow phases. It implements a palindromic echoed structure with
    a compact seed of untied exchanges, shared-parameter exchange layers, a spin-preserving
    ring (XEcho), geminal/Jastrow echo, and pair-Z phases. Topology is selected
    deterministically from spatial-orbital locality to be device-agnostic and scalable.

    Hyperparameters default to practical values suggested by the idea; all are independent
    of the number of qubits.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,  # echoed block depth (physics-informed default)
        w: int = 2,  # local window for additional seed edges (>=2)
        K_seed: int = 1,  # free edges per orbital cap (untied in seed)
        k_gem: int = 1,  # geminal partners per orbital cap
        deg_ex: int = 2,  # degree cap for untied exchanges
        pre_rotate: bool = True,  # apply Gaussian warm-start orbital rotations
        phi_givens: float = 0.15,  # Givens rotation angle between adjacent orbitals
        hyb_mode: Optional[str] = None,  # 'exp'|'bf' or None for auto (we choose 'exp' by default)
        hardware_aware_mode: bool = False,  # hooks for modular selection (kept deterministic here)
        n_inter: int = 3,  # inter-module edges cap if hardware_aware_mode
        alpha_mi: float = 0.10,  # MI proxy fraction (kept for API completeness)
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes strictly via allowed getters
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        # fall back consistent with JW: one qubit per spin orbital
        if self.n_qubits != n_spin_orb:
            # Prefer the Hamiltonian qubit count
            n_spin_orb = self.n_qubits
        self.n_spatial: int = max(1, n_spin_orb // 2)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.w: int = max(2, int(w))
        self.K_seed: int = max(0, int(K_seed))
        self.k_gem: int = max(0, int(k_gem))
        self.deg_ex: int = max(1, int(deg_ex))
        self.pre_rotate: bool = bool(pre_rotate)
        self.phi_givens: float = float(phi_givens)
        self.hardware_aware_mode: bool = bool(hardware_aware_mode)
        self.n_inter: int = max(0, int(n_inter))
        self.alpha_mi: float = float(alpha_mi)

        # Hybrid mode decision (deterministic default)
        if hyb_mode is None:
            self.hyb_mode: str = "exp"  # expander matching by default
        else:
            self.hyb_mode = hyb_mode if hyb_mode in {"exp", "bf"} else "exp"

        # Precompute deterministic topology sets on spatial orbital indices
        (
            self.M_odd,
            self.M_even,
            self.ring_edges,
            self.E_top,
            self.G_pairs,
            self.hyb_edges,
        ) = self._build_topology()

        # Parameter indexing layout
        # order: [s1, s2, free_edges..., ex_theta1, ex_theta2, lambda_ring, xi_pairZ, chi_jastrow,
        #         hyb_param(s), geminal_params...]
        self.param_index: Dict[str, object] = {}
        idx = 0
        self.param_index["s1"] = idx; idx += 1
        self.param_index["s2"] = idx; idx += 1

        self.free_edge_index: Dict[Tuple[int, int], int] = {}
        for e in self.E_top:
            self.free_edge_index[e] = idx
            idx += 1

        self.param_index["ex_theta1"] = idx; idx += 1
        self.param_index["ex_theta2"] = idx; idx += 1
        self.param_index["lambda_ring"] = idx; idx += 1
        self.param_index["xi_pairZ"] = idx; idx += 1
        self.param_index["chi_jastrow"] = idx; idx += 1

        if self.hyb_mode == "exp":
            self.param_index["phi_exp"] = idx; idx += 1
        else:  # 'bf' butterfly two shared angles
            self.param_index["psi1"] = idx; idx += 1
            self.param_index["psi2"] = idx; idx += 1

        self.gem_index: Dict[Tuple[int, int], int] = {}
        for g in self.G_pairs:
            self.gem_index[g] = idx
            idx += 1

        self.n_params: int = idx

    # ---------------------- Topology helpers ----------------------
    def _build_topology(
        self,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]], Set[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
        m = self.n_spatial
        # seed matchings (disjoint) over spatial orbitals
        M_odd: List[Tuple[int, int]] = []
        M_even: List[Tuple[int, int]] = []
        for p in range(0, m - 1, 2):
            M_odd.append((p, p + 1))
        for p in range(1, m - 1, 2):
            M_even.append((p, p + 1))

        # ring edges for echoing (wrap-around)
        ring_edges: List[Tuple[int, int]] = []
        if m >= 2:
            for p in range(m):
                q = (p + 1) % m
                if p < q:
                    ring_edges.append((p, q))

        # free untied exchanges E_top from local window up to degree cap
        E_top: Set[Tuple[int, int]] = set()
        degree: List[int] = [0] * m
        if self.K_seed > 0 and m >= 3:
            # candidates by increasing distance d up to window w
            for d in range(2, min(self.w, m - 1) + 1):
                for p in range(m):
                    q = (p + d) % m
                    a, b = (p, q) if p < q else (q, p)
                    if a == b:
                        continue
                    if (a, b) in E_top or (a, b) in ring_edges:
                        continue
                    if degree[a] < self.deg_ex and degree[b] < self.deg_ex:
                        # ensure per-orbital cap (approximate):
                        if degree[a] < self.K_seed and degree[b] < self.K_seed:
                            E_top.add((a, b))
                            degree[a] += 1
                            degree[b] += 1

        # geminal pairs G: choose disjoint neighbors first respecting k_gem
        G_pairs: List[Tuple[int, int]] = []
        if self.k_gem > 0 and m >= 2:
            gdeg: List[int] = [0] * m
            for (a, b) in ring_edges:
                if gdeg[a] < self.k_gem and gdeg[b] < self.k_gem:
                    G_pairs.append((a, b))
                    gdeg[a] += 1
                    gdeg[b] += 1

        # hybrid nonlocal edges
        hyb_edges: List[Tuple[int, int]] = []
        if m >= 4:
            if self.hyb_mode == "exp":
                # expander: pair approximately across graph diameter
                half = m // 2
                used: Set[int] = set()
                for p in range(m):
                    if p in used:
                        continue
                    q = (p + half) % m
                    if q == p or q in used:
                        continue
                    a, b = (p, q) if p < q else (q, p)
                    hyb_edges.append((a, b))
                    used.add(p)
                    used.add(q)
            else:
                # butterfly: two perfect matchings by stride
                stride1 = max(2, m // 3)
                stride2 = max(1, (m // 2) - 1)
                hyb_edges = self._matching_by_stride(m, stride1)
                hyb_edges += self._matching_by_stride(m, stride2)
        return M_odd, M_even, ring_edges, E_top, G_pairs, hyb_edges

    def _matching_by_stride(self, m: int, s: int) -> List[Tuple[int, int]]:
        seen: Set[int] = set()
        matching: List[Tuple[int, int]] = []
        if m < 2:
            return matching
        for p in range(m):
            if p in seen:
                continue
            q = (p + s) % m
            if q == p or q in seen:
                continue
            a, b = (p, q) if p < q else (q, p)
            if (a, b) not in matching:
                matching.append((a, b))
                seen.add(p)
                seen.add(q)
        return matching

    # ---------------------- Wire helpers ----------------------
    def _wa(self, p: int) -> int:
        # alpha wire for spatial orbital p
        return 2 * p

    def _wb(self, p: int) -> int:
        # beta wire for spatial orbital p
        return 2 * p + 1

    # ---------------------- Gate primitives ----------------------
    def _xy_pair(self, p: int, q: int, phi: float) -> None:
        # XY on both spins (IsingXY implements exp(i phi/4 (XX+YY)))
        if p == q:
            return
        qml.IsingXY(phi=phi, wires=[self._wa(p), self._wa(q)])
        qml.IsingXY(phi=phi, wires=[self._wb(p), self._wb(q)])

    def _pair_Z(self, p: int, phi: float) -> None:
        # ZZ between alpha and beta of same spatial orbital
        qml.IsingZZ(phi=phi, wires=[self._wa(p), self._wb(p)])

    def _jastrow_shell(self, chi: float) -> None:
        # simple locality-based Jastrow: ZZ between spatial neighbors (both spins)
        if self.n_spatial < 2:
            return
        for (a, b) in self.ring_edges:
            qml.IsingZZ(phi=chi, wires=[self._wa(a), self._wa(b)])
            qml.IsingZZ(phi=chi, wires=[self._wb(a), self._wb(b)])

    def _geminal_pair(self, p: int, q: int, theta: float) -> None:
        # Double excitation between spatial orbitals (p,q): wires [pα, pβ, qα, qβ]
        if p == q:
            return
        qml.DoubleExcitation(phi=theta, wires=[self._wa(p), self._wb(p), self._wa(q), self._wb(q)])

    # ---------------------- Composite units ----------------------
    def _U_seed(self, params: qml.numpy.ndarray) -> None:
        s1 = params[self.param_index["s1"]]
        s2 = params[self.param_index["s2"]]
        for (a, b) in self.M_odd:
            self._xy_pair(a, b, s1)
        for (a, b) in self.M_even:
            self._xy_pair(a, b, s2)
        for (a, b), idx in self.free_edge_index.items():
            theta = params[idx]
            self._xy_pair(a, b, theta)

    def _U_EX_shared(self, params: qml.numpy.ndarray, factor: float = 1.0) -> None:
        ex1 = params[self.param_index["ex_theta1"]] * factor
        ex2 = params[self.param_index["ex_theta2"]] * factor
        for (a, b) in self.M_odd:
            self._xy_pair(a, b, ex1)
        for (a, b) in self.M_even:
            self._xy_pair(a, b, ex2)

    def _U_SPB_ring(self, params: qml.numpy.ndarray, factor: float = 1.0) -> None:
        lam = params[self.param_index["lambda_ring"]] * factor
        for (a, b) in self.ring_edges:
            self._xy_pair(a, b, lam)

    def _U_pairZ(self, params: qml.numpy.ndarray) -> None:
        xi = params[self.param_index["xi_pairZ"]]
        for p in range(self.n_spatial):
            self._pair_Z(p, xi)

    def _U_J(self, params: qml.numpy.ndarray, factor: float = 1.0) -> None:
        chi = params[self.param_index["chi_jastrow"]] * factor
        self._jastrow_shell(chi)

    def _U_gem(self, params: qml.numpy.ndarray, factor: float = 1.0) -> None:
        for (a, b), idx in self.gem_index.items():
            theta = params[idx] * factor
            self._geminal_pair(a, b, theta)

    def _U_MGJ_echo(self, params: qml.numpy.ndarray) -> None:
        # U_MGJ(ϑ,χ) = U_gem(ϑ/2) U_J(χ/2) U_gem(-ϑ) U_J(χ/2) U_gem(ϑ/2)
        self._U_gem(params, factor=0.5)
        self._U_J(params, factor=0.5)
        self._U_gem(params, factor=-1.0)
        self._U_J(params, factor=0.5)
        self._U_gem(params, factor=0.5)

    def _U_hybrid(self, params: qml.numpy.ndarray) -> None:
        if not self.hyb_edges:
            return
        if self.hyb_mode == "exp":
            phi = params[self.param_index["phi_exp"]]
            for (a, b) in self.hyb_edges:
                self._xy_pair(a, b, phi)
        else:
            psi1 = params[self.param_index["psi1"]]
            psi2 = params[self.param_index["psi2"]]
            # split edges into two matchings if provided as concatenated list
            mid = len(self.hyb_edges) // 2
            for (a, b) in self.hyb_edges[:mid]:
                self._xy_pair(a, b, psi1)
            for (a, b) in self.hyb_edges[mid:]:
                self._xy_pair(a, b, psi2)

    def _U_XEcho(self, params: qml.numpy.ndarray) -> None:
        # U_XEcho = SPB(l/2) EX(Θ/2) SPB(-l) EX(Θ/2) SPB(l/2)
        self._U_SPB_ring(params, factor=0.5)
        self._U_EX_shared(params, factor=0.5)
        self._U_SPB_ring(params, factor=-1.0)
        self._U_EX_shared(params, factor=0.5)
        self._U_SPB_ring(params, factor=0.5)

    def _U_loc_gaussian(self) -> None:
        # Fermionic Gaussian warm start via nearest-neighbor OrbitalRotation
        if not self.pre_rotate or self.n_spatial < 2:
            return
        for (a, b) in self.ring_edges:
            # only apply to non-wrapping neighbors to keep depth minimal
            if (b - a) == 1:
                qml.OrbitalRotation(phi=self.phi_givens, wires=[self._wa(a), self._wb(a), self._wa(b), self._wb(b)])

    # ---------------------- Reference state ----------------------
    def _prepare_HF(self) -> None:
        e_tot = self.hamiltonian.get_electrons()
        n_alpha = (e_tot + 1) // 2
        n_beta = e_tot // 2
        n_alpha = min(n_alpha, self.n_spatial)
        n_beta = min(n_beta, self.n_spatial)
        # Occupy lowest spatial orbitals
        for p in range(n_alpha):
            qml.X(wires=self._wa(p))
        for p in range(n_beta):
            qml.X(wires=self._wb(p))

    # ---------------------- Public circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the H2-Guarded XY-Locked Hybrid-XEcho GJ-Ring ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # 0) Prepare HF reference
        self._prepare_HF()

        # 1) Optional local fermionic Gaussian warm start (NO warm start analog)
        self._U_loc_gaussian()

        # 2) Seed with shared locked XY and a compact set of untied free exchanges
        self._U_seed(params)

        # 3) Layered echoed blocks (shared parameters; palindromic to guard against noise)
        for _ in range(self.L):
            # Hybrid nonlocal layer (single shared angle choice)
            self._U_hybrid(params)
            # XEcho backbone (SPB ring echoed with shared exchanges)
            self._U_XEcho(params)
            # Pair-Z and MGJ echo
            self._U_pairZ(params)
            self._U_MGJ_echo(params)

        # No measurements here; measurement handled by the VQE driver
