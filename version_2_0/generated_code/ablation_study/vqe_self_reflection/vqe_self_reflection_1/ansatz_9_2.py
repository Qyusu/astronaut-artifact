from typing import Dict, List, Optional, Tuple, Set, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class PCH2GuardedXYLockedHybridXEchoGJRingRefinedAnsatz(BaseVQEAnsatz):
    """PC-H2-Guarded XY-Locked Hybrid-XEcho GJ-Ring (refined) ansatz.

    Palindromic echoed blocks with seed untied XY exchanges, shared exchange layers,
    hybrid nonlocal mixer, SPB ring echo, geminal-Jastrow micro-echo and Pair-Z.
    Parameters are shared per structure to keep trainables compact and scalable.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        w: int = 2,  # band width for U_BG and candidate window for seed edges
        K_seed: int = 1,  # untied seed edges per orbital cap
        k_gem: int = 1,  # geminal degree cap per orbital
        deg_ex: int = 2,  # degree cap for untied exchanges per orbital
        pre_rotate: bool = True,  # Gaussian warm start via local orbital rotations
        phi_givens: float = 0.18,  # small Givens warm-start angle (rad)
        hyb_mode: Optional[str] = None,  # 'exp'|'bf' or None for auto (default exp)
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes via allowed getters only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        if self.n_qubits != n_spin_orb:
            n_spin_orb = self.n_qubits
        self.n_spatial: int = max(1, n_spin_orb // 2)

        # Active electrons for H2-like safeguard
        self.n_elec_active: int = self.hamiltonian.get_active_electrons()
        if self.n_elec_active <= 0:
            # fall back to total electrons if active space not set
            self.n_elec_active = self.hamiltonian.get_electrons()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.w: int = max(2, int(w))
        self.K_seed: int = max(0, int(K_seed))
        self.k_gem_user: int = max(0, int(k_gem))
        self.deg_ex: int = max(1, int(deg_ex))
        self.pre_rotate: bool = bool(pre_rotate)
        self.phi_givens: float = float(phi_givens)
        if hyb_mode is None:
            self.hyb_mode: str = "exp"  # deterministic default
        else:
            self.hyb_mode = hyb_mode if hyb_mode in {"exp", "bf"} else "exp"

        # Shell count D for distance-binned sharing (bounded)
        self.D_shell: int = min(4, max(2, int(math.ceil(math.log2(max(2, self.n_spatial))))))

        # Two-electron safeguard (H2-like)
        self.h2_guard: bool = (self.n_elec_active == 2)

        # Build deterministic topology on spatial orbitals
        (
            self.M_odd,
            self.M_even,
            self.ring_edges,
            self.E_top,
            self.G_pairs,
            self.hyb_edges,
            self.gamma_bands,
            self.locals_sites,
        ) = self._build_topology()

        # Parameter indexing
        self.param_index: Dict[str, object] = {}
        idx = 0

        # Local phases per spatial orbital (shared across blocks)
        self.local_phase_index: List[int] = []
        for _p in self.locals_sites:
            self.local_phase_index.append(idx)
            idx += 1
        self.param_index["phi_loc_list_len"] = len(self.local_phase_index)

        # Banded Givens angles (shared per band)
        self.bg_index: Dict[int, int] = {}
        for d in self.gamma_bands:
            self.bg_index[d] = idx
            idx += 1

        # Seed shared matchings
        self.param_index["s1"] = idx; idx += 1
        self.param_index["s2"] = idx; idx += 1

        # Seed untied free exchanges
        self.free_edge_index: Dict[Tuple[int, int], int] = {}
        for e in sorted(self.E_top):
            self.free_edge_index[e] = idx
            idx += 1

        # Shared exchange angles (even/odd matchings)
        self.param_index["ex_theta1"] = idx; idx += 1
        self.param_index["ex_theta2"] = idx; idx += 1

        # SPB ring shared lambda (reused in echo and tail ring)
        if self.h2_guard:
            self.param_index["lambda_ring"] = None  # disabled in safeguard
        else:
            self.param_index["lambda_ring"] = idx; idx += 1

        # Pair-Z and Jastrow (global)
        self.param_index["xi_pairZ"] = idx; idx += 1
        self.param_index["chi_jastrow"] = idx; idx += 1

        # Hybrid nonlocal parameters
        if self.hyb_mode == "exp":
            self.param_index["phi_exp"] = idx; idx += 1
        else:  # butterfly
            self.param_index["psi1"] = idx; idx += 1
            self.param_index["psi2"] = idx; idx += 1

        # Geminal parameters per selected pair (shared per pair)
        self.gem_index: Dict[Tuple[int, int], int] = {}
        for g in self.G_pairs:
            self.gem_index[g] = idx
            idx += 1

        self.n_params: int = idx

    # ---------------------- Topology helpers ----------------------
    def _build_topology(
        self,
    ) -> Tuple[
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        Set[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[int],
        List[int],
    ]:
        m = self.n_spatial
        # Even/odd perfect matchings on spatial chain
        M_odd: List[Tuple[int, int]] = []
        M_even: List[Tuple[int, int]] = []
        for p in range(0, m - 1, 2):
            M_odd.append((p, p + 1))
        for p in range(1, m - 1, 2):
            M_even.append((p, p + 1))

        # Ring edges (nearest-neighbor with wrap); used for SPB and echo
        ring_edges: List[Tuple[int, int]] = []
        if m >= 2 and not self.h2_guard:
            for p in range(m):
                q = (p + 1) % m
                if p < q:
                    ring_edges.append((p, q))

        # Seed free edges by distance up to window w with degree caps
        E_top: Set[Tuple[int, int]] = set()
        if self.K_seed > 0 and m >= 3:
            degree = [0] * m
            for d in range(2, min(self.w, m - 1) + 1):
                for p in range(m):
                    q = (p + d) % m
                    a, b = (p, q) if p < q else (q, p)
                    if a == b:
                        continue
                    if (a, b) in E_top or (a, b) in ring_edges:
                        continue
                    if degree[a] < self.deg_ex and degree[b] < self.deg_ex:
                        if degree[a] < self.K_seed and degree[b] < self.K_seed:
                            E_top.add((a, b))
                            degree[a] += 1
                            degree[b] += 1

        # Geminal pairs selection
        G_pairs: List[Tuple[int, int]] = []
        if m >= 2:
            gcap = self.k_gem_user
            if self.h2_guard:
                # near-exact coverage for two-electron active space
                gcap = max(gcap, m - 1)
            gdeg = [0] * m
            # prefer short-range pairs first
            for d in range(1, m):
                for p in range(m):
                    q = (p + d) % m
                    a, b = (p, q) if p < q else (q, p)
                    if a == b:
                        continue
                    if (a, b) in G_pairs:
                        continue
                    if gdeg[a] < gcap and gdeg[b] < gcap:
                        G_pairs.append((a, b))
                        gdeg[a] += 1
                        gdeg[b] += 1

        # Hybrid nonlocal edges
        hyb_edges: List[Tuple[int, int]] = []
        if m >= 4:
            if self.hyb_mode == "exp":
                # expander: pair approximately across diameter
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
                # butterfly: two disjoint matchings by strides
                hyb_edges += self._matching_by_stride(m, max(2, m // 3))
                hyb_edges += self._matching_by_stride(m, max(1, (m // 2) - 1))

        # Banded Givens bands: d = 1..min(w-1, m-1)
        gamma_bands: List[int] = []
        for d in range(1, min(self.w, m - 1) + 1):
            gamma_bands.append(d)

        # Local phases per spatial orbital (always include all spatial sites)
        locals_sites: List[int] = list(range(m))

        return M_odd, M_even, ring_edges, E_top, G_pairs, hyb_edges, gamma_bands, locals_sites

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
        return 2 * p

    def _wb(self, p: int) -> int:
        return 2 * p + 1

    # ---------------------- Primitive gates ----------------------
    def _xy_pair(self, p: int, q: int, phi: float) -> None:
        if p == q:
            return
        qml.IsingXY(phi=phi, wires=[self._wa(p), self._wa(q)])
        qml.IsingXY(phi=phi, wires=[self._wb(p), self._wb(q)])

    def _pair_Z(self, p: int, phi: float) -> None:
        qml.IsingZZ(phi=phi, wires=[self._wa(p), self._wb(p)])

    # ---------------------- Composite units ----------------------
    def _U_loc(self, params: qml.numpy.ndarray) -> None:
        # Per-spatial-orbital local phase shifts (alpha/beta tied)
        for i, p in enumerate(self.locals_sites):
            phi = params[self.local_phase_index[i]]
            qml.PhaseShift(phi=phi, wires=self._wa(p))
            qml.PhaseShift(phi=phi, wires=self._wb(p))

    def _U_BG(self, params: qml.numpy.ndarray) -> None:
        # Banded spin-adapted orbital rotations shared per band
        for d, idx in self.bg_index.items():
            ang = params[idx]
            for p in range(self.n_spatial - d):
                a = p
                b = p + d
                qml.OrbitalRotation(phi=ang, wires=[self._wa(a), self._wb(a), self._wa(b), self._wb(b)])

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
        if self.h2_guard:
            return
        lam_idx = self.param_index["lambda_ring"]
        if lam_idx is None:
            return
        lam = params[lam_idx] * factor
        for (a, b) in self.ring_edges:
            self._xy_pair(a, b, lam)

    def _U_pairZ(self, params: qml.numpy.ndarray) -> None:
        xi = params[self.param_index["xi_pairZ"]]
        for p in range(self.n_spatial):
            self._pair_Z(p, xi)

    def _U_J(self, params: qml.numpy.ndarray, factor: float = 1.0) -> None:
        chi = params[self.param_index["chi_jastrow"]] * factor
        if self.n_spatial < 2:
            return
        for d in range(1, min(self.D_shell, self.n_spatial)):
            for p in range(self.n_spatial - d):
                a = p
                b = p + d
                qml.IsingZZ(phi=chi, wires=[self._wa(a), self._wa(b)])
                qml.IsingZZ(phi=chi, wires=[self._wb(a), self._wb(b)])

    def _U_gem(self, params: qml.numpy.ndarray, factor: float = 1.0) -> None:
        for (a, b), idx in self.gem_index.items():
            theta = params[idx] * factor
            qml.DoubleExcitation(phi=theta, wires=[self._wa(a), self._wb(a), self._wa(b), self._wb(b)])

    def _U_MGJ_echo(self, params: qml.numpy.ndarray) -> None:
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
            mid = len(self.hyb_edges) // 2
            for (a, b) in self.hyb_edges[:mid]:
                self._xy_pair(a, b, psi1)
            for (a, b) in self.hyb_edges[mid:]:
                self._xy_pair(a, b, psi2)

    def _U_XEcho(self, params: qml.numpy.ndarray) -> None:
        self._U_SPB_ring(params, factor=0.5)
        self._U_EX_shared(params, factor=0.5)
        self._U_SPB_ring(params, factor=-1.0)
        self._U_EX_shared(params, factor=0.5)
        self._U_SPB_ring(params, factor=0.5)

    def _U_loc_gaussian(self) -> None:
        # Optional local Gaussian warm start via nearest-neighbor OrbitalRotation
        if not self.pre_rotate or self.n_spatial < 2:
            return
        for p in range(self.n_spatial - 1):
            a = p
            b = p + 1
            qml.OrbitalRotation(phi=self.phi_givens, wires=[self._wa(a), self._wb(a), self._wa(b), self._wb(b)])

    # ---------------------- Reference state ----------------------
    def _prepare_HF(self) -> None:
        e_tot = self.hamiltonian.get_electrons()
        n_alpha = (e_tot + 1) // 2
        n_beta = e_tot // 2
        n_alpha = min(n_alpha, self.n_spatial)
        n_beta = min(n_beta, self.n_spatial)
        for p in range(n_alpha):
            qml.X(wires=self._wa(p))
        for p in range(n_beta):
            qml.X(wires=self._wb(p))

    # ---------------------- Public circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PC-H2-Guarded XY-Locked Hybrid-XEcho GJ-Ring (refined) ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare HF reference
        self._prepare_HF()

        # Optional Gaussian warm start
        self._U_loc_gaussian()

        # Begin palindromic pipeline
        # Seed with local phases and banded Givens (shared) then untied exchanges
        self._U_loc(params)
        self._U_BG(params)
        self._U_seed(params)

        # L echoed blocks with shared parameters
        for _ in range(self.L):
            self._U_hybrid(params)
            self._U_XEcho(params)
            self._U_pairZ(params)
            self._U_MGJ_echo(params)
            # Tail SPB ring reuse
            self._U_SPB_ring(params, factor=1.0)
        # No measurements here; handled by outer VQE driver
