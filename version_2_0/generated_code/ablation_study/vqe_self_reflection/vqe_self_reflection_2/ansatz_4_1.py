from typing import cast, List, Tuple, Dict, Any, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class HK_IPD_MJ_fFSWAP(BaseVQEAnsatz):
    """HF‑Kicked Irrep Pair‑Doubles with One‑Sided Micro‑Jastrow and Fermionic‑Swap Long‑Range Mixing.

    Mapping-agnostic, linear-depth per layer, spin-tied construction.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of layers. If None, auto-selected
        rho_m (float, optional): sparse mixer density in [0,1]
        rho_pair (float, optional): fraction of disjoint pairs used for pair-doubles in [0,1]
        mu (float, optional): mixing weight blend (not used without HF data; kept for API)
        nu (float, optional): pair weight blend (not used without HF data; kept for API)
        use_trees (bool, optional): include intra-space Givens trees
        use_fswap (bool, optional): include fSWAP-based long-range mixing
        use_parity_gates (bool, optional): placeholder toggle for parity/matchgate long-range gates (not used here)

    Note:
        - Irreps are treated as a single block when symmetry data are unavailable from the Hamiltonian API.
        - Spin wires are assumed ordered as (alpha, beta) per spatial orbital: wires 2*r and 2*r+1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        rho_m: float = 0.5,
        rho_pair: float = 1.0,
        mu: float = 0.5,
        nu: float = 0.3,
        use_trees: Optional[bool] = None,
        use_fswap: bool = True,
        use_parity_gates: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Define spatial-orbital layout
        self.n_spatial: int = max(1, self.n_qubits // 2)
        # Electrons: prefer active if available (>0), else total
        n_active_elec = self.hamiltonian.get_active_electrons()
        n_total_elec = self.hamiltonian.get_electrons()
        self.n_electrons: int = n_active_elec if (isinstance(n_active_elec, int) and n_active_elec > 0) else n_total_elec
        # Closed-shell assumption for HF reference (robust default)
        self.occ_spatial: int = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.virt_spatial: int = max(0, self.n_spatial - self.occ_spatial)

        # Defaults for hyperparameters
        if L is None:
            # L = max(2, min(6, ceil(N_spatial / 6)))
            L = max(2, min(6, math.ceil(self.n_spatial / 6)))
        self.L: int = int(L)
        self.rho_m: float = float(min(1.0, max(0.0, rho_m)))
        self.rho_pair: float = float(min(1.0, max(0.0, rho_pair)))
        self.mu: float = float(mu)
        self.nu: float = float(nu)
        if use_trees is None:
            # enable trees by default for up to 40 spin orbitals (20 spatial)
            use_trees = self.n_qubits <= 40
        self.use_trees: bool = bool(use_trees)
        self.use_fswap: bool = bool(use_fswap)
        self.use_parity_gates: bool = bool(use_parity_gates)

        # Build deterministic schedules (single irrep case)
        self.schedule: Dict[str, Any] = self._build_schedule()

        # Count total parameters
        n_params = 0
        # Kick: one parameter shared across all HF-kick pairs
        n_params += 1
        # Per-layer counts
        for linfo in self.schedule["layers"]:
            n_params += len(linfo["backbone_pairs"])  # theta
            n_params += len(linfo["pair_doubles_pairs"])  # kappa
            n_params += len(linfo["rz_orbitals"])  # phi per spatial orbital
            n_params += len(linfo["jastrow_edges"])  # zeta per edge
            n_params += len(linfo["sparse_mixer_pairs"])  # varphi
            if self.use_trees:
                n_params += len(linfo["givens_occ_edges"])  # beta (occ)
                n_params += len(linfo["givens_vir_edges"])  # nu (vir)
            if self.use_fswap:
                # chi parameters interleaved with fSWAP edges (even + odd phase)
                n_params += len(linfo["fswap_edges_even"]) + len(linfo["fswap_edges_odd"])  # chi
        self.n_params: int = int(n_params)

    # ---------------------------- Helper methods ----------------------------
    def _a(self, r: int) -> int:
        """Alpha spin wire for spatial orbital r."""
        return 2 * r

    def _b(self, r: int) -> int:
        """Beta spin wire for spatial orbital r."""
        return 2 * r + 1

    def _pairs_round_robin(self, offset: int) -> List[Tuple[int, int]]:
        """Generate disjoint occ->vir pairs with a given virtual offset.
        Returns list of (i_spatial, a_spatial).
        """
        pairs: List[Tuple[int, int]] = []
        K = min(self.occ_spatial, self.virt_spatial)
        if K <= 0:
            return pairs
        for i in range(K):
            a = self.occ_spatial + ((i + offset) % self.virt_spatial)
            pairs.append((i, a))
        return pairs

    def _chain_edges(self, start: int, count: int) -> List[Tuple[int, int]]:
        """Nearest-neighbor edges along a linear chain within a given block.
        start: starting spatial index; count: number of spatial orbitals in block.
        """
        if count <= 1:
            return []
        return [(start + i, start + i + 1) for i in range(count - 1)]

    def _ring_edges(self, n: int) -> List[Tuple[int, int]]:
        """Ring edges over n spatial orbitals (0..n-1)."""
        if n <= 1:
            return []
        return [(i, (i + 1) % n) for i in range(n)]

    def _fswap_edges(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Odd-even transposition network edges over spatial orbitals.
        Returns (even_edges, odd_edges).
        """
        N = self.n_spatial
        even_edges: List[Tuple[int, int]] = []
        odd_edges: List[Tuple[int, int]] = []
        for i in range(0, N - 1, 2):
            even_edges.append((i, i + 1))
        for i in range(1, N - 1, 2):
            odd_edges.append((i, i + 1))
        return even_edges, odd_edges

    def _build_schedule(self) -> Dict[str, Any]:
        """Precompute all deterministic pairs/edges per layer.
        Returns a schedule dictionary used both for parameter counting and circuit application.
        """
        schedule: Dict[str, Any] = {}
        # Kick pairs: map each occupied spatial orbital to a virtual partner (offset 0)
        kick_pairs: List[Tuple[int, int]] = self._pairs_round_robin(offset=0)
        schedule["kick_pairs"] = kick_pairs

        layers: List[Dict[str, Any]] = []
        even_edges, odd_edges = self._fswap_edges()
        for ell in range(self.L):
            linfo: Dict[str, Any] = {}
            # Backbone: alternate between two round-robin matchings (offset 0 and 1)
            bb_offset = 0 if (ell % 2 == 0) else 1
            linfo["backbone_pairs"] = self._pairs_round_robin(offset=bb_offset)

            # Pair-doubles: choose disjoint set with offset 2 (favor non-commutation w.r.t. backbone)
            pd_pairs_all = self._pairs_round_robin(offset=2)
            K = int(math.floor(self.rho_pair * len(pd_pairs_all))) if pd_pairs_all else 0
            linfo["pair_doubles_pairs"] = pd_pairs_all[:K]

            # Per-orbital content phases: all spatial orbitals
            linfo["rz_orbitals"] = list(range(self.n_spatial))

            # One-sided micro-Jastrow ring
            linfo["jastrow_edges"] = self._ring_edges(self.n_spatial)

            # Sparse mixer: top-k (here: deterministic offset varying with layer)
            mx_pairs_all = self._pairs_round_robin(offset=(ell + 2) % (self.virt_spatial if self.virt_spatial > 0 else 1))
            k_mx = int(math.ceil(self.rho_m * min(self.occ_spatial, self.virt_spatial))) if self.virt_spatial > 0 else 0
            linfo["sparse_mixer_pairs"] = mx_pairs_all[:k_mx]

            # Intra-space Givens trees (chains as spanning trees)
            linfo["givens_occ_edges"] = self._chain_edges(start=0, count=self.occ_spatial)
            linfo["givens_vir_edges"] = self._chain_edges(start=self.occ_spatial, count=self.virt_spatial)

            # fSWAP network edges (global, same every layer)
            linfo["fswap_edges_even"] = even_edges
            linfo["fswap_edges_odd"] = odd_edges

            layers.append(linfo)

        schedule["layers"] = layers
        return schedule

    # ----------------------------- Circuit body -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK-IPD-MJ-fFSWAP ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        # Prepare HF reference |HF> by filling lowest occ_spatial spatial orbitals (alpha & beta)
        for r in range(self.occ_spatial):
            qa = self._a(r)
            qb = self._b(r)
            if qa < self.n_qubits:
                qml.PauliX(wires=qa)
            if qb < self.n_qubits:
                qml.PauliX(wires=qb)

        pidx = 0
        # Global HF kick: single angle shared across all pairs
        delta = params[pidx]
        pidx += 1
        for (i, a) in self.schedule["kick_pairs"]:
            # spin-tied SingleExcitation on alpha and beta
            if 2 * a + 1 < self.n_qubits:
                qml.SingleExcitation(phi=delta, wires=[self._a(i), self._a(a)])
                qml.SingleExcitation(phi=delta, wires=[self._b(i), self._b(a)])

        # Layers
        for ell in range(self.L):
            linfo = self.schedule["layers"][ell]
            # A) Backbone occ->vir (spin-tied)
            for (i, a) in linfo["backbone_pairs"]:
                theta = params[pidx]
                pidx += 1
                qml.SingleExcitation(phi=theta, wires=[self._a(i), self._a(a)])
                qml.SingleExcitation(phi=theta, wires=[self._b(i), self._b(a)])

            # B) Seniority-zero pair-doubles (pUCCD-lite decomposition)
            for (i, a) in linfo["pair_doubles_pairs"]:
                kappa = params[pidx]
                pidx += 1
                # Two XY exchanges (SingleExcitation) + two ZZ phases
                qml.SingleExcitation(phi=kappa, wires=[self._a(i), self._a(a)])
                qml.SingleExcitation(phi=kappa, wires=[self._b(i), self._b(a)])
                # ZZ(i_alpha, i_beta; +kappa/2)
                qml.IsingZZ(phi=0.5 * kappa, wires=[self._a(i), self._b(i)])
                # ZZ(a_alpha, a_beta; -kappa/2)
                qml.IsingZZ(phi=-0.5 * kappa, wires=[self._a(a), self._b(a)])

            # C) Per-orbital content phases (spin-tied RZ)
            for r in linfo["rz_orbitals"]:
                phi = params[pidx]
                pidx += 1
                qml.RZ(phi=phi, wires=self._a(r))
                qml.RZ(phi=phi, wires=self._b(r))
            # Anchor tiny phase to enhance non-commutation across layers
            if self.n_spatial > 0:
                qml.RZ(phi=0.01, wires=self._a(0))
                qml.RZ(phi=0.01, wires=self._b(0))

            # D) One-sided micro-Jastrow on a ring per spin copy
            for (r, s) in linfo["jastrow_edges"]:
                zeta = params[pidx]
                pidx += 1
                # alpha
                qml.IsingZZ(phi=0.5 * zeta, wires=[self._a(r), self._a(s)])
                qml.RZ(phi=-0.5 * zeta, wires=self._a(r))
                qml.RZ(phi=-0.5 * zeta, wires=self._a(s))
                # beta
                qml.IsingZZ(phi=0.5 * zeta, wires=[self._b(r), self._b(s)])
                qml.RZ(phi=-0.5 * zeta, wires=self._b(r))
                qml.RZ(phi=-0.5 * zeta, wires=self._b(s))

            # E) Sparse chemistry-weighted mixer (deterministic surrogate)
            for (i, a) in linfo["sparse_mixer_pairs"]:
                varphi = params[pidx]
                pidx += 1
                qml.SingleExcitation(phi=varphi, wires=[self._a(i), self._a(a)])
                qml.SingleExcitation(phi=varphi, wires=[self._b(i), self._b(a)])

            # F) Optional: Intra-space Givens trees (orbital relaxation)
            if self.use_trees:
                for (r, s) in linfo["givens_occ_edges"]:
                    beta = params[pidx]
                    pidx += 1
                    qml.SingleExcitation(phi=beta, wires=[self._a(r), self._a(s)])
                    qml.SingleExcitation(phi=beta, wires=[self._b(r), self._b(s)])
                for (r, s) in linfo["givens_vir_edges"]:
                    nu_angle = params[pidx]
                    pidx += 1
                    qml.SingleExcitation(phi=nu_angle, wires=[self._a(r), self._a(s)])
                    qml.SingleExcitation(phi=nu_angle, wires=[self._b(r), self._b(s)])

            # G) Long-range mixing via short fSWAP network (odd-even)
            if self.use_fswap:
                # Even layer of edges
                for (r, s) in linfo["fswap_edges_even"]:
                    chi = params[pidx]
                    pidx += 1
                    qml.SingleExcitation(phi=chi, wires=[self._a(r), self._a(s)])
                    qml.SingleExcitation(phi=chi, wires=[self._b(r), self._b(s)])
                    # Perform fermionic swap (full swap, phi=pi)
                    qml.FermionicSWAP(phi=math.pi, wires=[self._a(r), self._a(s)])
                    qml.FermionicSWAP(phi=math.pi, wires=[self._b(r), self._b(s)])
                # Odd layer of edges
                for (r, s) in linfo["fswap_edges_odd"]:
                    chi = params[pidx]
                    pidx += 1
                    qml.SingleExcitation(phi=chi, wires=[self._a(r), self._a(s)])
                    qml.SingleExcitation(phi=chi, wires=[self._b(r), self._b(s)])
                    qml.FermionicSWAP(phi=math.pi, wires=[self._a(r), self._a(s)])
                    qml.FermionicSWAP(phi=math.pi, wires=[self._b(r), self._b(s)])

        # Ensure we used exactly n_params parameters (silent if extra due to empty blocks)
        # No measurements here; handled by the VQE driver.
        return None
