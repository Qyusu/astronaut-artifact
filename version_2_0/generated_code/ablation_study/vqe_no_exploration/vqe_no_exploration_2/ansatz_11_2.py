from typing import List, Tuple, cast, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class TwinPDPerp_R2_SAG_IRLRJ(BaseVQEAnsatz):
    """TwinPD⊥-R2-SAG-IRLRJ ansatz (Local-Frame Residuals, Per-Irrep Low-Rank).

    Structure (independent of qubit count):
      |Psi(theta)> = U_PD^(1) U_G^{SA,loc} U_G^{SA,R2} U_PD^(2) U_J^{LR,irrep} U_J^{res} |HF>

    - U_PD^(1,2): Twin pair-density-style spin-adapted Givens layers (mode-wise scalars)
    - U_G^{SA,loc}: spin-adapted local Givens (within radius) + on-site Z phases
    - U_G^{SA,R2}: spin-adapted ring-2 (R2) preconditioner over a ring graph
    - U_J^{LR,irrep}: low-rank per-distance ZZ Jastrow within alpha/beta channels
    - U_J^{res}: on-site alpha-beta residual density coupling (local-frame residual)

    Defaults are mapping- and synthesis-aware and scale O(N) in parameter count.

    Args:
        device: execution device (wrapped)
        hamiltonian: molecular Hamiltonian wrapper (use only allowed getters)
        use_ring: enable R2 spin-adapted ring layer (default True)
        loc_radius: local neighborhood radius (if None, set adaptively)
        K1_frac: fraction of spatial orbitals for number of PD(1) modes (adaptive if None)
        K2_frac: fraction of spatial orbitals for number of PD(2) modes (adaptive if None)
        s_init: base edges per PD mode before synthesis-aware caps
        s_max: cap for edges per PD mode (if None, set min(12, n_spatial))
        R_prime: number of long-range Jastrow distance classes (if None, set adaptively)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        use_ring: bool = True,
        loc_radius: Optional[int] = None,
        K1_frac: Optional[float] = None,
        K2_frac: Optional[float] = None,
        s_init: int = 6,
        s_max: Optional[int] = None,
        R_prime: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System metadata via allowed getters
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.nelec: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()

        # Assume blocked spin layout: [0..ns-1]=alpha, [ns..2*ns-1]=beta
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.alpha_offset: int = 0
        self.beta_offset: int = self.n_spatial

        # Closed-/open-shell robust HF preparation indices
        n_alpha = min(self.n_spatial, (self.nelec + 1) // 2)
        n_beta = min(self.n_spatial, self.nelec // 2)
        self._hf_alpha_occ: List[int] = list(range(n_alpha))
        self._hf_beta_occ: List[int] = [self.beta_offset + i for i in range(n_beta)]

        # Hyperparameters (adaptive defaults)
        self.use_ring: bool = bool(use_ring)
        if loc_radius is None:
            # Favor depth-accuracy tradeoff: radius 2 for very small, 3 otherwise (capped)
            self.loc_radius = 2 if self.n_spatial <= 6 else 3
        else:
            self.loc_radius = max(0, int(loc_radius))

        if K1_frac is None:
            # Slightly richer first PD layer
            self.K1_frac = 0.18
        else:
            self.K1_frac = max(0.0, float(K1_frac))

        if K2_frac is None:
            # Conservative second PD layer
            self.K2_frac = 0.12
        else:
            self.K2_frac = max(0.0, float(K2_frac))

        self.s_init: int = max(1, int(s_init))
        if s_max is None:
            self.s_max = max(self.s_init, min(12, self.n_spatial))
        else:
            self.s_max = max(self.s_init, int(s_max))

        if R_prime is None:
            # Low-rank LR Jastrow: up to 3 distance classes for typical chemistry chains/rings
            self.R_prime = max(1, min(3, self.n_spatial // 3 if self.n_spatial >= 6 else 2))
        else:
            self.R_prime = max(0, int(R_prime))

        # Build interaction supports
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges(self.n_spatial)
        self.local_edges: List[Tuple[int, int]] = self._build_local_edges(
            n_spatial=self.n_spatial, radius=self.loc_radius
        )

        # Mode counts (capped to keep O(N))
        self.K1: int = max(0, int(round(self.K1_frac * self.n_spatial)))
        self.K2: int = max(0, int(round(self.K2_frac * self.n_spatial)))
        if self.K1 == 0 and self.n_spatial >= 1:
            self.K1 = 1
        if self.K2 == 0 and self.n_spatial >= 2:
            self.K2 = 1

        # Per-mode support size (sparsity) honoring synthesis-aware caps
        self.s_per_mode: int = min(self.s_max, self.s_init)

        # Construct PD mode supports (diversified ring-neighborhood subsets)
        self.pd1_modes: List[List[Tuple[int, int]]] = self._build_pd_modes(
            n_spatial=self.n_spatial, K=self.K1, s=self.s_per_mode, phase_offset=0
        )
        self.pd2_modes: List[List[Tuple[int, int]]] = self._build_pd_modes(
            n_spatial=self.n_spatial, K=self.K2, s=self.s_per_mode, phase_offset=1
        )

        # Parameter counts per block
        n_pd1 = self.K1  # one scalar per PD(1) mode
        n_loc = len(self.local_edges)  # per-edge SA-Givens
        n_lambda = self.n_spatial  # on-site Z phases (tied across spins)
        n_r2 = len(self.ring_edges) if self.use_ring else 0  # per-edge SA-Givens on ring
        n_pd2 = self.K2  # one scalar per PD(2) mode
        n_j_lr = self.R_prime  # per-distance ZZ within spin channels (tied a_d)
        n_j_res = self.n_spatial  # on-site alpha-beta ZZ residuals

        # Build index map
        idx = 0
        self._idx_pd1 = (idx, idx + n_pd1)
        idx += n_pd1
        self._idx_loc = (idx, idx + n_loc)
        idx += n_loc
        self._idx_lambda = (idx, idx + n_lambda)
        idx += n_lambda
        self._idx_r2 = (idx, idx + n_r2)
        idx += n_r2
        self._idx_pd2 = (idx, idx + n_pd2)
        idx += n_pd2
        self._idx_jlr = (idx, idx + n_j_lr)
        idx += n_j_lr
        self._idx_jres = (idx, idx + n_j_res)
        idx += n_j_res

        self.n_params: int = idx if idx > 0 else 1

    # ---------- support builders ----------
    def _build_ring_edges(self, n_spatial: int) -> List[Tuple[int, int]]:
        if n_spatial < 2:
            return []
        return [(i, (i + 1) % n_spatial) for i in range(n_spatial)]

    def _build_local_edges(self, n_spatial: int, radius: int) -> List[Tuple[int, int]]:
        if n_spatial < 2 or radius <= 0:
            return []
        edges = set()
        max_d = min(radius, n_spatial - 1)
        for i in range(n_spatial):
            for d in range(1, max_d + 1):
                j = (i + d) % n_spatial
                a, b = (i, j) if i < j else (j, i)
                if a != b:
                    edges.add((a, b))
        return sorted(edges)

    def _build_pd_modes(
        self, n_spatial: int, K: int, s: int, phase_offset: int
    ) -> List[List[Tuple[int, int]]]:
        modes: List[List[Tuple[int, int]]] = []
        if n_spatial < 2 or K <= 0 or s <= 0:
            return modes
        # Diversified ring-neighborhood supports with spaced sampling
        base_ring = self._build_ring_edges(n_spatial)
        step = max(1, n_spatial // max(1, s))
        for r in range(K):
            edges: List[Tuple[int, int]] = []
            used = set()
            start = (r + phase_offset) % n_spatial
            # alternate between nearest and next-nearest within ring neighborhood
            for k in range(s * 2):  # oversample attempts
                i = (start + k * step) % n_spatial
                nn = 1 + ((r + k) % 2)  # 1 or 2 hops
                j = (i + nn) % n_spatial
                a, b = (i, j) if i < j else (j, i)
                if a == b or (a, b) in used:
                    continue
                used.add((a, b))
                edges.append((a, b))
                if len(edges) >= s:
                    break
            # fallback: fill with base ring if underfull
            if len(edges) < s:
                for e in base_ring:
                    if e not in used:
                        edges.append(e)
                        used.add(e)
                        if len(edges) >= s:
                            break
            modes.append(edges)
        return modes

    # ---------- primitive ops ----------
    def _apply_hf(self) -> None:
        # Prepare Hartree-Fock occupation by X flips on occupied spin-orbitals
        for w in self._hf_alpha_occ:
            qml.PauliX(wires=w)
        for w in self._hf_beta_occ:
            qml.PauliX(wires=w)

    def _sa_givens(self, phi: float, p: int, q: int) -> None:
        # Spin-adapted SingleExcitation: same angle for alpha and beta
        wa = [self.alpha_offset + p, self.alpha_offset + q]
        wb = [self.beta_offset + p, self.beta_offset + q]
        if max(wa + wb) >= self.n_qubits:
            return
        qml.SingleExcitation(phi=phi, wires=wa)
        qml.SingleExcitation(phi=phi, wires=wb)

    def _zz(self, phi: float, w1: int, w2: int) -> None:
        if w1 >= self.n_qubits or w2 >= self.n_qubits:
            return
        qml.IsingZZ(phi=phi, wires=[w1, w2])

    def _onsite_density(self, delta: float, p_spatial: int) -> None:
        # Implements exp(-i delta n_alpha n_beta) up to a global phase
        wa = self.alpha_offset + p_spatial
        wb = self.beta_offset + p_spatial
        if wa >= self.n_qubits or wb >= self.n_qubits:
            return
        # Decomposition: RZ_a(-delta/2) RZ_b(-delta/2) ZZ(delta/2)
        qml.RZ(phi=-0.5 * delta, wires=wa)
        qml.RZ(phi=-0.5 * delta, wires=wb)
        qml.IsingZZ(phi=0.5 * delta, wires=[wa, wb])

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the TwinPD⊥-R2-SAG-IRLRJ ansatz.

        Args:
            params: flat parameter vector of length self.n_params
        """
        # 0) Reference state
        self._apply_hf()

        # Parameter slices
        s_pd1 = slice(*self._idx_pd1)
        s_loc = slice(*self._idx_loc)
        s_lambda = slice(*self._idx_lambda)
        s_r2 = slice(*self._idx_r2)
        s_pd2 = slice(*self._idx_pd2)
        s_jlr = slice(*self._idx_jlr)
        s_jres = slice(*self._idx_jres)

        # 1) U_PD^{(1)}: mode-wise SA-Givens with one scalar per mode
        if self._idx_pd1[1] > self._idx_pd1[0]:
            etas1 = params[s_pd1]
            for r, edges in enumerate(self.pd1_modes):
                eta = etas1[r]
                for (p, q) in edges:
                    self._sa_givens(phi=eta, p=p, q=q)

        # 2) U_G^{SA,loc}: local SA Givens + per-site Z phases (spin-tied)
        if self._idx_loc[1] > self._idx_loc[0]:
            kappas_loc = params[s_loc]
            for i, (p, q) in enumerate(self.local_edges):
                self._sa_givens(phi=kappas_loc[i], p=p, q=q)

        if self._idx_lambda[1] > self._idx_lambda[0]:
            lambdas = params[s_lambda]
            for p in range(self.n_spatial):
                wa = self.alpha_offset + p
                wb = self.beta_offset + p
                if wa < self.n_qubits:
                    qml.RZ(phi=lambdas[p], wires=wa)
                if wb < self.n_qubits:
                    qml.RZ(phi=lambdas[p], wires=wb)

        # 3) U_G^{SA,R2}: ring SA-Givens (preconditioner)
        if self.use_ring and self._idx_r2[1] > self._idx_r2[0]:
            kappas_r2 = params[s_r2]
            for i, (p, q) in enumerate(self.ring_edges):
                self._sa_givens(phi=kappas_r2[i], p=p, q=q)

        # 4) U_PD^{(2)}: second PD layer
        if self._idx_pd2[1] > self._idx_pd2[0]:
            etas2 = params[s_pd2]
            for r, edges in enumerate(self.pd2_modes):
                eta = etas2[r]
                for (p, q) in edges:
                    self._sa_givens(phi=eta, p=p, q=q)

        # 5) U_J^{LR,irrep}: ZZ within alpha and beta by distance classes
        if self._idx_jlr[1] > self._idx_jlr[0] and self.R_prime > 0:
            a_vec = params[s_jlr]
            if self.n_spatial >= 2:
                for d in range(1, self.R_prime + 1):
                    a_d = a_vec[d - 1]
                    for p in range(self.n_spatial):
                        q = (p + d) % self.n_spatial
                        wa1 = self.alpha_offset + p
                        wa2 = self.alpha_offset + q
                        wb1 = self.beta_offset + p
                        wb2 = self.beta_offset + q
                        self._zz(phi=a_d, w1=wa1, w2=wa2)
                        self._zz(phi=a_d, w1=wb1, w2=wb2)

        # 6) U_J^{res}: on-site alpha-beta residual density couplings
        if self._idx_jres[1] > self._idx_jres[0]:
            deltas = params[s_jres]
            for p in range(self.n_spatial):
                self._onsite_density(delta=deltas[p], p_spatial=p)
