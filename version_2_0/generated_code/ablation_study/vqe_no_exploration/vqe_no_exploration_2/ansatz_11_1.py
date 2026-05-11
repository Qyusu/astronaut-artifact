from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class TwinPDPerp_R2_SAG_LRJ_v3(BaseVQEAnsatz):
    """TwinPD⊥-R2-SAG-LRJ (v3) ansatz.

    A scalable, mapping-aware, spin-adapted, number-conserving ansatz with:
      - Twin PD (pair-density-like) Givens layers (two stages)
      - Spin-adapted Givens local and R2-ring layers
      - Long-range and residual Jastrow-type ZZ layers
      - HF reference state preparation

    The structure is independent of the number of qubits; all supports and parameter
    counts are computed from the Hamiltonian's reported qubit count.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        # Hyperparameters (with safe defaults):
        use_ring (bool): include the R2 ring SA-Givens layer
        loc_radius (int): local neighborhood radius for SA-Givens local layer
        K1_frac (float): fraction of spatial orbitals used to set K1 modes
        K2_frac (float): fraction of spatial orbitals used to set K2 modes
        s0 (int): base number of edges per PD mode
        s_max (int): cap for edges per PD mode
        R_prime (int): number of LR Jastrow distance classes
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        use_ring: bool = True,
        loc_radius: int = 2,
        K1_frac: float = 0.15,
        K2_frac: float = 0.10,
        s0: int = 6,
        s_max: int = 12,
        R_prime: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # qubit and electron metadata (strictly via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.nelec: int = self.hamiltonian.get_electrons()

        # spatial/alpha-beta wire layout assumption: blocked spin [0:ns-1]=alpha, [ns:2*ns-1]=beta
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.alpha_offset: int = 0
        self.beta_offset: int = self.n_spatial

        # Closed-shell default filling (robust to odd electron counts)
        n_alpha = min(self.n_spatial, (self.nelec + 1) // 2)
        n_beta = min(self.n_spatial, self.nelec // 2)
        self._hf_alpha_occ: List[int] = list(range(n_alpha))
        self._hf_beta_occ: List[int] = [self.beta_offset + i for i in range(n_beta)]

        # Hyperparameters (sanitized)
        self.use_ring: bool = bool(use_ring)
        self.loc_radius: int = max(0, int(loc_radius))
        self.K1_frac: float = max(0.0, float(K1_frac))
        self.K2_frac: float = max(0.0, float(K2_frac))
        self.s0: int = max(1, int(s0))
        self.s_max: int = max(self.s0, int(s_max))
        self.R_prime: int = max(0, int(R_prime))

        # Build supports
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges(self.n_spatial)
        self.local_edges: List[Tuple[int, int]] = self._build_local_edges(
            n_spatial=self.n_spatial, radius=self.loc_radius
        )

        # PD modes: choose K1 and K2 and construct per-mode supports with s edges each
        self.K1: int = max(0, int(round(self.K1_frac * self.n_spatial)))
        self.K2: int = max(0, int(round(self.K2_frac * self.n_spatial)))
        if self.K1 == 0 and self.n_spatial >= 1:
            self.K1 = 1  # ensure at least one mode for nontrivial systems
        if self.K2 == 0 and self.n_spatial >= 2:
            self.K2 = 1

        self.s_per_mode: int = min(self.s_max, self.s0)
        self.pd1_modes: List[List[Tuple[int, int]]] = self._build_pd_modes(
            n_spatial=self.n_spatial, K=self.K1, s=self.s_per_mode, offset=0
        )
        self.pd2_modes: List[List[Tuple[int, int]]] = self._build_pd_modes(
            n_spatial=self.n_spatial, K=self.K2, s=self.s_per_mode, offset=1
        )

        # Parameter counts
        n_pd1 = self.K1  # one eta per mode
        n_loc = len(self.local_edges)  # one kappa per local edge
        n_lambda = self.n_spatial  # on-site Z-phase per spatial orbital (applied to both spins)
        n_r2 = len(self.ring_edges) if self.use_ring else 0  # one kappa per ring edge
        n_pd2 = self.K2
        n_j_lr = self.R_prime  # one a_r per distance class
        n_j_res = self.n_spatial  # on-site alpha-beta density coupling per spatial orbital

        self._counts = {
            "pd1": n_pd1,
            "loc": n_loc,
            "lambda": n_lambda,
            "r2": n_r2,
            "pd2": n_pd2,
            "j_lr": n_j_lr,
            "j_res": n_j_res,
        }

        # Compute parameter index slices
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
        self._idx_j_lr = (idx, idx + n_j_lr)
        idx += n_j_lr
        self._idx_j_res = (idx, idx + n_j_res)
        idx += n_j_res

        self.n_params: int = idx if idx > 0 else 1

    def _build_ring_edges(self, n_spatial: int) -> List[Tuple[int, int]]:
        if n_spatial < 2:
            return []
        return [(i, (i + 1) % n_spatial) for i in range(n_spatial)]

    def _build_local_edges(self, n_spatial: int, radius: int) -> List[Tuple[int, int]]:
        if n_spatial < 2 or radius <= 0:
            return []
        edges = set()
        for i in range(n_spatial):
            for d in range(1, min(radius, n_spatial - 1) + 1):
                j = (i + d) % n_spatial
                a, b = (i, j) if i < j else (j, i)
                edges.add((a, b))
        return sorted(edges)

    def _build_pd_modes(self, n_spatial: int, K: int, s: int, offset: int) -> List[List[Tuple[int, int]]]:
        modes: List[List[Tuple[int, int]]] = []
        if n_spatial < 2 or K <= 0 or s <= 0:
            return modes
        # Build each mode as a spaced subset of ring-like edges with mode-dependent offset
        step = max(1, n_spatial // max(1, s))
        for r in range(K):
            edges: List[Tuple[int, int]] = []
            start = (r + offset) % n_spatial
            added = set()
            for k in range(s):
                i = (start + k * step) % n_spatial
                j = (i + 1 + (r % 2)) % n_spatial  # vary neighbor to diversify supports
                a, b = (i, j) if i < j else (j, i)
                if a == b:
                    continue
                if (a, b) not in added:
                    edges.append((a, b))
                    added.add((a, b))
            modes.append(edges)
        return modes

    def _apply_hf(self) -> None:
        # Prepare Hartree-Fock reference by flipping occupied wires
        for w in self._hf_alpha_occ:
            qml.PauliX(wires=w)
        for w in self._hf_beta_occ:
            qml.PauliX(wires=w)

    def _sa_givens(self, phi: float, p: int, q: int) -> None:
        # Spin-adapted: tie alpha/beta SingleExcitation angles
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
        # Implements e^{-i delta n_{a} n_{b}} up to a global phase using RZ and ZZ
        wa = self.alpha_offset + p_spatial
        wb = self.beta_offset + p_spatial
        if wa >= self.n_qubits or wb >= self.n_qubits:
            return
        # exp(-i delta n_a n_b) = e^{-i delta/4} RZ_a(-delta/2) RZ_b(-delta/2) ZZ(delta/2)
        qml.RZ(phi=-0.5 * delta, wires=wa)
        qml.RZ(phi=-0.5 * delta, wires=wb)
        qml.IsingZZ(phi=0.5 * delta, wires=[wa, wb])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD⊥-R2-SAG-LRJ (v3) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        # 0) Reference state
        self._apply_hf()

        # Slices
        s_pd1 = slice(*self._idx_pd1)
        s_loc = slice(*self._idx_loc)
        s_lambda = slice(*self._idx_lambda)
        s_r2 = slice(*self._idx_r2)
        s_pd2 = slice(*self._idx_pd2)
        s_jlr = slice(*self._idx_j_lr)
        s_jres = slice(*self._idx_j_res)

        # 1) U_PD^{(1)}: mode-wise SA Givens on supports, one scalar per mode
        if self._idx_pd1[1] > self._idx_pd1[0]:
            etas1 = params[s_pd1]
            for r, edges in enumerate(self.pd1_modes):
                eta = etas1[r]
                for (p, q) in edges:
                    self._sa_givens(phi=eta, p=p, q=q)

        # 2) U_G^{SA,loc}(kappa_loc, lambda): local SA-Givens + on-site Z-phases
        if self._idx_loc[1] > self._idx_loc[0]:
            kappas_loc = params[s_loc]
            for idx_e, (p, q) in enumerate(self.local_edges):
                self._sa_givens(phi=kappas_loc[idx_e], p=p, q=q)

        if self._idx_lambda[1] > self._idx_lambda[0]:
            lambdas = params[s_lambda]
            for p in range(self.n_spatial):
                wa = self.alpha_offset + p
                wb = self.beta_offset + p
                if wa < self.n_qubits:
                    qml.RZ(phi=lambdas[p], wires=wa)
                if wb < self.n_qubits:
                    qml.RZ(phi=lambdas[p], wires=wb)

        # 3) U_G^{SA,R2}(tilde{kappa}): ring SA-Givens
        if self.use_ring and self._idx_r2[1] > self._idx_r2[0]:
            kappas_r2 = params[s_r2]
            for idx_e, (p, q) in enumerate(self.ring_edges):
                self._sa_givens(phi=kappas_r2[idx_e], p=p, q=q)

        # 4) U_PD^{(2)}: second PD stage
        if self._idx_pd2[1] > self._idx_pd2[0]:
            etas2 = params[s_pd2]
            for r, edges in enumerate(self.pd2_modes):
                eta = etas2[r]
                for (p, q) in edges:
                    self._sa_givens(phi=eta, p=p, q=q)

        # 5) U_J^{LR}(a): distance-class ZZ interactions within alpha and beta
        if self._idx_j_lr[1] > self._idx_j_lr[0] and self.R_prime > 0:
            a_vec = params[s_jlr]
            for d in range(1, self.R_prime + 1):
                a_d = a_vec[d - 1]
                if self.n_spatial < 2:
                    break
                for p in range(self.n_spatial):
                    q = (p + d) % self.n_spatial
                    wa1 = self.alpha_offset + p
                    wa2 = self.alpha_offset + q
                    wb1 = self.beta_offset + p
                    wb2 = self.beta_offset + q
                    self._zz(phi=a_d, w1=wa1, w2=wa2)
                    self._zz(phi=a_d, w1=wb1, w2=wb2)

        # 6) U_J^{res}(delta): on-site alpha-beta density couplings
        if self._idx_j_res[1] > self._idx_j_res[0]:
            deltas = params[s_jres]
            for p in range(self.n_spatial):
                self._onsite_density(delta=deltas[p], p_spatial=p)
