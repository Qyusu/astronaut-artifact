from typing import List, Tuple, Optional, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HsLsCsJ3Lf(BaseVQEAnsatz):
    """HS-LS-CS-J3-LF ansatz (deterministic, symmetry-preserving, hybrid-factorized).

    This implementation preserves particle number and S_z by using particle-conserving
    excitations (SingleExcitation) within fixed-spin chains and diagonal Z-based phases.

    Default design choices favor accuracy while remaining hardware efficient and
    independent of the number of qubits.

    Args:
        device: execution device wrapper
        hamiltonian: molecular hamiltonian provider
        n_layers: number of repeating layers L
        B_J: number of orthonormal temporal basis functions for factor f_ell
        k_prime: number of pre-layer low-rank singles (G_{2,k'}) pairs; if None, set to min(ceil(0.1*N), 10)
        eps_seed: deterministic small ZZ seed amplitude between alpha-beta of same spatial orbital
        use_residuals: include per-layer residual s_{ell,pq} parameters (default disabled)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        B_J: int = 3,
        k_prime: Optional[int] = None,
        eps_seed: float = 1.0e-2,
        use_residuals: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()

        # hyperparameters
        self.L: int = max(1, int(n_layers))
        # clip B_J to L to keep basis well-conditioned
        self.B_J: int = int(max(1, min(B_J, self.L)))
        if k_prime is None:
            self.k_prime: int = int(min(math.ceil(0.1 * max(1, self.n_qubits)), 10))
        else:
            self.k_prime = int(max(0, k_prime))
        self.eps_seed: float = float(eps_seed)
        self.use_residuals: bool = bool(use_residuals)

        # spin partition and canonical connectivity
        self.alpha_chain, self.beta_chain = self._spin_chains(self.n_qubits)
        self.base_edges: List[Tuple[int, int]] = (
            self._nearest_neighbor_edges(self.alpha_chain)
            + self._nearest_neighbor_edges(self.beta_chain)
        )
        self.dist2_edges: List[Tuple[int, int]] = (
            self._distance_k_edges(self.alpha_chain, k=2)
            + self._distance_k_edges(self.beta_chain, k=2)
        )
        self.dist4_edges: List[Tuple[int, int]] = (
            self._distance_k_edges(self.alpha_chain, k=4)
            + self._distance_k_edges(self.beta_chain, k=4)
        )
        self.alpha_beta_pairs: List[Tuple[int, int]] = self._alpha_beta_pairs(self.n_qubits)
        self.triples: List[Tuple[int, int, int]] = (
            self._triples(self.alpha_chain) + self._triples(self.beta_chain)
        )

        # Orthonormal layer-time basis phi_b(ell), ell=0..L-1, b=0..B_J-1
        self.phi = self._orthonormal_discrete_basis(self.L, self.B_J)

        # Precompute canonical HF occupancy for seed placement and G_{2,k'} pairs
        self.hf_bits = self._hf_occupancy(self.n_qubits, self.n_electrons)
        self.g2_pairs: List[Tuple[int, int]] = self._g2_pairs(self.hf_bits, self.k_prime)

        # parameter layout (1D params vector)
        # [ alpha_0..alpha_{B_J-1} | a_{pq} over base_edges | (per-layer params) | g2_angles ]
        idx = 0
        self.idx_alpha_start = idx
        self.idx_alpha_end = idx + self.B_J
        idx = self.idx_alpha_end

        self.M_edges = len(self.base_edges)
        self.idx_a_start = idx
        self.idx_a_end = idx + self.M_edges
        idx = self.idx_a_end

        # optional per-layer residuals s_{ell,pq}
        self.idx_s_start = None
        self.idx_s_end = None
        if self.use_residuals and self.M_edges > 0:
            self.idx_s_start = idx
            self.idx_s_end = idx + self.L * self.M_edges
            idx = self.idx_s_end

        # per-layer group angles (betaJ, beta2, beta4, zeta_pairZ, beta3, xi3)
        self.layer_param_indices = []  # list of dicts per layer for quick access
        for _ in range(self.L):
            layer_idx = {
                "betaJ": idx,
                "beta2": idx + 1,
                "beta4": idx + 2,
                "zeta": idx + 3,
                "beta3": idx + 4,
                "xi3": idx + 5,
            }
            self.layer_param_indices.append(layer_idx)
            idx += 6

        # pre G2k' singles
        self.idx_g2_start = idx
        self.idx_g2_end = idx + len(self.g2_pairs)
        idx = self.idx_g2_end

        self.n_params = idx  # total number of trainable parameters

    # --------------------------- helper builders ---------------------------
    def _spin_chains(self, n: int) -> Tuple[List[int], List[int]]:
        alpha = [w for w in range(n) if w % 2 == 0]
        beta = [w for w in range(n) if w % 2 == 1]
        return alpha, beta

    def _nearest_neighbor_edges(self, chain: List[int]) -> List[Tuple[int, int]]:
        return [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]

    def _distance_k_edges(self, chain: List[int], k: int) -> List[Tuple[int, int]]:
        return [(chain[i], chain[i + k]) for i in range(len(chain) - k)]

    def _alpha_beta_pairs(self, n: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(n // 2):
            i = 2 * p
            j = i + 1
            if j < n:
                pairs.append((i, j))
        return pairs

    def _triples(self, chain: List[int]) -> List[Tuple[int, int, int]]:
        return [(chain[i], chain[i + 1], chain[i + 2]) for i in range(len(chain) - 2)]

    def _hf_occupancy(self, n_qubits: int, n_electrons: int):
        bits = qml.numpy.zeros((n_qubits,), dtype=int)
        k = int(max(0, min(n_qubits, n_electrons)))
        if k > 0:
            bits[:k] = 1
        return bits

    def _g2_pairs(self, hf_bits: "qml.numpy.ndarray", k_prime: int) -> List[Tuple[int, int]]:
        if k_prime <= 0:
            return []
        alpha = self.alpha_chain
        beta = self.beta_chain
        occ_a = [w for w in alpha if int(hf_bits[w]) == 1]
        vir_a = [w for w in alpha if int(hf_bits[w]) == 0]
        occ_b = [w for w in beta if int(hf_bits[w]) == 1]
        vir_b = [w for w in beta if int(hf_bits[w]) == 0]
        pairs: List[Tuple[int, int]] = []
        # interleave alpha and beta spin selections deterministically
        ia = ib = 0
        while (ia < min(len(occ_a), len(vir_a)) or ib < min(len(occ_b), len(vir_b))) and len(pairs) < k_prime:
            if ia < min(len(occ_a), len(vir_a)):
                pairs.append((occ_a[ia], vir_a[ia]))
                ia += 1
                if len(pairs) >= k_prime:
                    break
            if ib < min(len(occ_b), len(vir_b)):
                pairs.append((occ_b[ib], vir_b[ib]))
                ib += 1
                if len(pairs) >= k_prime:
                    break
        return pairs

    def _orthonormal_discrete_basis(self, L: int, B: int):
        # Gram-Schmidt on polynomial basis {1, x, x^2, ...} over discrete points x_l in [-1,1]
        x = qml.numpy.zeros((L,), dtype=float)
        if L == 1:
            x[0] = 0.0
        else:
            for ell in range(L):
                x[ell] = -1.0 + 2.0 * ell / (L - 1)
        G = qml.numpy.zeros((L, B), dtype=float)
        # build raw polynomials
        for b in range(B):
            if b == 0:
                G[:, b] = 1.0
            else:
                G[:, b] = x ** b
        # Gram-Schmidt orthonormalization
        Q = qml.numpy.zeros_like(G)
        for b in range(B):
            v = G[:, b]
            for j in range(b):
                proj_coeff = qml.math.tensordot(Q[:, j], v, axes=1)
                proj = proj_coeff * Q[:, j]
                v = v - proj
            norm = qml.math.sqrt(qml.math.tensordot(v, v, axes=1))
            if norm < 1e-12:
                # fallback to unit basis if degeneracy occurs
                e = qml.numpy.zeros((L,), dtype=float)
                e[b % L] = 1.0
                v = e
                norm = 1.0
            Q[:, b] = v / norm
        return Q  # shape (L, B)

    # --------------------------- circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HS-LS-CS-J3-LF ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameters with length self.n_params
        """
        # 0) Prepare Hartree-Fock reference state |HF>
        if self.n_qubits > 0:
            qml.BasisState(self.hf_bits, wires=list(range(self.n_qubits)))

        # 1) Deterministic small seeds on alpha-beta orbital pairs (diagonal ZZ phases)
        if self.eps_seed != 0.0:
            for (i, j) in self.alpha_beta_pairs:
                qml.IsingZZ(self.eps_seed, wires=[i, j])

        # 2) Pre G_{2,k'} singles within spin sectors (particle- and S_z-preserving)
        if self.idx_g2_end - self.idx_g2_start > 0:
            for t, (p, q) in enumerate(self.g2_pairs):
                theta = params[self.idx_g2_start + t]
                qml.SingleExcitation(theta, wires=[p, q])

        # 3) Repeating layers
        # helper to compute f_ell
        def f_layer(ell: int):
            # ell in [0..L-1]
            row = self.phi[ell, :]
            alphas = params[self.idx_alpha_start : self.idx_alpha_end]
            return qml.math.tensordot(row, alphas, axes=1)

        # residual accessor if enabled
        def s_residual(ell: int, eidx: int):
            if self.use_residuals and self.idx_s_start is not None:
                return params[self.idx_s_start + ell * self.M_edges + eidx]
            return 0.0

        # a_{pq} accessor
        def a_coeff(eidx: int):
            return params[self.idx_a_start + eidx]

        # iterate layers
        for ell in range(self.L):
            idx_map = self.layer_param_indices[ell]
            betaJ = params[idx_map["betaJ"]] if self.M_edges > 0 else 0.0
            beta2 = params[idx_map["beta2"]]
            beta4 = params[idx_map["beta4"]]
            zeta = params[idx_map["zeta"]]
            beta3 = params[idx_map["beta3"]]
            xi3 = params[idx_map["xi3"]]

            # 3a) Distance-2 XY within spin chains
            for (p, q) in self.dist2_edges:
                qml.SingleExcitation(beta2, wires=[p, q])

            # 3b) Distance-4 XY within spin chains (if available)
            for (p, q) in self.dist4_edges:
                qml.SingleExcitation(beta4, wires=[p, q])

            # 3c) Pair-Z diagonal on each spatial orbital (alpha-beta pair)
            if not qml.math.allclose(zeta, 0.0):
                for (i, j) in self.alpha_beta_pairs:
                    qml.IsingZZ(zeta, wires=[i, j])

            # 3d) Jastrow-in-XYSandwich per base edge (same-spin nearest neighbors)
            if self.M_edges > 0:
                f_ell = f_layer(ell)
                for eidx, (p, q) in enumerate(self.base_edges):
                    # XY sandwich
                    if not qml.math.allclose(betaJ, 0.0):
                        qml.SingleExcitation(0.5 * betaJ, wires=[p, q])
                    # diagonal ZZ phase with hybrid-factorized parameter
                    eta_pq = a_coeff(eidx) * f_ell + s_residual(ell, eidx)
                    if not qml.math.allclose(eta_pq, 0.0):
                        qml.IsingZZ(eta_pq, wires=[p, q])
                    if not qml.math.allclose(betaJ, 0.0):
                        qml.SingleExcitation(-0.5 * betaJ, wires=[p, q])

            # 3e) Three-body ZZZ with local XY boundary sandwiches (same-spin triples)
            if (not qml.math.allclose(xi3, 0.0)) or (not qml.math.allclose(beta3, 0.0)):
                for (i, j, k) in self.triples:
                    if not qml.math.allclose(beta3, 0.0):
                        qml.SingleExcitation(0.5 * beta3, wires=[i, j])
                        qml.SingleExcitation(0.5 * beta3, wires=[j, k])
                    if not qml.math.allclose(xi3, 0.0):
                        qml.PauliRot(theta=xi3, wires=[i, j, k], pauli_word="ZZZ")
                    if not qml.math.allclose(beta3, 0.0):
                        qml.SingleExcitation(-0.5 * beta3, wires=[j, k])
                        qml.SingleExcitation(-0.5 * beta3, wires=[i, j])

        # No measurements here (handled by the VQE driver)
        return
