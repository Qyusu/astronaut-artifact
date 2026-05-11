from typing import List, Tuple, Optional, Dict, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress deprecated NumPy 2.0 __array_wrap__ warnings emitted by autograd's ArrayBox
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class GcHsLsCsJ3Lf(BaseVQEAnsatz):
    """GC-HS-LS-CS-J3-LF ansatz (reproducible, symmetry-preserving, N-independent parameters).

    Design principles implemented:
    - Number of trainable parameters does not scale with the number of qubits (N-independent).
    - Particle number and S_z preserved via spin-conserving SingleExcitation gates within spin chains
      and diagonal IsingZZ phases.
    - Hybrid layer factorization: layer scalars f_ell expanded in an orthonormal discrete basis {phi_b}.
    - Deterministic small ZZ seeds on alpha-beta pairs for robust gradients.
    - Optional low-rank pre-rotation G_{2,k'} using a constant cap k' (default 4).

    Args:
        device: target device wrapper
        hamiltonian: molecular Hamiltonian
        n_layers: number of layers (default 4 for high accuracy per design)
        B_J: number of orthonormal temporal basis functions for factorization (default 2)
        k_prime: number of pre-rotation SingleExcitation pairs (constant cap, default 4)
        eps_seed: deterministic ZZ seed amplitude on each alpha-beta spatial pair (default 2e-2)
        n_edge_classes: number of Jastrow edge classes (1: NN only, 2: NN+dist2). Default 2.
        use_residuals: include per-layer residuals per edge class (kept N-independent). Default False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 4,
        B_J: int = 2,
        k_prime: int = 4,
        eps_seed: float = 2.0e-2,
        n_edge_classes: int = 2,
        use_residuals: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()

        # hyperparameters (kept constant-size wrt N)
        self.L: int = max(1, int(n_layers))
        self.B_J: int = int(max(1, min(B_J, self.L)))
        self.k_prime: int = int(max(0, k_prime))  # constant cap, not scaling with N
        self.eps_seed: float = float(eps_seed)
        self.n_edge_classes: int = int(max(1, min(n_edge_classes, 2)))
        self.use_residuals: bool = bool(use_residuals)

        # spin partition and deterministic connectivity
        self.alpha_chain, self.beta_chain = self._spin_chains(self.n_qubits)
        self.nn_edges: List[Tuple[int, int]] = (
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
        self.triples: List[Tuple[int, int, int]] = (
            self._triples(self.alpha_chain) + self._triples(self.beta_chain)
        )
        self.alpha_beta_pairs: List[Tuple[int, int]] = self._alpha_beta_pairs(self.n_qubits)

        # edge classes for Jastrow (N-independent parameterization across classes)
        # class 0: NN; class 1: dist2 (if enabled)
        self.edge_classes: List[List[Tuple[int, int]]] = [self.nn_edges]
        if self.n_edge_classes >= 2:
            self.edge_classes.append(self.dist2_edges)

        # orthonormal temporal basis phi (L x B_J)
        self.phi = self._orthonormal_discrete_basis(self.L, self.B_J)

        # HF reference state (deterministic)
        self.hf_bits = self._hf_occupancy(self.n_qubits, self.n_electrons)

        # low-rank pre-rotation G_{2,k'} (constant capped)
        self.g2_pairs: List[Tuple[int, int]] = self._g2_pairs(self.hf_bits, self.k_prime)

        # ---------------- parameter layout (N-independent) ----------------
        # [ alpha_0..alpha_{B_J-1} | a_class[0..n_edge_classes-1] | (optional residuals s_{ell,c}) | per-layer angles | g2_angles ]
        idx = 0
        # temporal basis weights
        self.idx_alpha_start = idx
        self.idx_alpha_end = idx + self.B_J
        idx = self.idx_alpha_end

        # Jastrow class amplitudes a_class
        self.idx_a_start = idx
        self.idx_a_end = idx + self.n_edge_classes
        idx = self.idx_a_end

        # optional per-layer residuals per class (L * n_edge_classes)
        self.idx_s_start: Optional[int] = None
        self.idx_s_end: Optional[int] = None
        if self.use_residuals:
            self.idx_s_start = idx
            self.idx_s_end = idx + self.L * self.n_edge_classes
            idx = self.idx_s_end

        # per-layer scalars (7 per layer): thetaG, beta2, beta4, zetaPair, betaJ, beta3, xi3
        self.layer_param_indices: List[Dict[str, int]] = []
        for _ in range(self.L):
            layer_idx = {
                "thetaG": idx,
                "beta2": idx + 1,
                "beta4": idx + 2,
                "zetaPair": idx + 3,
                "betaJ": idx + 4,
                "beta3": idx + 5,
                "xi3": idx + 6,
            }
            self.layer_param_indices.append(layer_idx)
            idx += 7

        # pre-rotation singles G_{2,k'}
        self.idx_g2_start = idx
        self.idx_g2_end = idx + len(self.g2_pairs)
        idx = self.idx_g2_end

        self.n_params = idx

    # --------------------------- helper builders ---------------------------
    def _spin_chains(self, n: int) -> Tuple[List[int], List[int]]:
        alpha = [w for w in range(n) if w % 2 == 0]
        beta = [w for w in range(n) if w % 2 == 1]
        return alpha, beta

    def _nearest_neighbor_edges(self, chain: List[int]) -> List[Tuple[int, int]]:
        return [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]

    def _distance_k_edges(self, chain: List[int], k: int) -> List[Tuple[int, int]]:
        return [(chain[i], chain[i + k]) for i in range(len(chain) - k)]

    def _triples(self, chain: List[int]) -> List[Tuple[int, int, int]]:
        return [(chain[i], chain[i + 1], chain[i + 2]) for i in range(len(chain) - 2)]

    def _alpha_beta_pairs(self, n: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(n // 2):
            i = 2 * p
            j = i + 1
            if j < n:
                pairs.append((i, j))
        return pairs

    def _hf_occupancy(self, n_qubits: int, n_electrons: int):
        bits = qml.numpy.zeros((n_qubits,), dtype=int)
        k = int(max(0, min(n_qubits, n_electrons)))
        if k > 0:
            bits[:k] = 1
        return bits

    def _g2_pairs(self, hf_bits: "qml.numpy.ndarray", k_prime: int) -> List[Tuple[int, int]]:
        if k_prime <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        for chain in (self.alpha_chain, self.beta_chain):
            occ = [w for w in chain if int(hf_bits[w]) == 1]
            vir = [w for w in chain if int(hf_bits[w]) == 0]
            m = min(len(occ), len(vir))
            for t in range(m):
                pairs.append((occ[t], vir[t]))
                if len(pairs) >= k_prime:
                    return pairs
        return pairs

    def _orthonormal_discrete_basis(self, L: int, B: int):
        x = qml.numpy.zeros((L,), dtype=float)
        if L == 1:
            x[0] = 0.0
        else:
            for ell in range(L):
                x[ell] = -1.0 + 2.0 * ell / (L - 1)
        G = qml.numpy.zeros((L, B), dtype=float)
        for b in range(B):
            if b == 0:
                G[:, b] = 1.0
            else:
                G[:, b] = x ** b
        Q = qml.numpy.zeros_like(G)
        for b in range(B):
            v = G[:, b]
            for j in range(b):
                proj = qml.numpy.dot(Q[:, j], v) * Q[:, j]
                v = v - proj
            norm = qml.numpy.linalg.norm(v)
            if norm < 1e-12:
                e = qml.numpy.zeros((L,), dtype=float)
                e[b % L] = 1.0
                v = e
                norm = 1.0
            Q[:, b] = v / norm
        return Q

    # --------------------------- circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the GC-HS-LS-CS-J3-LF ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # 0) Hartree-Fock reference |HF>
        if self.n_qubits > 0:
            qml.BasisState(state=self.hf_bits, wires=list(range(self.n_qubits)))

        # 1) Deterministic small ZZ seeds on alpha-beta spatial pairs
        if self.eps_seed != 0.0:
            for (i, j) in self.alpha_beta_pairs:
                qml.IsingZZ(phi=self.eps_seed, wires=[i, j])

        # 2) Pre-rotation G_{2,k'} (constant-sized)
        if self.idx_g2_end - self.idx_g2_start > 0:
            for t, (p, q) in enumerate(self.g2_pairs):
                theta = params[self.idx_g2_start + t]
                qml.SingleExcitation(phi=theta, wires=[p, q])

        # helpers
        def f_layer(ell: int):
            s = 0.0
            for b in range(self.B_J):
                s = s + self.phi[ell, b] * params[self.idx_alpha_start + b]
            return s

        def a_class_val(c: int):
            return params[self.idx_a_start + c]

        def s_residual(ell: int, c: int):
            if self.use_residuals and self.idx_s_start is not None:
                return params[self.idx_s_start + ell * self.n_edge_classes + c]
            return 0.0

        # 3) Layered structure (N-independent parameter count)
        for ell in range(self.L):
            idx_map = self.layer_param_indices[ell]
            thetaG = params[idx_map["thetaG"]]
            beta2 = params[idx_map["beta2"]]
            beta4 = params[idx_map["beta4"]]
            zeta_pair = params[idx_map["zetaPair"]]
            betaJ = params[idx_map["betaJ"]]
            beta3 = params[idx_map["beta3"]]
            xi3 = params[idx_map["xi3"]]

            # 3a) U_G^{SA}: uniform Givens-like mixing within spin chains (NN SingleExcitation)
            for (p, q) in self.nn_edges:
                qml.SingleExcitation(phi=thetaG, wires=[p, q])

            # 3b) Log-stride XY layers
            for (p, q) in self.dist2_edges:
                qml.SingleExcitation(phi=beta2, wires=[p, q])
            for (p, q) in self.dist4_edges:
                qml.SingleExcitation(phi=beta4, wires=[p, q])

            # 3c) Pair-Z diagonal phases (alpha-beta on each spatial orbital)
            for (i, j) in self.alpha_beta_pairs:
                qml.IsingZZ(phi=zeta_pair, wires=[i, j])

            # 3d) Class-tied Jastrow in XY sandwich (classes: NN and optionally dist2)
            f_ell = f_layer(ell)
            for c, edges in enumerate(self.edge_classes):
                eta_c = a_class_val(c) * f_ell + s_residual(ell, c)
                for (p, q) in edges:
                    qml.SingleExcitation(phi=0.5 * betaJ, wires=[p, q])
                    qml.IsingZZ(phi=eta_c, wires=[p, q])
                    qml.SingleExcitation(phi=-0.5 * betaJ, wires=[p, q])

            # 3e) Grouped 3-body ZZZ with boundary XY sandwiches
            for (i, j, k) in self.triples:
                qml.SingleExcitation(phi=0.5 * beta3, wires=[i, j])
                qml.SingleExcitation(phi=0.5 * beta3, wires=[j, k])
                qml.PauliRot(theta=xi3, wires=[i, j, k], pauli_word="ZZZ")
                qml.SingleExcitation(phi=-0.5 * beta3, wires=[j, k])
                qml.SingleExcitation(phi=-0.5 * beta3, wires=[i, j])

        # no measurements here
        return
