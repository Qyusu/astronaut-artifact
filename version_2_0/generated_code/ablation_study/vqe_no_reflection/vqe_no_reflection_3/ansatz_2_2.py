from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil, floor, log2, pi
import numpy as np


class DBDSXAnsatz(BaseVQEAnsatz):
    """DB-DSX: Dual-Basis Delocalized XY with Singlet Pair-Hopping and SU(2) Exchange.

    Circuit order:
        1) Local screened XY on O*
        2) FFFT per spin (alpha and beta)
        3) k-space XY with angles tied by |k|-shells
        4) Inverse FFFT
        5) Singlet pair-hopping on P*
        6) Spin-exchange (Heisenberg-like) on E_ex (default E_ex = O*)

    Hyperparameters are size-agnostic and edges are constructed heuristically
    using ring-like connectivity with degree caps.

    Args:
        device: target quantum device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        delta_main (int, optional): degree cap for the local XY graph O*. Default: 3
        delta_pair (int, optional): degree cap for the pair-hopping graph P*. Default: 2
        k_pair (int | None, optional): number of pair-hopping edges. Default: ceil(0.5*M)
        include_exchange (bool, optional): include SU(2) exchange layer. Default: True
        periodic (bool, optional): ring connectivity if True; linear otherwise. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        delta_main: int = 3,
        delta_pair: int = 2,
        k_pair: int | None = None,
        include_exchange: bool = True,
        periodic: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System size
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # spatial orbitals

        # Hyperparameters
        self.delta_main: int = max(1, int(delta_main))
        self.delta_pair: int = max(1, int(delta_pair))
        self.include_exchange: bool = bool(include_exchange)
        self.periodic: bool = bool(periodic)

        if k_pair is None:
            self.k_pair: int = int(ceil(0.5 * self.M))
        else:
            self.k_pair = max(0, int(k_pair))

        # Interaction graphs on spatial orbitals {0, ..., M-1}
        self.O_pairs: List[Tuple[int, int]] = self._build_screened_graph(
            M=self.M, degree_cap=self.delta_main, periodic=self.periodic
        )
        self.P_pairs: List[Tuple[int, int]] = self._build_pair_graph(
            M=self.M, degree_cap=self.delta_pair, k_target=self.k_pair, periodic=self.periodic
        )
        self.E_pairs: List[Tuple[int, int]] = list(self.O_pairs)

        # Momentum-shell classes for kXY: k in 1..floor((M-1)/2), shell = floor(log2(k))
        self.k_shells: List[int] = self._build_k_shells(self.M)

        # Total trainable parameters: |O*| (local XY) + |K| (k-shells) + |P*| + |E_ex|
        n_loc_xy = len(self.O_pairs)
        n_kxy = len(self.k_shells)
        n_pair = len(self.P_pairs)
        n_ex = len(self.E_pairs) if self.include_exchange else 0
        self.n_params: int = n_loc_xy + n_kxy + n_pair + n_ex

    # -------------------------- graph builders ---------------------------
    def _build_screened_graph(
        self, M: int, degree_cap: int, periodic: bool
    ) -> List[Tuple[int, int]]:
        # Degree-capped ring-like graph: add edges by increasing distance
        if M <= 1:
            return []
        deg = [0] * M
        edges: List[Tuple[int, int]] = []
        max_dist = (M // 2) if periodic else (M - 1)
        for d in range(1, max_dist + 1):
            for p in range(M):
                q = p + d
                if periodic:
                    q %= M
                else:
                    if q >= M:
                        continue
                if p == q:
                    continue
                u, v = (p, q) if p < q else (q, p)
                if (u, v) in edges:
                    continue
                if deg[u] < degree_cap and deg[v] < degree_cap:
                    edges.append((u, v))
                    deg[u] += 1
                    deg[v] += 1
        return edges

    def _build_pair_graph(
        self, M: int, degree_cap: int, k_target: int, periodic: bool
    ) -> List[Tuple[int, int]]:
        # Degree-capped selection up to k_target edges, preferring short distances
        if M <= 1 or k_target <= 0:
            return []
        deg = [0] * M
        edges: List[Tuple[int, int]] = []
        max_dist = (M // 2) if periodic else (M - 1)
        for d in range(1, max_dist + 1):
            if len(edges) >= k_target:
                break
            for p in range(M):
                q = p + d
                if periodic:
                    q %= M
                else:
                    if q >= M:
                        continue
                if p == q:
                    continue
                u, v = (p, q) if p < q else (q, p)
                if (u, v) in edges:
                    continue
                if deg[u] < degree_cap and deg[v] < degree_cap:
                    edges.append((u, v))
                    deg[u] += 1
                    deg[v] += 1
                if len(edges) >= k_target:
                    break
        return edges

    def _build_k_shells(self, M: int) -> List[int]:
        # Return the list of distinct shell indices s = floor(log2(k))
        # for k in 1..floor((M-1)/2). Each shell contributes one parameter κ_s.
        if M <= 2:
            return []
        kmax = (M - 1) // 2
        shells = sorted({int(floor(log2(k))) for k in range(1, kmax + 1)})
        return shells

    # -------------------------- wire helpers -----------------------------
    def _alpha(self, p: int) -> int:
        return p

    def _beta(self, p: int) -> int:
        return p + self.M

    # -------------------------- FFFT blocks ------------------------------
    def _ffft_spin(self, spin_wires: List[int]) -> None:
        # Parameter-free fermionic butterfly network with 50-50 Givens rotations
        L = len(spin_wires)
        if L <= 1:
            return
        stages = int(floor(log2(L))) if L > 1 else 0
        for s in range(stages + 1):
            half = 1 << s
            block = 1 << (s + 1)
            for start in range(0, L, block):
                for i in range(half):
                    j = start + i
                    k = j + half
                    if k < L:
                        qml.SingleExcitation(phi=pi / 2, wires=[spin_wires[j], spin_wires[k]])

    # -------------------------- circuit ----------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Prepare Hartree-Fock reference as a closed-shell (balanced spin) configuration
        n_spin_orbs = self.n_qubits
        M = self.M
        nelec = int(self.hamiltonian.get_active_electrons())
        if nelec <= 0:
            nelec = int(self.hamiltonian.get_electrons())
        occ = np.zeros(n_spin_orbs, dtype=int)
        n_alpha_occ = min(M, (nelec + 1) // 2)
        n_beta_occ = min(M, nelec // 2)
        for p in range(n_alpha_occ):
            occ[self._alpha(p)] = 1
        for p in range(n_beta_occ):
            occ[self._beta(p)] = 1
        qml.BasisState(state=occ, wires=range(n_spin_orbs))

        # Unpack counts
        num_O = len(self.O_pairs)
        num_P = len(self.P_pairs)
        num_E = len(self.E_pairs) if self.include_exchange else 0
        k_shells = self.k_shells
        num_K = len(k_shells)

        idx = 0

        # 1) Local screened XY layer U_XY^loc(Θ) with tied α/β angles per pair
        for k, (p, q) in enumerate(self.O_pairs):
            theta = params[idx + k]
            qml.IsingXY(phi=-2.0 * theta, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=-2.0 * theta, wires=[self._beta(p), self._beta(q)])
        idx += num_O

        # 2) FFFT per spin
        alpha_wires = [self._alpha(p) for p in range(M)]
        beta_wires = [self._beta(p) for p in range(M)]
        self._ffft_spin(alpha_wires)
        self._ffft_spin(beta_wires)

        # 3) k-space XY with |k|-shell-typed parameters (shared across spins)
        # k in 1..floor((M-1)/2), pair (k, M-k); skip k = M/2 if even
        # Angle for each k comes from its shell s = floor(log2(k))
        for k in range(1, (M - 1) // 2 + 1):
            s = int(floor(log2(k)))
            # Find shell index position in k_shells list
            shell_pos = k_shells.index(s) if s in k_shells else None
            if shell_pos is None:
                continue
            kappa = params[idx + shell_pos]
            pa, qa = alpha_wires[k], alpha_wires[(M - k) % M]
            pb, qb = beta_wires[k], beta_wires[(M - k) % M]
            qml.IsingXY(phi=-2.0 * kappa, wires=[pa, qa])
            qml.IsingXY(phi=-2.0 * kappa, wires=[pb, qb])
        idx += num_K

        # 4) Inverse FFFT per spin
        qml.adjoint(self._ffft_spin)(alpha_wires)
        qml.adjoint(self._ffft_spin)(beta_wires)

        # 5) Singlet pair-hopping U_pair(η) via FermionicDoubleExcitation
        for k, (p, q) in enumerate(self.P_pairs):
            eta = params[idx + k]
            qml.FermionicDoubleExcitation(
                weight=eta,
                wires1=[self._alpha(p), self._beta(p)],
                wires2=[self._alpha(q), self._beta(q)],
            )
        idx += num_P

        # 6) SU(2) spin-exchange U_ex(χ) approximated as Heisenberg evolution on same-spin pairs
        if self.include_exchange and num_E > 0:
            for k, (p, q) in enumerate(self.E_pairs):
                chi = params[idx + k]
                a = 0.5 * chi  # symmetric Trotter step size
                for w0, w1 in (
                    (self._alpha(p), self._alpha(q)),
                    (self._beta(p), self._beta(q)),
                ):
                    # e^{-i a/2 XX} e^{-i a/2 YY} e^{-i a ZZ} e^{-i a/2 YY} e^{-i a/2 XX}
                    qml.IsingXX(phi=a, wires=[w0, w1])
                    qml.IsingYY(phi=a, wires=[w0, w1])
                    qml.IsingZZ(phi=2.0 * a, wires=[w0, w1])
                    qml.IsingYY(phi=a, wires=[w0, w1])
                    qml.IsingXX(phi=a, wires=[w0, w1])
            idx += num_E

        # End of circuit (no measurements here)
        return
