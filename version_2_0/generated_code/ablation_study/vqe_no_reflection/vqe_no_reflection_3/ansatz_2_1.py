from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil, floor, log2
import numpy as np


class SAXYEXAnsatz(BaseVQEAnsatz):
    """SAXY-EX: Spin-Singlet Augmented XY with SU(2) Exchange and Circulant Booster.

    This ansatz prepares an RHF reference and applies:
      1) Screened XY layer(s) with tied spin angles per spatial pair
      2) Singlet pair-hopping via FermionicDoubleExcitation
      3) Spin-exchange (Heisenberg-like, symmetric Trotter) per spin sector
      4) Circulant XY delocalizer with logarithmic-distance chords

    Topologies (O*, P*, E_ex) are chosen automatically from the Hamiltonian size
    using degree caps and ring geometry; they are independent of the device size.

    Args:
        device: target quantum device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        L_main (int, optional): number of screened XY layers. Default: 2
        delta_main (int, optional): per-orbital degree cap for the main XY graph O*. Default: 3
        delta_pair (int, optional): per-orbital degree cap for the pair-hopping graph P*. Default: 2
        k_pair (int | None, optional): number of pair-hopping edges. Default: ceil(0.5*M)
        use_circulant (bool, optional): include circulant delocalizer. Default: True
        include_exchange (bool, optional): include SU(2) exchange layer. Default: True
        periodic (bool, optional): use ring connectivity (periodic boundary). Default: True

    Note:
        Parameters are provided externally by the optimizer. This class only defines
        the circuit structure and parameter count/order.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 2,
        delta_main: int = 3,
        delta_pair: int = 2,
        k_pair: int | None = None,
        use_circulant: bool = True,
        include_exchange: bool = True,
        periodic: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # number of spatial orbitals

        # Hyperparameters
        self.L_main: int = max(1, int(L_main))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_pair: int = max(1, int(delta_pair))
        self.use_circulant: bool = bool(use_circulant)
        self.include_exchange: bool = bool(include_exchange)
        self.periodic: bool = bool(periodic)

        # Default k_pair if not given
        if k_pair is None:
            self.k_pair: int = int(ceil(0.5 * self.M))
        else:
            self.k_pair = max(0, int(k_pair))

        # Build interaction graphs on spatial orbitals {0, ..., M-1}
        self.O_pairs: List[Tuple[int, int]] = self._build_screened_graph(
            M=self.M, degree_cap=self.delta_main, periodic=self.periodic
        )
        self.P_pairs: List[Tuple[int, int]] = self._build_pair_graph(
            M=self.M,
            degree_cap=self.delta_pair,
            k_target=self.k_pair,
            periodic=self.periodic,
        )
        # Exchange set E_ex defaults to O*
        self.E_pairs: List[Tuple[int, int]] = list(self.O_pairs)

        # Circulant chord set D = {1,2,4,..., 2^{floor(log2(M))}}
        if self.use_circulant and self.M > 1:
            max_pow = max(0, int(floor(log2(self.M))))
            # Use distances up to M//2 to avoid duplicate chords on a ring
            self.D_dists: List[int] = [d for d in (1 << np.arange(0, max_pow + 1)).tolist() if d <= self.M // 2]
            if len(self.D_dists) == 0:
                self.D_dists = [1]
        else:
            self.D_dists = []

        # Compute total number of parameters: L_main*|O*| + |P*| + |E_ex| + |D|
        n_xy = self.L_main * len(self.O_pairs)
        n_pair = len(self.P_pairs)
        n_ex = len(self.E_pairs) if self.include_exchange else 0
        n_circ = len(self.D_dists)
        self.n_params: int = n_xy + n_pair + n_ex + n_circ

    # -------------------------- helper builders --------------------------
    def _build_screened_graph(
        self, M: int, degree_cap: int, periodic: bool
    ) -> List[Tuple[int, int]]:
        """Construct O*: a sparse, degree-capped ring-like graph with short distances first.

        Strategy: iterate distances d = 1,2,3,... and add (p, p+d) respecting degree caps.
        For non-periodic, pairs that exceed bounds are skipped.
        """
        if M <= 1:
            return []
        deg = [0] * M
        edges: List[Tuple[int, int]] = []

        max_dist = M - 1 if not periodic else (M // 2 if M % 2 == 0 else (M // 2))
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
                if deg[u] < degree_cap and deg[v] < degree_cap and (u, v) not in edges:
                    edges.append((u, v))
                    deg[u] += 1
                    deg[v] += 1
        return edges

    def _build_pair_graph(
        self, M: int, degree_cap: int, k_target: int, periodic: bool
    ) -> List[Tuple[int, int]]:
        """Construct P*: degree-capped selection targeting ~0.5*M edges.

        Prefer nearest neighbors first, then increasing distance, while enforcing degree cap.
        """
        if M <= 1 or k_target <= 0:
            return []
        deg = [0] * M
        edges: List[Tuple[int, int]] = []

        max_dist = M - 1 if not periodic else (M // 2 if M % 2 == 0 else (M // 2))
        for d in range(1, max_dist + 1):
            if len(edges) >= k_target:
                break
            for p in range(0, M):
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

    # -------------------------- wire helpers -----------------------------
    def _alpha(self, p: int) -> int:
        return p

    def _beta(self, p: int) -> int:
        return p + self.M

    # -------------------------- circuit ----------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAXY-EX ansatz circuit.

        Parameter layout:
            [ XY layer 1: len(O*) ]
            [ Pair-hopping: len(P*) ]
            [ Exchange: len(E_ex) ]  (if include_exchange)
            [ XY layer 2..L_main: (L_main-1)*len(O*) ]
            [ Circulant: len(D) ]
        """
        # Prepare RHF reference
        n_spin_orbs = self.n_qubits
        M = self.M
        # Active electrons preferred if available
        nelec = self.hamiltonian.get_active_electrons()
        if nelec is None or int(nelec) <= 0:
            nelec = self.hamiltonian.get_electrons()
        nelec = int(nelec)
        occ = np.zeros(n_spin_orbs, dtype=int)
        n_alpha_occ = min(M, (nelec + 1) // 2)
        n_beta_occ = min(M, nelec // 2)
        for p in range(n_alpha_occ):
            occ[self._alpha(p)] = 1
        for p in range(n_beta_occ):
            occ[self._beta(p)] = 1
        qml.BasisState(state=occ, wires=range(n_spin_orbs))

        # Offsets for parameter unpacking
        idx = 0
        num_O = len(self.O_pairs)
        num_P = len(self.P_pairs)
        num_E = len(self.E_pairs) if self.include_exchange else 0
        num_D = len(self.D_dists)

        # Helper to apply XY entanglers for a given layer (shared angle per spatial pair, per spin species)
        def apply_xy_layer(theta_slice: qml.numpy.ndarray) -> None:
            for k, (p, q) in enumerate(self.O_pairs):
                th = theta_slice[k]
                # exp[-i th/2 (XX+YY)] on each spin sector => IsingXY with phi = -2*th
                qml.IsingXY(phi=-2.0 * th, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * th, wires=[self._beta(p), self._beta(q)])

        # Layer 1: XY
        if num_O > 0 and self.L_main >= 1:
            apply_xy_layer(params[idx : idx + num_O])
            idx += num_O

        # Pair-hopping U_pair via FermionicDoubleExcitation
        for k, (p, q) in enumerate(self.P_pairs):
            eta = params[idx + k]
            qml.FermionicDoubleExcitation(
                weight=eta,
                wires1=[self._alpha(p), self._beta(p)],
                wires2=[self._alpha(q), self._beta(q)],
            )
        idx += num_P

        # Spin-exchange U_ex (Heisenberg-like, symmetric Trotter on each spin sector)
        if self.include_exchange and num_E > 0:
            for k, (p, q) in enumerate(self.E_pairs):
                chi = params[idx + k]
                # Second-order Trotter with step size a = chi/2 for each sector
                # e^{ -i chi/2 (XX+YY+ZZ) } ≈ e^{-i a/2 XX} e^{-i a/2 YY} e^{-i a ZZ} e^{-i a/2 YY} e^{-i a/2 XX}
                a = 0.5 * chi
                phi_half = -a  # maps to IsingXX/YY with phi = -a*2/2? Check mapping below
                # Mapping: IsingXX implements exp(i phi/2 XX). We want exp(-i (a/2) XX) => set phi = -a
                # Using consistent mapping for YY and ZZ.
                for w0, w1 in (
                    (self._alpha(p), self._alpha(q)),
                    (self._beta(p), self._beta(q)),
                ):
                    qml.IsingXX(phi=-a, wires=[w0, w1])
                    qml.IsingYY(phi=-a, wires=[w0, w1])
                    qml.IsingZZ(phi=-2.0 * a, wires=[w0, w1])
                    qml.IsingYY(phi=-a, wires=[w0, w1])
                    qml.IsingXX(phi=-a, wires=[w0, w1])
            idx += num_E

        # Remaining XY layers (2..L_main)
        for _ in range(max(0, self.L_main - 1)):
            if num_O > 0:
                apply_xy_layer(params[idx : idx + num_O])
                idx += num_O

        # Circulant delocalizer U_circ with shared angles per distance
        for k, d in enumerate(self.D_dists):
            gamma_d = params[idx + k]
            if self.M <= 1:
                continue
            for p in range(self.M):
                q = (p + d) % self.M if self.periodic else (p + d)
                if not self.periodic and q >= self.M:
                    continue
                # Apply to both spin sectors
                qml.IsingXY(phi=-2.0 * gamma_d, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingXY(phi=-2.0 * gamma_d, wires=[self._beta(p), self._beta(q)])
        idx += num_D

        # No measurements here; energy expectation is handled by the outer VQE workflow
        return
