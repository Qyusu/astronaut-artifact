from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class SAGJPEXpairZ(BaseVQEAnsatz):
    """SA-GJ-PEX-pairZ ansatz (measurement-aware, adaptive edge selection, and PEX artifacts).

    Layer structure per the idea:
        [ U_PEX  ->  U_J^S  ->  U_pairZ  ->  U_deloc^SA  ->  U_G^SA ]^L  acting on |HF>.

    Spin-adapted delocalizers tie parameters across alpha/beta networks. On-site pair-Z and
    inter-orbital Jastrow terms are compiled into ZZ exponentials. Pair-exchange is implemented
    with a 4-qubit DoubleExcitation block.

    The ansatz is independent of the number of qubits; it infers the number of spatial orbitals
    from the Hamiltonian's spin-orbital count.

    Args:
        device (BaseDevice): Backend device wrapper (unused here, but kept for API compatibility).
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper.
        layers (int, optional): Number of macro layers L. Defaults to 3.
        kappa_J (int, optional): Target linear scaling factor for the number of Jastrow edges
            per layer; approx |E_J| ≈ kappa_J * M (subject to degree caps and availability).
            Defaults to 2.
        kappa_P (int, optional): Target linear scaling factor for the number of PEX edges
            per layer; approx |E_PEX| ≈ kappa_P * M (subject to degree caps and availability).
            Defaults to 1.
        delta_J (int, optional): Max degree cap per orbital for Jastrow graph. Defaults to 3.
        delta_P (int, optional): Max degree cap per orbital for PEX graph. Defaults to 2.
        deloc_depth (int, optional): Number of repeated nearest-neighbor delocalizer stages per layer
            (each stage contains two non-overlapping matchings: even and odd). Defaults to 1.
        ring_connectivity (bool, optional): If True, distance on a ring is used for edge selection;
            else a line (open chain) is assumed. Defaults to True.
        edges_J (Optional[List[Tuple[int, int]]], optional): Optional user-specified spatial-orbital
            edge list for Jastrow; if provided, overrides heuristic selection. Defaults to None.
        edges_PEX (Optional[List[Tuple[int, int]]], optional): Optional user-specified spatial-orbital
            edge list for PEX; if provided, overrides heuristic selection. Defaults to None.
        initialize_hf (bool, optional): If True, prepares the HF reference state. Defaults to True.

    Notes:
        - Wires use an interleaved JW convention: for spatial orbital p, wires are (2p: alpha, 2p+1: beta).
        - Only allowed MolecularHamiltonian methods are used (get_*). No direct attribute access.
        - No measurement operations are included in this ansatz definition.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        kappa_J: int = 2,
        kappa_P: int = 1,
        delta_J: int = 3,
        delta_P: int = 2,
        deloc_depth: int = 1,
        ring_connectivity: bool = True,
        edges_J: Optional[List[Tuple[int, int]]] = None,
        edges_PEX: Optional[List[Tuple[int, int]]] = None,
        initialize_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # problem sizes
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        # Clamp to available device/hamiltonian qubits to avoid out-of-range wires
        self.M = max(1, min(self.n_qubits // 2, n_spin_orb // 2))  # spatial orbitals

        # hyperparameters
        self.layers = int(layers)
        self.kappa_J = int(max(0, kappa_J))
        self.kappa_P = int(max(0, kappa_P))
        self.delta_J = int(max(0, delta_J))
        self.delta_P = int(max(0, delta_P))
        self.deloc_depth = int(max(1, deloc_depth))
        self.ring_connectivity = bool(ring_connectivity)
        self.initialize_hf = bool(initialize_hf)

        # electron count for HF reference and to guide PEX edge selection
        ne_act = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_elec = max(0, ne_act)
        self.n_alpha = (self.n_elec + 1) // 2
        self.n_beta = self.n_elec // 2
        self.n_occ_spatial = min(self.M, self.n_beta)  # closed-shell assumption by default

        # delocalizer pairings per stage (even/odd nearest neighbors on spatial orbital chain)
        self._pairs_even: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.M - 1, 2)]
        self._pairs_odd: List[Tuple[int, int]] = [(p, p + 1) for p in range(1, self.M - 1, 2)]

        # edge sets for Jastrow and PEX (spatial-orbital pairs)
        if edges_J is not None:
            self.E_J = self._sanitize_edges(edges_J)
        else:
            target_EJ = min(self.kappa_J * self.M, self.M * (self.M - 1) // 2)
            self.E_J = self._build_edges(
                target_edges=target_EJ, degree_cap=self.delta_J, cross_occvirt=False
            )

        if edges_PEX is not None:
            self.E_PEX = self._sanitize_edges(edges_PEX)
        else:
            target_EP = min(self.kappa_P * self.M, self.M * (self.M - 1) // 2)
            # Prefer pairs across the HF occ/virt boundary for PEX
            self.E_PEX = self._build_edges(
                target_edges=target_EP, degree_cap=self.delta_P, cross_occvirt=True
            )

        # parameter counting per layer
        n_deloc_pairs_per_stage = len(self._pairs_even) + len(self._pairs_odd)  # = M-1
        self._n_params_deloc_per_layer = 2 * self.deloc_depth * n_deloc_pairs_per_stage  # theta, phi
        self._n_params_pairZ_per_layer = self.M
        self._n_params_J_per_layer = len(self.E_J)
        self._n_params_PEX_per_layer = len(self.E_PEX)

        self._n_params_layer = (
            self._n_params_PEX_per_layer
            + self._n_params_J_per_layer
            + self._n_params_pairZ_per_layer
            + self._n_params_deloc_per_layer
        )
        self.n_params = self.layers * self._n_params_layer

    # ----------------------------- helper mapping and builders ----------------------------- #

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _sanitize_edges(self, edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        cleaned: List[Tuple[int, int]] = []
        for u, v in edges:
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if 0 <= a < self.M and 0 <= b < self.M and (a, b) not in cleaned:
                cleaned.append((a, b))
        return cleaned

    def _distance(self, p: int, q: int) -> int:
        d = abs(p - q)
        if self.ring_connectivity:
            d = min(d, self.M - d)
        return d

    def _build_edges(
        self, target_edges: int, degree_cap: int, cross_occvirt: bool
    ) -> List[Tuple[int, int]]:
        if target_edges <= 0 or self.M <= 1:
            return []

        # candidate set sorted by distance (shorter first)
        candidates: List[Tuple[int, int]] = []
        occ = set(range(self.n_occ_spatial))
        virt = set(range(self.n_occ_spatial, self.M))
        for p in range(self.M):
            for q in range(p + 1, self.M):
                if cross_occvirt:
                    if not ((p in occ and q in virt) or (q in occ and p in virt)):
                        continue
                candidates.append((p, q))
        candidates.sort(key=lambda e: self._distance(e[0], e[1]))

        # degree-capped greedy fill
        deg = [0] * self.M
        E: List[Tuple[int, int]] = []
        for (p, q) in candidates:
            if len(E) >= target_edges:
                break
            if deg[p] >= degree_cap or deg[q] >= degree_cap:
                continue
            E.append((p, q))
            deg[p] += 1
            deg[q] += 1
        return E

    def _apply_spin_adapted_deloc_pair(
        self, theta: float, phi: float, p: int, q: int
    ) -> None:
        # alpha network
        ia, ja = self._alpha(p), self._alpha(q)
        qml.RZ(phi=phi, wires=ia)
        qml.RZ(phi=-phi, wires=ja)
        qml.SingleExcitation(phi=theta, wires=(ia, ja))
        qml.RZ(phi=-phi, wires=ia)
        qml.RZ(phi=phi, wires=ja)
        # beta network (tied parameters)
        ib, jb = self._beta(p), self._beta(q)
        qml.RZ(phi=phi, wires=ib)
        qml.RZ(phi=-phi, wires=jb)
        qml.SingleExcitation(phi=theta, wires=(ib, jb))
        qml.RZ(phi=-phi, wires=ib)
        qml.RZ(phi=phi, wires=jb)

    def _prepare_hf(self) -> None:
        if not self.initialize_hf:
            return
        occ = [0] * self.n_qubits
        # fill alpha then beta in interleaved ordering
        for k in range(min(self.n_alpha, self.M)):
            occ[self._alpha(k)] = 1
        for k in range(min(self.n_beta, self.M)):
            occ[self._beta(k)] = 1
        qml.BasisState(state=np.array(occ, dtype=int), wires=range(self.n_qubits))

    # ---------------------------------------- circuit ------------------------------------- #

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-GJ-PEX-pairZ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Trainable parameters, shape (n_params,).
                Ordering per layer l in [0..L-1]:
                  - PEX: kappa for each (p,q) in E_PEX (in list order)
                  - Jastrow: eta for each (p,q) in E_J (in list order)
                  - pairZ: zeta for each p in 0..M-1
                  - Delocalizers (repeated deloc_depth stages): for each stage, even pairs then odd pairs;
                    for each pair (p,q): [theta, phi]
        """
        self._prepare_hf()

        idx = 0
        for _ in range(self.layers):
            # U_PEX: pair-exchange blocks
            for (p, q) in self.E_PEX:
                kappa = params[idx]
                idx += 1
                w = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
                qml.DoubleExcitation(phi=kappa, wires=w)

            # U_J^S: number-number Jastrow with spin-summed projectors
            for (p, q) in self.E_J:
                eta = params[idx]
                idx += 1
                # (N_p-1)(N_q-1) = 1/4 sum_{s,t in {a,b}} Z_{p s} Z_{q t}
                phi = eta / 2.0  # because IsingZZ implements exp(-i phi/2 Z.Z)
                qml.IsingZZ(phi=phi, wires=(self._alpha(p), self._alpha(q)))
                qml.IsingZZ(phi=phi, wires=(self._alpha(p), self._beta(q)))
                qml.IsingZZ(phi=phi, wires=(self._beta(p), self._alpha(q)))
                qml.IsingZZ(phi=phi, wires=(self._beta(p), self._beta(q)))

            # U_pairZ: on-site pair-number ZZ
            for p in range(self.M):
                zeta = params[idx]
                idx += 1
                qml.IsingZZ(phi=zeta, wires=(self._alpha(p), self._beta(p)))

            # U_deloc^SA and U_G^SA: spin-adapted Givens on nearest neighbors, with complex phase
            for _stage in range(self.deloc_depth):
                # even matching
                for (p, q) in self._pairs_even:
                    theta = params[idx]
                    phi = params[idx + 1]
                    idx += 2
                    self._apply_spin_adapted_deloc_pair(theta=theta, phi=phi, p=p, q=q)
                # odd matching
                for (p, q) in self._pairs_odd:
                    theta = params[idx]
                    phi = params[idx + 1]
                    idx += 2
                    self._apply_spin_adapted_deloc_pair(theta=theta, phi=phi, p=p, q=q)

        # safety: ensure full consumption of params in debug scenarios
        # (no measurement here by design)
        return
