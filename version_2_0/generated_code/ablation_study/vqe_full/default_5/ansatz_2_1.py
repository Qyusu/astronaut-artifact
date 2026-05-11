from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class PCLRXJPDv3Ansatz(BaseVQEAnsatz):
    """PC-LRXJ-PD v3 ansatz: runnable circuits with pair-doubles, XY, and ZZ couplings.

    This ansatz uses JW spin-paired ordering by default and prepares the Hartree-Fock (HF)
    reference state. It stacks L layers of number-preserving XY couplings (per spin channel),
    density-density ZZ couplings, compact pair-doubles between adjacent spatial orbitals,
    and an intra-orbital ZZ penalty. Optional longer-range grouped XY/ZZ terms are included
    with one parameter per group.

    Hyperparameters are automatically adapted to the provided Hamiltonian size (n_qubits).

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        layers (int, optional): number of layers L. Defaults to 2.
        mapping (str, optional): fermion-to-qubit mapping tag ("jw" or "bk").
            For this implementation, JW-style spin-paired ordering is assumed; the circuit
            remains runnable for either tag. Defaults to "jw".
        include_xy (bool, optional): include nearest-neighbor XY couplings per layer. Defaults to True.
        include_zz (bool, optional): include nearest-neighbor ZZ couplings per layer. Defaults to True.
        m_xy_groups (int, optional): number of additional longer-range XY groups (distance d=2,3,...).
            Each group adds a single shared parameter per layer applied to all edges at that distance.
            Defaults to 1.
        m_zz_groups (int, optional): number of additional longer-range ZZ groups. Defaults to 1.
        max_pairs_per_layer (Optional[int], optional): cap the number of contiguous pair-doubles per layer.
            If None, use all available contiguous pairs for the given layer pattern. Defaults to None.
        prepare_hf (bool, optional): prepare Hartree-Fock reference state. Defaults to True.

    Notes:
        - Trainable parameter vector is flat with size `self.n_params`. Access parameters by index only.
        - The circuit is independent of the device size; it adapts to any number of qubits implied by
          the provided Hamiltonian via allowed get_* methods.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        mapping: str = "jw",
        include_xy: bool = True,
        include_zz: bool = True,
        m_xy_groups: int = 1,
        m_zz_groups: int = 1,
        max_pairs_per_layer: Optional[int] = None,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        # Hamiltonian sizes via allowed methods only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = max(int(self.hamiltonian.get_active_spin_orbitals()), 0)
        if n_spin_orb == 0:
            # Fallback to total spin orbitals if active not provided
            n_spin_orb = int(self.hamiltonian.get_spin_orbitals()) if hasattr(self.hamiltonian, "get_spin_orbitals") else self.n_qubits
        # Ensure consistency
        self.n_spin_orbitals: int = min(self.n_qubits, n_spin_orb) if self.n_qubits > 0 else n_spin_orb
        self.n_spatial: int = self.n_spin_orbitals // 2

        # Electrons (active preferred)
        ne_act = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(ne_act, self.n_spin_orbitals))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.mapping: str = mapping.lower()
        self.include_xy: bool = bool(include_xy)
        self.include_zz: bool = bool(include_zz)
        self.m_xy_groups: int = max(0, int(m_xy_groups))
        self.m_zz_groups: int = max(0, int(m_zz_groups))
        self.max_pairs_per_layer: Optional[int] = int(max_pairs_per_layer) if max_pairs_per_layer is not None else None
        self.prepare_hf: bool = bool(prepare_hf)

        # Precompute wire helpers for JW spin-paired ordering (2p -> up, 2p+1 -> down)
        def up(p: int) -> int:
            return 2 * p

        def dn(p: int) -> int:
            return 2 * p + 1

        self._up = up
        self._dn = dn

        # Build edge sets
        # Base nearest-neighbor spatial edges (p, p+1)
        self.xy_base_edges: List[Tuple[int, int]] = []
        self.zz_base_edges: List[Tuple[int, int]] = []
        if self.n_spatial >= 2:
            nn_edges = [(p, p + 1) for p in range(self.n_spatial - 1)]
            self.xy_base_edges = nn_edges.copy()
            self.zz_base_edges = nn_edges.copy()

        # Grouped longer-range edges by distance d = 2..(m+1)
        self.xy_group_edges: List[List[Tuple[int, int]] ] = []
        for g in range(self.m_xy_groups):
            d = g + 2
            edges_g = [(p, p + d) for p in range(0, max(0, self.n_spatial - d))]
            self.xy_group_edges.append(edges_g)

        self.zz_group_edges: List[List[Tuple[int, int]] ] = []
        for g in range(self.m_zz_groups):
            d = g + 2
            edges_g = [(p, p + d) for p in range(0, max(0, self.n_spatial - d))]
            self.zz_group_edges.append(edges_g)

        # Contiguous pair-doubles per layer with even/odd tiling for coverage
        # even pattern: (0,1),(2,3),...
        # odd  pattern: (1,2),(3,4),...
        self.pair_edges_per_layer: List[List[Tuple[int, int]]] = []
        for l in range(self.layers):
            start = l % 2  # alternate even/odd staggering across layers
            pairs = []
            p = start
            while p + 1 < self.n_spatial:
                pairs.append((p, p + 1))
                p += 2
            if self.max_pairs_per_layer is not None:
                pairs = pairs[: max(0, int(self.max_pairs_per_layer))]
            self.pair_edges_per_layer.append(pairs)

        # Count total parameters
        n_params = 0
        for l in range(self.layers):
            if self.include_xy:
                n_params += len(self.xy_base_edges)
            if self.include_zz:
                n_params += len(self.zz_base_edges)
            # Pair-doubles, one parameter per pair
            n_params += len(self.pair_edges_per_layer[l])
            # Intra-orbital ZZ penalty parameter (eta)
            n_params += 1
            # Grouped global amplitudes (one per group)
            n_params += self.m_xy_groups
            n_params += self.m_zz_groups
        self.n_params = n_params

    def _prepare_hf_state(self) -> None:
        """Prepare a Hartree-Fock bitstring in JW spin-paired ordering."""
        if not self.prepare_hf:
            return
        occ_pairs = self.n_electrons // 2
        extra = self.n_electrons % 2
        bitstr = [0] * self.n_spin_orbitals
        for p in range(min(occ_pairs, self.n_spatial)):
            bitstr[self._up(p)] = 1
            bitstr[self._dn(p)] = 1
        if extra == 1 and occ_pairs < self.n_spatial:
            bitstr[self._up(occ_pairs)] = 1
        qml.BasisState(state=qml.numpy.array(bitstr, dtype=int), wires=range(self.n_spin_orbitals))

    def _apply_xy(self, theta: float, p: int, q: int) -> None:
        """Apply exp(i theta (X_u X_v + Y_u Y_v)) on both spin channels using IsingXX/IsingYY."""
        if p == q:
            return
        phi = -2.0 * theta
        qml.IsingXX(phi=phi, wires=[self._up(p), self._up(q)])
        qml.IsingYY(phi=phi, wires=[self._up(p), self._up(q)])
        qml.IsingXX(phi=phi, wires=[self._dn(p), self._dn(q)])
        qml.IsingYY(phi=phi, wires=[self._dn(p), self._dn(q)])

    def _apply_zz(self, gamma: float, p: int, q: int) -> None:
        """Apply exp(i gamma (Z_p^u+Z_p^d)(Z_q^u+Z_q^d)) as four ZZ terms with same angle."""
        if p == q:
            return
        phi = -2.0 * gamma
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._up(q)])
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._dn(q)])
        qml.IsingZZ(phi=phi, wires=[self._dn(p), self._up(q)])
        qml.IsingZZ(phi=phi, wires=[self._dn(p), self._dn(q)])

    def _apply_pair_double(self, kappa: float, p: int, q: int) -> None:
        """Apply exp(i kappa (P_p^\u2020 P_q + P_q^\u2020 P_p)) using DoubleExcitation.

        Wires order [p_up, p_dn, q_up, q_dn] rotates |1100> <-> |0011| with angle -2*kappa.
        """
        if p == q:
            return
        phi = -2.0 * kappa
        qml.DoubleExcitation(phi=phi, wires=[self._up(p), self._dn(p), self._up(q), self._dn(q)])

    def _apply_intra_orbital_zz(self, eta: float) -> None:
        """Apply exp(i eta sum_p Z_{p,up} Z_{p,down})."""
        phi = -2.0 * eta
        for p in range(self.n_spatial):
            qml.IsingZZ(phi=phi, wires=[self._up(p), self._dn(p)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PC-LRXJ-PD v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of trainable parameters with shape (n_params,).
                Note: do not reassign or modify 'params' itself; index into it sequentially.
        """
        # Initialize HF reference (or leave |0...0>)
        self._prepare_hf_state()

        # Early exit if no qubits
        if self.n_spin_orbitals == 0:
            return

        # Sequentially consume parameters layer by layer
        idx = 0
        for l in range(self.layers):
            # Base XY with per-edge parameters
            if self.include_xy:
                for (p, q) in self.xy_base_edges:
                    theta = params[idx]
                    idx += 1
                    self._apply_xy(theta=theta, p=p, q=q)

            # Base ZZ with per-edge parameters
            if self.include_zz:
                for (p, q) in self.zz_base_edges:
                    gamma = params[idx]
                    idx += 1
                    self._apply_zz(gamma=gamma, p=p, q=q)

            # Pair-doubles with per-pair parameter
            for (p, q) in self.pair_edges_per_layer[l]:
                kappa = params[idx]
                idx += 1
                self._apply_pair_double(kappa=kappa, p=p, q=q)

            # Intra-orbital ZZ penalty shared within layer
            eta = params[idx]
            idx += 1
            self._apply_intra_orbital_zz(eta=eta)

            # Grouped longer-range XY with a single amplitude per group
            for g, edges in enumerate(self.xy_group_edges):
                lam = params[idx]
                idx += 1
                for (p, q) in edges:
                    self._apply_xy(theta=lam, p=p, q=q)

            # Grouped longer-range ZZ with a single amplitude per group
            for g, edges in enumerate(self.zz_group_edges):
                lam = params[idx]
                idx += 1
                for (p, q) in edges:
                    self._apply_zz(gamma=lam, p=p, q=q)

        # Ensure all parameters consumed
        # (No explicit assertion to maintain differentiability-friendly behavior)
