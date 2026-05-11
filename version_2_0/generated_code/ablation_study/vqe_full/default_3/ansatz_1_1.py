from typing import List, Optional, Tuple, Set, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PGSCirculantV12(BaseVQEAnsatz):
    """PGS-Circulant v1.2 ansatz: spectrally-adaptive projected screening core with
    mapping-aware circulant booster (hardware-efficient, spin-paired, ring-ordered).

    This implementation provides a number-preserving paired-XY core with optional ZZ
    couplings and shared-phase rotations, followed by a circulant booster that ties
    parameters per ring distance. The layout is independent of problem size and adapts
    automatically to any number of qubits provided by the molecular Hamiltonian.

    Hyperparameters are set to robust defaults intended to provide strong accuracy across
    small- to medium-sized systems, while keeping parameter growth modest.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods)
        layers_main: number of main layers (paired XY/ZZ + per-qubit phases)
        main_distances: ring distances used in the main layers; if None, adaptive defaults
        circulant_distances: distances for circulant booster (shared params per distance);
            if None, uses logarithmic distances not already in main_distances
        include_ZZ: include paired ZZ couplings in main layers
        initial_state: 'HF' to prepare Hartree-Fock occupation (default) or 'zero'
        mapping: fermion-to-qubit mapping label for cost modelling/logging ('JW' or 'BK')
        orbital_order: optional custom orbital order (permutation of 0..M-1) for the ring
            layout; if None, use natural order

    Notes:
        - Qubit ordering is interleaved spin: [1α,1β,2α,2β,...,Mα,Mβ].
        - Paired-XY is implemented via commuting IsingXX+IsingYY blocks with the same angle.
        - Paired-ZZ uses IsingZZ with shared angle on α and β.
        - Circulant booster ties a single parameter per distance tier and applies across all
          pairs (p, p+d) around the orbital ring.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_main: int = 2,
        main_distances: Optional[List[int]] = None,
        circulant_distances: Optional[List[int]] = None,
        include_ZZ: bool = True,
        initial_state: str = "HF",
        mapping: str = "JW",
        orbital_order: Optional[List[int]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (use only allowed API)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(0, self.n_qubits // 2)  # number of spatial orbitals

        # Store hyperparameters
        self.layers_main: int = max(0, int(layers_main))
        self.include_ZZ: bool = bool(include_ZZ)
        self.initial_state: str = initial_state
        self.mapping: str = mapping

        # Orbital order: permutation of 0..M-1 (interleaved spin mapping is fixed)
        if orbital_order is not None and len(orbital_order) == self.M:
            self.orbital_order: List[int] = list(orbital_order)
        else:
            self.orbital_order = list(range(self.M))

        # Default main distances: favor local + short-range mixing
        if main_distances is None:
            if self.M >= 4:
                self.main_distances: List[int] = [1, 2]
            elif self.M >= 2:
                self.main_distances = [1]
            else:
                self.main_distances = []
        else:
            self.main_distances = self._sanitize_distances(main_distances)

        # Default circulant distances: logarithmic set, excluding those in main_distances
        if circulant_distances is None:
            log_ds: List[int] = []
            d = 1
            max_d = max(1, self.M // 2)
            while d <= max_d:
                log_ds.append(d)
                d *= 2
            self.circ_distances: List[int] = [
                x for x in log_ds if x not in set(self.main_distances)
            ]
        else:
            self.circ_distances = self._sanitize_distances(circulant_distances)

        # Precompute main-layer unique unordered orbital pairs for each distance
        self.main_xy_pairs: List[Tuple[int, int]] = []
        for d in self.main_distances:
            self.main_xy_pairs.extend(self._unique_pairs_at_distance(d))

        # ZZ pairs mirror XY pairs if enabled
        self.main_zz_pairs: List[Tuple[int, int]] = self.main_xy_pairs if self.include_ZZ else []

        # Compute parameter counts
        n_xy = self.layers_main * len(self.main_xy_pairs)
        n_zz = self.layers_main * len(self.main_zz_pairs)
        n_phi = self.layers_main * self.n_qubits
        n_kappa = len(self.circ_distances)
        self.n_params = n_xy + n_zz + n_phi + n_kappa

    def _sanitize_distances(self, distances: List[int]) -> List[int]:
        """Keep valid unique distances within ring (1..floor(M/2))."""
        if self.M <= 1:
            return []
        max_d = self.M // 2
        seen: Set[int] = set()
        out: List[int] = []
        for d in distances:
            if not isinstance(d, int):
                continue
            if d < 1 or d > max_d:
                continue
            if d not in seen:
                seen.add(d)
                out.append(d)
        return out

    def _unique_pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        """Return unique unordered orbital pairs (p,q) on the ring with modular distance d.
        Orbital indices are with respect to self.orbital_order (0..M-1).
        """
        pairs: List[Tuple[int, int]] = []
        seen: Set[Tuple[int, int]] = set()
        if self.M <= 1:
            return pairs
        # Work on ring index, then map through orbital_order
        for p_idx in range(self.M):
            q_idx = (p_idx + d) % self.M
            p_orb = self.orbital_order[p_idx]
            q_orb = self.orbital_order[q_idx]
            a, b = (p_orb, q_orb) if p_orb < q_orb else (q_orb, p_orb)
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    @staticmethod
    def _alpha_wire(orb: int) -> int:
        return 2 * orb

    @staticmethod
    def _beta_wire(orb: int) -> int:
        return 2 * orb + 1

    def _prepare_reference(self) -> None:
        """Prepare the reference state. Default: Hartree-Fock occupation in interleaved spin order."""
        if self.initial_state.lower() == "zero":
            return
        # Active electrons if available, else total electrons
        ne = self.hamiltonian.get_active_electrons()
        if not isinstance(ne, int) or ne <= 0:
            ne = self.hamiltonian.get_electrons()
            if not isinstance(ne, int) or ne < 0:
                ne = 0
        ne = max(0, min(ne, self.n_qubits))
        occ = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        if ne > 0:
            occ[:ne] = 1  # fill lowest spin orbitals in interleaved order
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def _apply_xy_pair(self, orb_p: int, orb_q: int, angle: float) -> None:
        """Apply paired XY (alpha and beta) via commuting IsingXX+IsingYY blocks with shared angle."""
        ia = self._alpha_wire(orb_p)
        ja = self._alpha_wire(orb_q)
        ib = self._beta_wire(orb_p)
        jb = self._beta_wire(orb_q)
        # Alpha pair
        qml.IsingXX(phi=angle, wires=[ia, ja])
        qml.IsingYY(phi=angle, wires=[ia, ja])
        # Beta pair
        qml.IsingXX(phi=angle, wires=[ib, jb])
        qml.IsingYY(phi=angle, wires=[ib, jb])

    def _apply_zz_pair(self, orb_p: int, orb_q: int, angle: float) -> None:
        ia = self._alpha_wire(orb_p)
        ja = self._alpha_wire(orb_q)
        ib = self._beta_wire(orb_p)
        jb = self._beta_wire(orb_q)
        # Alpha pair
        qml.IsingZZ(phi=angle, wires=[ia, ja])
        # Beta pair
        qml.IsingZZ(phi=angle, wires=[ib, jb])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PGS-Circulant v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
                Ordering:
                    - For each main layer ℓ=0..L-1:
                        * XY: angles for all main XY pairs (in self.main_xy_pairs order)
                        * ZZ: angles for all main ZZ pairs (mirrors XY pairs if enabled)
                        * PHASES: per-qubit RZ on all wires 0..n_qubits-1
                    - CIRCULANT booster: shared κ_d for each distance in self.circ_distances
        """
        # 1) Prepare reference state
        self._prepare_reference()

        # 2) Unpack params and apply main layers
        idx = 0
        for _layer in range(self.layers_main):
            # XY blocks
            for (p, q) in self.main_xy_pairs:
                theta = params[idx]
                idx += 1
                self._apply_xy_pair(orb_p=p, orb_q=q, angle=theta)
            # ZZ blocks (optional)
            if self.include_ZZ:
                for (p, q) in self.main_zz_pairs:
                    zeta = params[idx]
                    idx += 1
                    self._apply_zz_pair(orb_p=p, orb_q=q, angle=zeta)
            # Per-qubit Z phases
            for w in range(self.n_qubits):
                phi = params[idx]
                idx += 1
                qml.RZ(phi=phi, wires=w)

        # 3) Circulant booster: shared parameter per distance tier
        #    Apply across all oriented ring pairs (p -> p + d) for p=0..M-1
        for d in self.circ_distances:
            if self.M <= 1:
                break
            kappa_d = params[idx]
            idx += 1
            # Operate in ring index then map to orbital labels
            for p_idx in range(self.M):
                q_idx = (p_idx + d) % self.M
                p_orb = self.orbital_order[p_idx]
                q_orb = self.orbital_order[q_idx]
                self._apply_xy_pair(orb_p=p_orb, orb_q=q_orb, angle=kappa_d)
