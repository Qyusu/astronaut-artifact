from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJCoreDBphiOSMMBiasedGc(BaseVQEAnsatz):
    """SPJ-Core-DBφ-OS-MM+BiasedGc: Core dual-basis fSim with on-site Jastrow,
    phase-shifted pair (maximal matching) and a single, live XY–ZZ commutator with embedded bias templates.

    Compact, number- and S_z-conserving ansatz using Ising-XY and Ising-ZZ primitives.
    Parameter count is independent of the number of qubits (O(L)).

    Hyperparameters are auto-set to robust defaults; trainable parameters are supplied at runtime.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor (restricted API)
        L (int, optional): number of layers. Defaults to 2.
        use_hf_init (bool, optional): prepare Hartree–Fock occupation as reference. Defaults to True.
        use_commutator (bool, optional): include the echoed single live XY–ZZ commutator block. Defaults to True.

    Notes:
        - Trainable parameters per layer (12 scalars, angles in radians):
            [θ_A, φ0_A, θ_B, φ0_B, θ_patch, κ_MM, φ_pair, γ_ZZ, ζ_on, ε_gc, β_XY, β_ZZ]
        - Total n_params = 12 * L
        - The ansatz preserves particle number and acts with sparse, hardware-efficient pairings.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        use_hf_init: bool = True,
        use_commutator: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes using the restricted API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.use_hf_init: bool = bool(use_hf_init)
        self.use_commutator: bool = bool(use_commutator)

        # Parameter bookkeeping: 12 parameters per layer (angles)
        self._p_per_layer: int = 12
        self.n_params: int = self.L * self._p_per_layer

        # Precompute pairing patterns (hardware-efficient, number-conserving)
        N = self.n_qubits
        ne = max(0, min(self.n_electrons, N))  # clip to [0, N]

        def even_matching(indices: List[int]) -> List[Tuple[int, int]]:
            pairs: List[Tuple[int, int]] = []
            for k in range(0, len(indices) - 1, 2):
                pairs.append((indices[k], indices[k + 1]))
            return pairs

        def bipartite_matching(nelec: int, total: int, shift: int = 0) -> List[Tuple[int, int]]:
            # Pair occupied [0..nelec-1] with virtual [nelec..total-1], shifted on virtual side
            occ = list(range(0, max(0, min(nelec, total))))
            virt = list(range(max(0, min(nelec, total)), total))
            m = min(len(occ), len(virt))
            pairs: List[Tuple[int, int]] = []
            if m == 0:
                return pairs
            vlen = len(virt)
            for i in range(m):
                pairs.append((occ[i], virt[(i + shift) % vlen]))
            return pairs

        # A/B: occ-virt bipartite matchings; fallback to ring matchings if empty
        pairs_A = bipartite_matching(ne, N, shift=0)
        pairs_B = bipartite_matching(ne, N, shift=1)
        if len(pairs_A) == 0 or len(pairs_B) == 0:
            all_idx = list(range(N))
            pairs_A = even_matching(all_idx)
            # disjoint odd matching without wrap-around for hardware-efficiency
            pairs_B = even_matching(all_idx[1:])

        # oo/vv patch: short-range mixing within each sector
        occ_idx = list(range(0, max(0, min(ne, N))))
        virt_idx = list(range(max(0, min(ne, N)), N))
        pairs_oo = even_matching(occ_idx)
        pairs_vv = even_matching(virt_idx)

        # Overlay maximal matching surrogate: long chords when possible (spread entanglement)
        if N % 2 == 0 and N > 2:
            pairs_overlay = [(i, i + N // 2) for i in range(0, N // 2)]
        else:
            pairs_overlay = even_matching(list(range(N)))

        # ZZ Jastrow uses union of A and B (keeps O(N))
        zz_set = set(tuple(sorted(p)) for p in pairs_A + pairs_B)
        pairs_ZZ = [(p, q) for (p, q) in sorted(zz_set)]

        self.pairs_A: List[Tuple[int, int]] = pairs_A
        self.pairs_B: List[Tuple[int, int]] = pairs_B
        self.pairs_oo: List[Tuple[int, int]] = pairs_oo
        self.pairs_vv: List[Tuple[int, int]] = pairs_vv
        self.pairs_overlay: List[Tuple[int, int]] = pairs_overlay
        self.pairs_ZZ: List[Tuple[int, int]] = pairs_ZZ

        # Precompute HF state if requested
        if self.use_hf_init:
            occ = max(0, min(self.n_electrons, self.n_qubits))
            hf = [1] * occ + [0] * (self.n_qubits - occ)
            # Use a plain tuple to avoid array subclass wrapping warnings
            self._hf_state = tuple(hf)
        else:
            self._hf_state = None

    def _apply_xy_pair_with_phase(self, i: int, j: int, angle: qml.numpy.ndarray, phase: qml.numpy.ndarray) -> None:
        # Phase-shifted XY: local Z-rotations sandwiching IsingXY to emulate e^{iφ}(XX+YY) hopping phase
        qml.RZ(phi=phase / 2.0, wires=i)
        qml.RZ(phi=-phase / 2.0, wires=j)
        qml.IsingXY(phi=angle, wires=[i, j])
        qml.RZ(phi=-phase / 2.0, wires=i)
        qml.RZ(phi=phase / 2.0, wires=j)

    def _xy_block(self, angle: qml.numpy.ndarray, phase_A: qml.numpy.ndarray, phase_B: qml.numpy.ndarray) -> None:
        for (p, q) in self.pairs_A:
            self._apply_xy_pair_with_phase(p, q, angle=angle, phase=phase_A)
        for (p, q) in self.pairs_B:
            self._apply_xy_pair_with_phase(p, q, angle=angle, phase=phase_B)

    def _zz_block(self, phi: qml.numpy.ndarray) -> None:
        for (p, q) in self.pairs_ZZ:
            qml.IsingZZ(phi=phi, wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-Core-DBφ-OS-MM+BiasedGc ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), trainable angles.
                Layer packing (12 per layer):
                [θ_A, φ0_A, θ_B, φ0_B, θ_patch, κ_MM, φ_pair, γ_ZZ, ζ_on, ε_gc, β_XY, β_ZZ]
        """
        # Prepare reference state
        if self.use_hf_init and self._hf_state is not None:
            qml.BasisState(state=self._hf_state, wires=list(range(self.n_qubits)))

        # Process each layer
        for l in range(self.L):
            base = l * self._p_per_layer
            theta_A = params[base + 0]
            phi0_A = params[base + 1]
            theta_B = params[base + 2]
            phi0_B = params[base + 3]
            theta_patch = params[base + 4]
            kappa_mm = params[base + 5]
            phi_pair = params[base + 6]
            gamma_zz = params[base + 7]
            zeta_on = params[base + 8]
            eps_gc = params[base + 9]
            beta_xy = params[base + 10]
            beta_zz = params[base + 11]

            # Dual-basis XY rounds with phase offsets (A then B)
            for (p, q) in self.pairs_A:
                self._apply_xy_pair_with_phase(p, q, angle=theta_A, phase=phi0_A)
            for (p, q) in self.pairs_B:
                self._apply_xy_pair_with_phase(p, q, angle=theta_B, phase=phi0_B)

            # oo/vv patch (limited, number-conserving)
            for (p, q) in self.pairs_oo:
                qml.IsingXY(phi=theta_patch, wires=[p, q])
            for (p, q) in self.pairs_vv:
                qml.IsingXY(phi=theta_patch, wires=[p, q])

            # Phase-shifted pair layer with maximal-matching overlay (sparse)
            for (p, q) in self.pairs_overlay:
                self._apply_xy_pair_with_phase(p, q, angle=kappa_mm, phase=phi_pair)

            # Global ZZ (Jastrow) using A ∪ B edges
            self._zz_block(phi=gamma_zz)

            # On-site Jastrow (tied per layer)
            for w in range(self.n_qubits):
                qml.RZ(phi=zeta_on, wires=w)

            # Single live XY–ZZ commutator with embedded biases
            if self.use_commutator:
                # Reuse XY/ZZ patterns, add bias templates; echo with ±eps
                theta_gc = (theta_A + theta_B) + beta_xy
                gamma_gc = gamma_zz + beta_zz

                # +ε echo
                self._xy_block(angle=eps_gc * theta_gc, phase_A=phi0_A, phase_B=phi0_B)
                self._zz_block(phi=eps_gc * gamma_gc)
                # -ε echo
                self._xy_block(angle=-eps_gc * theta_gc, phase_A=phi0_A, phase_B=phi0_B)
                self._zz_block(phi=-eps_gc * gamma_gc)
