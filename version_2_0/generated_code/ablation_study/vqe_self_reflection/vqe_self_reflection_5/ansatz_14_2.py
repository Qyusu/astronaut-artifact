from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJCoreDBphiOSMMBiasedGcPerBasis(BaseVQEAnsatz):
    """SPJ-Core-DBφ-OS-MM+BiasedGc-perBasis (refined)

    Dual-basis occ–virt XY rounds with per-basis phases, thin oo/vv Givens patch,
    sparse seniority-zero pair layer, diagonal ZZ Jastrow, on-site Jastrow, and a
    single echoed XY–ZZ commutator with per-basis bias scalars (β_A, β_B) and β_ZZ.

    The parameterization is independent of the number of qubits (constant count per layer).

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor (restricted API)
        L (int, optional): number of layers. Defaults to 2.
        use_hf_init (bool, optional): prepare Hartree–Fock occupation as reference. Defaults to True.
        use_commutator (bool, optional): include the echoed single live XY–ZZ commutator block. Defaults to True.

    Notes:
        - Trainable parameters per layer (13 scalars, angles in radians):
          [θ_A, φ0_A, θ_B, φ0_B, θ_patch, κ_MM, φ_pair, γ_ZZ, ζ_on, ε_gc, β_A, β_B, β_ZZ]
        - Total n_params = 13 * L
        - Pairs are constructed from electron count to preserve number and S_z symmetries.
        - initial_params attribute provides a recommended small-angle warm start.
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

        # System sizes via allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.use_hf_init: bool = bool(use_hf_init)
        self.use_commutator: bool = bool(use_commutator)

        # Parameter bookkeeping: 13 parameters per layer (angles)
        self._p_per_layer: int = 13
        self.n_params: int = self.L * self._p_per_layer

        # Pairing utilities
        def even_matching(indices: List[int]) -> List[Tuple[int, int]]:
            pairs: List[Tuple[int, int]] = []
            for k in range(0, len(indices) - 1, 2):
                pairs.append((indices[k], indices[k + 1]))
            return pairs

        def bipartite_matching(nelec: int, total: int, shift: int = 0) -> List[Tuple[int, int]]:
            # Pair occupied [0..nelec-1] with virtual [nelec..total-1], shifted on virtual side
            ne = max(0, min(nelec, total))
            occ = list(range(0, ne))
            virt = list(range(ne, total))
            m = min(len(occ), len(virt))
            if m == 0:
                return []
            vlen = len(virt)
            pairs: List[Tuple[int, int]] = []
            for i in range(m):
                pairs.append((occ[i], virt[(i + (shift % max(1, vlen))) % vlen]))
            return pairs

        N = self.n_qubits
        ne = self.n_electrons

        # A/B: occ-virt bipartite matchings; fallback to ring matchings if empty
        pairs_A = bipartite_matching(ne, N, shift=0)
        pairs_B = bipartite_matching(ne, N, shift=1)
        if len(pairs_A) == 0 or len(pairs_B) == 0:
            all_idx = list(range(N))
            pairs_A = even_matching(all_idx)
            pairs_B = even_matching(all_idx[1:])

        # oo/vv patch: short-range mixing within each sector
        occ_idx = list(range(0, max(0, min(ne, N))))
        virt_idx = list(range(max(0, min(ne, N)), N))
        pairs_oo = even_matching(occ_idx)
        pairs_vv = even_matching(virt_idx)

        # Maximal-matching surrogate overlay: spread entanglement with disjoint pairs
        if N % 2 == 0 and N > 2:
            pairs_overlay = [(i, i + N // 2) for i in range(0, N // 2)]
        else:
            pairs_overlay = even_matching(list(range(N)))

        # ZZ Jastrow uses union of A and B (O(N) edges)
        zz_set = set(tuple(sorted(p)) for p in pairs_A + pairs_B)
        pairs_ZZ = [(p, q) for (p, q) in sorted(zz_set)]

        self.pairs_A: List[Tuple[int, int]] = pairs_A
        self.pairs_B: List[Tuple[int, int]] = pairs_B
        self.pairs_oo: List[Tuple[int, int]] = pairs_oo
        self.pairs_vv: List[Tuple[int, int]] = pairs_vv
        self.pairs_overlay: List[Tuple[int, int]] = pairs_overlay
        self.pairs_ZZ: List[Tuple[int, int]] = pairs_ZZ

        # Prepare HF state if requested
        if self.use_hf_init:
            occ = max(0, min(self.n_electrons, self.n_qubits))
            hf = [1] * occ + [0] * (self.n_qubits - occ)
            self._hf_state = qml.numpy.array(hf, dtype=int)
        else:
            self._hf_state = None

        # Recommended small-angle warm-start parameters per layer
        layer_defaults = [
            0.05,  # θ_A
            0.08,  # φ0_A
            0.04,  # θ_B
            0.08,  # φ0_B
            0.03,  # θ_patch
            0.05,  # κ_MM
            0.25,  # φ_pair
            0.03,  # γ_ZZ
            0.05,  # ζ_on
            0.20,  # ε_gc
            0.02,  # β_A
            0.02,  # β_B
            0.02,  # β_ZZ
        ]
        self.initial_params = qml.numpy.array(layer_defaults * self.L, dtype=float)

    def _apply_xy_pair_with_phase(self, i: int, j: int, angle: qml.numpy.ndarray, phase: qml.numpy.ndarray) -> None:
        # Phase-adjusted XY via local Z rotations sandwiching IsingXY
        qml.RZ(phi=phase / 2.0, wires=i)
        qml.RZ(phi=-phase / 2.0, wires=j)
        qml.IsingXY(phi=angle, wires=[i, j])
        qml.RZ(phi=-phase / 2.0, wires=i)
        qml.RZ(phi=phase / 2.0, wires=j)

    def _xy_block(self, angle_A: qml.numpy.ndarray, phase_A: qml.numpy.ndarray,
                   angle_B: qml.numpy.ndarray, phase_B: qml.numpy.ndarray) -> None:
        for (p, q) in self.pairs_A:
            self._apply_xy_pair_with_phase(p, q, angle=angle_A, phase=phase_A)
        for (p, q) in self.pairs_B:
            self._apply_xy_pair_with_phase(p, q, angle=angle_B, phase=phase_B)

    def _zz_block(self, phi: qml.numpy.ndarray) -> None:
        for (p, q) in self.pairs_ZZ:
            qml.IsingZZ(phi=phi, wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-Core-DBφ-OS-MM+BiasedGc-perBasis ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), trainable angles.
                Layer packing (13 per layer):
                [θ_A, φ0_A, θ_B, φ0_B, θ_patch, κ_MM, φ_pair, γ_ZZ, ζ_on, ε_gc, β_A, β_B, β_ZZ]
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
            beta_A = params[base + 10]
            beta_B = params[base + 11]
            beta_zz = params[base + 12]

            # Dual-basis XY rounds with per-basis phase offsets
            for (p, q) in self.pairs_A:
                self._apply_xy_pair_with_phase(p, q, angle=theta_A, phase=phi0_A)
            for (p, q) in self.pairs_B:
                self._apply_xy_pair_with_phase(p, q, angle=theta_B, phase=phi0_B)

            # Thin oo/vv Givens-style patch
            for (p, q) in self.pairs_oo:
                qml.IsingXY(phi=theta_patch, wires=[p, q])
            for (p, q) in self.pairs_vv:
                qml.IsingXY(phi=theta_patch, wires=[p, q])

            # Phase-shifted seniority-zero pair layer (maximal-matching overlay surrogate)
            for (p, q) in self.pairs_overlay:
                self._apply_xy_pair_with_phase(p, q, angle=kappa_mm, phase=phi_pair)

            # Global ZZ (Jastrow) using A ∪ B edges
            self._zz_block(phi=gamma_zz)

            # On-site Jastrow (tied per layer)
            for w in range(self.n_qubits):
                qml.RZ(phi=zeta_on, wires=w)

            # Single live XY–ZZ commutator with per-basis and ZZ biases
            if self.use_commutator:
                # Effective biased angles inside the commutator
                angle_A_gc = eps_gc * (theta_A + beta_A)
                angle_B_gc = eps_gc * (theta_B + beta_B)
                gamma_gc = eps_gc * (gamma_zz + beta_zz)

                # +ε echo
                self._xy_block(angle_A=angle_A_gc, phase_A=phi0_A, angle_B=angle_B_gc, phase_B=phi0_B)
                self._zz_block(phi=gamma_gc)
                # -ε echo
                self._xy_block(angle_A=-angle_A_gc, phase_A=phi0_A, angle_B=-angle_B_gc, phase_B=phi0_B)
                self._zz_block(phi=-gamma_gc)
