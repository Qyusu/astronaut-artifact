from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SBJS2PE(BaseVQEAnsatz):
    """SBJ-S2-PE (Second-Order Backflow with Spin-Adapted Spatial Jastrow, Pair-Hopping, and Paired OV Exchange)

    A block-echo ansatz with a spin-adapted orbital-rotation mixer (U_mix) and an
    optional Jastrow-like correlator U_J^{(opt)} in second-order echo form:
        U_mix(φ/2) U_J(γ/2) U_mix(-φ) U_J(γ/2) U_mix(φ/2)

    Default correlator uses spatial-number Jastrow terms exp(-i γ n_p n_q).
    Options:
        - jastrow_mode = 'number' (default): e^{-i γ n_p n_q}
        - jastrow_mode = 'pairhop': e^{-i γ (P_p^\dagger P_q + h.c.)}
        - jastrow_mode = 'su2': e^{-i γ S_p · S_q} (Heisenberg-like per spin via XX/YY/ZZ)

    Hyperparameters are independent of the qubit count; edges/pairs are generated
    algorithmically from the number of spatial orbitals.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_blocks (int, optional): number of BCH-echo blocks B. Default is 2.
        jastrow_mode (str, optional): 'number'|'pairhop'|'su2'. Default 'number'.
        distances_jastrow (Optional[List[int]], optional): list of spatial distances d to include
            for Jastrow/pair-hopping/SU(2) couplings. If None, set to a conservative default
            based on system size. Default None.
        enable_mixer (bool, optional): whether to include U_mix Givens chain. Default True.
        mix_connectivity (str, optional): 'chain' or 'all_to_all' for orbital-rotation mixer.
            Default 'chain'.
        spin_ordering (str, optional): 'interleaved' for (pα,pβ) per spatial orbital (default),
            or 'block' for (all α, then all β). Default 'interleaved'.
        su2_trotter_steps (int, optional): Suzuki steps for SU(2) option. Default 1.
        su2_trotter_order (int, optional): 1 or 2 (symmetric) for SU(2). Default 2.

    Notes:
        - Hartree–Fock reference |HF> is prepared by occupying the first N_e active spin orbitals.
        - Parameters are arranged per block and per selected edge; total parameter count is
          computed automatically in __init__ and stored in self.n_params.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        jastrow_mode: str = "number",
        distances_jastrow: Optional[List[int]] = None,
        enable_mixer: bool = True,
        mix_connectivity: str = "chain",
        spin_ordering: str = "interleaved",
        su2_trotter_steps: int = 1,
        su2_trotter_order: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Active-space sizes
        self.n_spin_orbitals = self.hamiltonian.get_active_spin_orbitals()
        self.n_spatial = max(1, self.n_spin_orbitals // 2)
        self.n_electrons = self.hamiltonian.get_active_electrons()

        # Hyperparameters
        self.n_blocks = max(1, int(n_blocks))
        self.jastrow_mode = jastrow_mode.lower()
        if self.jastrow_mode not in {"number", "pairhop", "su2"}:
            self.jastrow_mode = "number"
        self.enable_mixer = bool(enable_mixer)
        self.mix_connectivity = mix_connectivity.lower()
        if self.mix_connectivity not in {"chain", "all_to_all"}:
            self.mix_connectivity = "chain"
        self.spin_ordering = spin_ordering.lower()
        if self.spin_ordering not in {"interleaved", "block"}:
            self.spin_ordering = "interleaved"
        self.su2_trotter_steps = max(1, int(su2_trotter_steps))
        self.su2_trotter_order = 2 if int(su2_trotter_order) == 2 else 1

        # Default distances selection tuned for accuracy vs cost
        if distances_jastrow is None:
            # Conservative, accuracy-friendly default: include d=1 always; add d=2 for N_sp>=4
            # and d=3 for N_sp>=6 (typical near-neighbor correlation coverage)
            ds: List[int] = [1]
            if self.n_spatial >= 4:
                ds.append(2)
            if self.n_spatial >= 6:
                ds.append(3)
            self.distances_jastrow = ds
        else:
            self.distances_jastrow = sorted({int(abs(d)) for d in distances_jastrow if int(abs(d)) > 0})
            if len(self.distances_jastrow) == 0:
                self.distances_jastrow = [1]

        # Build edge sets (spatial-orbital indices)
        self.mix_edges: List[Tuple[int, int]] = self._build_mixer_edges()
        self.jastrow_edges: List[Tuple[int, int]] = self._build_distance_edges(self.distances_jastrow)

        # Parameter count per block
        self.n_phi_per_block = len(self.mix_edges) if self.enable_mixer else 0
        self.n_gamma_per_block = len(self.jastrow_edges)

        # Total parameter count
        self.n_params = self.n_blocks * (self.n_phi_per_block + self.n_gamma_per_block)

    # ------------------------- helper: mapping and edges -------------------------
    def _wires_spatial(self, p: int) -> Tuple[int, int]:
        """Return (alpha, beta) wire indices for spatial orbital p."""
        if self.spin_ordering == "block":
            a = p
            b = p + self.n_spatial
        else:  # interleaved
            a = 2 * p
            b = 2 * p + 1
        return a, b

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        if not self.enable_mixer:
            return []
        edges: List[Tuple[int, int]] = []
        if self.mix_connectivity == "all_to_all":
            for p in range(self.n_spatial):
                for q in range(p + 1, self.n_spatial):
                    edges.append((p, q))
        else:  # chain
            for p in range(self.n_spatial - 1):
                edges.append((p, p + 1))
        return edges

    def _build_distance_edges(self, distances: List[int]) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_spatial <= 1:
            return edges
        max_d = max(distances) if len(distances) > 0 else 1
        for p in range(self.n_spatial):
            for d in range(1, max_d + 1):
                if d in distances:
                    q = p + d
                    if q < self.n_spatial:
                        edges.append((p, q))
        return edges

    # ------------------------- helper: initial state -------------------------
    def _prepare_hf(self) -> None:
        """Prepare a closed-shell HF reference by flipping the first N_e spin orbitals."""
        n_e = int(self.n_electrons)
        n_e = max(0, min(n_e, self.n_spin_orbitals))
        for w in range(n_e):
            qml.PauliX(wires=w)

    # ------------------------- helper: unitary blocks -------------------------
    def _apply_mixer(self, phis_for_block: List[float], scale: float = 1.0) -> None:
        if not self.enable_mixer or self.n_phi_per_block == 0:
            return
        # Apply spin-adapted orbital Givens rotations on selected edges
        for idx, (p, q) in enumerate(self.mix_edges):
            phi = scale * phis_for_block[idx]
            pa, pb = self._wires_spatial(p)
            qa, qb = self._wires_spatial(q)
            qml.OrbitalRotation(phi=phi, wires=[pa, pb, qa, qb])

    def _apply_jastrow_number_pair(self, p: int, q: int, gamma: float) -> None:
        """Exact implementation of e^{-i γ n_p n_q} via Z and ZZ terms (global phase ignored)."""
        pa, pb = self._wires_spatial(p)
        qa, qb = self._wires_spatial(q)
        # Single-qubit Z contributions: exp(+i (γ/2) Z) on each involved spin orbital
        for w in (pa, pb, qa, qb):
            qml.RZ(phi=-gamma, wires=w)  # RZ(-γ) = exp(+i (γ/2) Z)
        # Cross ZZ contributions: exp(-i (γ/4) Z⊗Z) → IsingZZ(φ=γ/2)
        zz_phi = 0.5 * gamma
        qml.IsingZZ(phi=zz_phi, wires=[pa, qa])
        qml.IsingZZ(phi=zz_phi, wires=[pa, qb])
        qml.IsingZZ(phi=zz_phi, wires=[pb, qa])
        qml.IsingZZ(phi=zz_phi, wires=[pb, qb])

    def _apply_pair_hop_pair(self, p: int, q: int, theta: float) -> None:
        """Implement e^{-i θ (P_p^† P_q + h.c.)} as a fermionic double excitation q→p."""
        pa, pb = self._wires_spatial(p)
        qa, qb = self._wires_spatial(q)
        # Annihilate from qα,qβ and create in pα,pβ
        qml.FermionicDoubleExcitation(weight=theta, wires1=[qa, qb], wires2=[pa, pb])

    def _apply_su2_pair(self, p: int, q: int, gamma: float) -> None:
        """Heisenberg-like SU(2) coupling per spin with Suzuki-Trotter expansion."""
        pa, pb = self._wires_spatial(p)
        qa, qb = self._wires_spatial(q)

        def heisenberg_pair(phi: float, wa: int, wb: int) -> None:
            if self.su2_trotter_order == 2:
                # Symmetric second-order step
                qml.IsingXX(phi=0.5 * phi, wires=[wa, wb])
                qml.IsingYY(phi=0.5 * phi, wires=[wa, wb])
                qml.IsingZZ(phi=phi, wires=[wa, wb])
                qml.IsingYY(phi=0.5 * phi, wires=[wa, wb])
                qml.IsingXX(phi=0.5 * phi, wires=[wa, wb])
            else:
                # First-order
                qml.IsingXX(phi=phi, wires=[wa, wb])
                qml.IsingYY(phi=phi, wires=[wa, wb])
                qml.IsingZZ(phi=phi, wires=[wa, wb])

        step = gamma / float(self.su2_trotter_steps)
        for _ in range(self.su2_trotter_steps):
            heisenberg_pair(step, pa, qa)
            heisenberg_pair(step, pb, qb)

    def _apply_jastrow_block(self, gammas_for_block: List[float], scale: float = 1.0) -> None:
        for idx, (p, q) in enumerate(self.jastrow_edges):
            g = scale * gammas_for_block[idx]
            if self.jastrow_mode == "number":
                self._apply_jastrow_number_pair(p, q, g)
            elif self.jastrow_mode == "pairhop":
                self._apply_pair_hop_pair(p, q, g)
            else:  # su2
                self._apply_su2_pair(p, q, g)

    # ------------------------- main circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SBJ-S2-PE ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), ordered as
                [block_0_phi..., block_0_gamma..., block_1_phi..., block_1_gamma..., ...]
        """
        # Prepare HF reference
        self._prepare_hf()

        # Early exit if no parameters/edges
        if self.n_params == 0:
            return

        # Unpack parameters per block
        phi_block_size = self.n_phi_per_block
        gamma_block_size = self.n_gamma_per_block
        block_size = phi_block_size + gamma_block_size

        # Iterate over blocks with BCH echo structure
        for b in range(self.n_blocks):
            base = b * block_size
            phi_params_block: List[float] = []
            gamma_params_block: List[float] = []
            if phi_block_size > 0:
                phi_params_block = [params[base + i] for i in range(phi_block_size)]
            if gamma_block_size > 0:
                gamma_params_block = [params[base + phi_block_size + i] for i in range(gamma_block_size)]

            # U_mix(φ/2)
            if phi_block_size > 0:
                self._apply_mixer(phi_params_block, scale=0.5)
            # U_J(γ/2)
            if gamma_block_size > 0:
                self._apply_jastrow_block(gamma_params_block, scale=0.5)
            # U_mix(-φ)
            if phi_block_size > 0:
                self._apply_mixer(phi_params_block, scale=-1.0)
            # U_J(γ/2)
            if gamma_block_size > 0:
                self._apply_jastrow_block(gamma_params_block, scale=0.5)
            # U_mix(φ/2)
            if phi_block_size > 0:
                self._apply_mixer(phi_params_block, scale=0.5)
