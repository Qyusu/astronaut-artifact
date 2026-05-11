from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJ_GC_fSim_DBphi_minDk(BaseVQEAnsatz):
    """SPJ-GC-fSim-DBφ-minδκ ansatz.

    Dual-basis occ–virt fSim-style matchings + phase-shifted pair-hopping (low-rank) + thin oo/vv
    patch + single XY–ZZ commutator + Jastrow ZZ. Number-conserving and JW-order friendly.

    Hyperparameters are kept lightweight and have defaults geared for stable, accurate starts.

    Args:
        device: target device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        n_layers: number of ansatz layers (supports layerwise growth externally)
        pair_rank: low-rank of pair-hopping κ (if None, set to min(2, occ_spatial, virt_spatial))
        min_pair_overlay: small additive overlay δκ applied to each pair-hopping angle
        jastrow_scale: scale for ZZ Jastrow generated from per-qubit weights (trainable)
        phase_scale: scale applied to per-layer pair phase in DoubleExcitationPlus
        prepare_hf: prepare Hartree–Fock reference via BasisState
        use_gaussian_init: apply a fixed small Gaussian-state-like preconditioning layer
        gaussian_init_angle: strength of the fixed preconditioning layer
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 1,
        pair_rank: Optional[int] = None,
        min_pair_overlay: float = 0.02,
        jastrow_scale: float = 0.2,
        phase_scale: float = 0.2,
        prepare_hf: bool = True,
        use_gaussian_init: bool = False,
        gaussian_init_angle: float = 0.1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # core system sizes strictly via allowed methods
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_all: int = self.hamiltonian.get_spin_orbitals()
        n_spin_active: int = self.hamiltonian.get_active_spin_orbitals()
        ne_all: int = self.hamiltonian.get_electrons()
        ne_active: int = self.hamiltonian.get_active_electrons()

        # decide active sizes, falling back to full if actives are not set
        self.n_spin = self.n_qubits  # logical wires used by circuit
        self.n_electrons = ne_active if (ne_active is not None and ne_active > 0) else ne_all
        if self.n_electrons is None:
            # conservative fallback
            self.n_electrons = min(self.n_spin // 2, self.n_spin)

        # indices for occupied/virtual spin orbitals (JW ordering assumed)
        self.occ_spin: List[int] = list(range(max(0, min(self.n_electrons, self.n_spin))))
        self.virt_spin: List[int] = list(range(len(self.occ_spin), self.n_spin))

        # spatial-orbital view for pair-hopping (pairs of (alpha,beta) per spatial orbital)
        self.n_spatial = self.n_spin // 2
        self.occ_spatial = max(0, self.n_electrons // 2)
        self.virt_spatial = max(0, self.n_spatial - self.occ_spatial)

        # hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        if pair_rank is None:
            self.pair_rank: int = max(1, min(2, self.occ_spatial, self.virt_spatial)) if (self.occ_spatial > 0 and self.virt_spatial > 0) else 1
        else:
            self.pair_rank: int = max(1, int(pair_rank))
        self.min_pair_overlay: float = float(min_pair_overlay)
        self.jastrow_scale: float = float(jastrow_scale)
        self.phase_scale: float = float(phase_scale)
        self.prepare_hf: bool = bool(prepare_hf)
        self.use_gaussian_init: bool = bool(use_gaussian_init)
        self.gaussian_init_angle: float = float(gaussian_init_angle)

        # precompute dual-basis occ–virt matchings for IsingXY+IsingZZ (fSim-like)
        self.matching_A, self.matching_B = self._build_occ_virt_matchings()
        self.n_pairs_ov = len(self.matching_A)  # equals len(B)

        # choose one commutator pair (occ last, virt first) if available
        self.comm_pair: Optional[Tuple[int, int]] = None
        if len(self.occ_spin) > 0 and len(self.virt_spin) > 0:
            self.comm_pair = (self.occ_spin[min(len(self.occ_spin) - 1, 0)], self.virt_spin[0])

        # total number of parameters
        self.n_params = self._count_total_params()

    def _build_occ_virt_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Build two disjoint-style matchings between occ and virt spin-orbitals.
        n_occ = len(self.occ_spin)
        n_virt = len(self.virt_spin)
        m = min(n_occ, n_virt)
        match_A: List[Tuple[int, int]] = []
        match_B: List[Tuple[int, int]] = []
        if m == 0:
            return match_A, match_B
        offset_B = max(1, n_virt // 2)
        for i in range(m):
            o = self.occ_spin[i]
            vA = self.virt_spin[i % n_virt]
            vB = self.virt_spin[(i + offset_B) % n_virt]
            match_A.append((o, vA))
            match_B.append((o, vB))
        return match_A, match_B

    def _count_total_params(self) -> int:
        # per-layer counts
        n_pairs_ov = self.n_pairs_ov
        # dual fSim-style: (XY + ZZ) per pair, for two matchings
        p_fsim = 2 * n_pairs_ov * 2  # A and B, each with XY, ZZ
        # thin oo/vv patch: shared XY for each of occ and virt
        p_thin = 2
        # single XY–ZZ commutator
        p_comm = 2 if self.comm_pair is not None else 0
        # low-rank pair-hopping: u_occ (occ_spatial*rank) + v_virt (virt_spatial*rank) + one shared phase
        p_pair = self.pair_rank * (self.occ_spatial + self.virt_spatial) + 1 if (self.occ_spatial > 0 and self.virt_spatial > 0) else 1
        # Jastrow per-qubit weights
        p_jastrow = self.n_spin
        p_per_layer = p_fsim + p_thin + p_comm + p_pair + p_jastrow
        return self.n_layers * p_per_layer

    def _apply_gaussian_init(self) -> None:
        # A lightweight fixed preconditioning that approximates a fermionic Gaussian state
        angle = self.gaussian_init_angle
        # nearest-neighbor XX, YY ring
        for i in range(self.n_spin - 1):
            qml.IsingXX(phi=angle, wires=[i, i + 1])
            qml.IsingYY(phi=angle, wires=[i, i + 1])
        if self.n_spin > 2:
            qml.IsingXX(phi=angle, wires=[0, self.n_spin - 1])
            qml.IsingYY(phi=angle, wires=[0, self.n_spin - 1])

    def _apply_hf(self) -> None:
        # Prepare Hartree–Fock bitstring |11..100..0>
        if self.prepare_hf:
            bitstr = [1 if i < len(self.occ_spin) else 0 for i in range(self.n_spin)]
            qml.BasisState(state=bitstr, wires=range(self.n_spin))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-fSim-DBφ-minδκ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
                Access by index only; do not reassign params.
        """
        import pennylane.numpy as jnp

        # Initialization of the reference state
        self._apply_hf()
        if self.use_gaussian_init and self.n_spin >= 2:
            self._apply_gaussian_init()

        p = 0
        for _layer in range(self.n_layers):
            # 1) Dual-basis occ–virt fSim-style blocks (IsingXY then IsingZZ per pair)
            for (i, j) in self.matching_A:
                theta_xy = params[p]; p += 1
                theta_zz = params[p]; p += 1
                qml.IsingXY(phi=theta_xy, wires=[i, j])
                qml.IsingZZ(phi=theta_zz, wires=[i, j])
            for (i, j) in self.matching_B:
                theta_xy = params[p]; p += 1
                theta_zz = params[p]; p += 1
                qml.IsingXY(phi=theta_xy, wires=[i, j])
                qml.IsingZZ(phi=theta_zz, wires=[i, j])

            # 2) Thin oo/vv patch (shared XY within occ chain and virt chain)
            if len(self.occ_spin) >= 2:
                theta_oo = params[p]; p += 1
                for k in range(len(self.occ_spin) - 1):
                    qml.IsingXY(phi=theta_oo, wires=[self.occ_spin[k], self.occ_spin[k + 1]])
            else:
                # consume param to keep indexing consistent even if no action
                theta_oo = params[p]; p += 1
            if len(self.virt_spin) >= 2:
                theta_vv = params[p]; p += 1
                for k in range(len(self.virt_spin) - 1):
                    qml.IsingXY(phi=theta_vv, wires=[self.virt_spin[k], self.virt_spin[k + 1]])
            else:
                theta_vv = params[p]; p += 1

            # 3) Single XY–ZZ commutator on one occ–virt pair
            if self.comm_pair is not None:
                theta_c_xy = params[p]; p += 1
                theta_c_zz = params[p]; p += 1
                qml.IsingXY(phi=theta_c_xy, wires=[self.comm_pair[0], self.comm_pair[1]])
                qml.IsingZZ(phi=theta_c_zz, wires=[self.comm_pair[0], self.comm_pair[1]])

            # 4) Phase-shifted pair-hopping with low-rank κ and per-layer phase
            #    κ_{ia} = sum_t u_occ[i,t] * v_virt[a,t] + min_pair_overlay
            #    Then apply DoubleExcitation(κ_{ia}) followed by DoubleExcitationPlus(phase_scale * φ_layer)
            if self.occ_spatial > 0 and self.virt_spatial > 0:
                # read u_occ and v_virt factors
                u_occ_list = [[None for _ in range(self.pair_rank)] for __ in range(self.occ_spatial)]
                v_virt_list = [[None for _ in range(self.pair_rank)] for __ in range(self.virt_spatial)]
                for t in range(self.pair_rank):
                    for i in range(self.occ_spatial):
                        u_occ_list[i][t] = params[p]
                        p += 1
                    for a in range(self.virt_spatial):
                        v_virt_list[a][t] = params[p]
                        p += 1
                u_occ = jnp.stack([jnp.stack(row) for row in u_occ_list]) if self.occ_spatial > 0 else jnp.zeros((0, self.pair_rank))
                v_virt = jnp.stack([jnp.stack(row) for row in v_virt_list]) if self.virt_spatial > 0 else jnp.zeros((0, self.pair_rank))
                phi_layer = params[p]; p += 1

                # apply across all occ-virt spatial pairs
                for i_sp in range(self.occ_spatial):
                    o_alpha = 2 * i_sp
                    o_beta = 2 * i_sp + 1
                    for a_sp in range(self.virt_spatial):
                        v_sp = self.occ_spatial + a_sp
                        v_alpha = 2 * v_sp
                        v_beta = 2 * v_sp + 1
                        # rank-aggregated amplitude
                        kappa = jnp.dot(u_occ[i_sp, :], v_virt[a_sp, :]) + self.min_pair_overlay
                        qml.DoubleExcitation(phi=kappa, wires=[o_alpha, o_beta, v_alpha, v_beta])
                        qml.DoubleExcitationPlus(phi=self.phase_scale * phi_layer, wires=[o_alpha, o_beta, v_alpha, v_beta])
            else:
                # still consume the shared phase parameter for indexing consistency
                phi_layer = params[p]; p += 1

            # 5) Jastrow ZZ from per-qubit weights (outer-product form)
            gamma_list = []
            for q in range(self.n_spin):
                gamma_list.append(params[p])
                p += 1
            gamma = jnp.stack(gamma_list) if self.n_spin > 0 else jnp.zeros((0,))
            for i in range(self.n_spin):
                for j in range(i + 1, self.n_spin):
                    angle = self.jastrow_scale * gamma[i] * gamma[j]
                    qml.IsingZZ(phi=angle, wires=[i, j])

        # ensure we consumed all parameters in debugging scenarios
        # (no explicit assertion to avoid side effects in compiled contexts)
