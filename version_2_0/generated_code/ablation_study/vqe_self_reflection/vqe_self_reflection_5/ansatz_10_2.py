from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJ_GC_fSim_DBphi_ortho(BaseVQEAnsatz):
    """SPJ-GC-fSim-DBφ-ortho (refined) ansatz.

    Orthogonalized dual occ–virt fSim blocks + thin oo/vv Givens patches + low-rank
    phase-shifted pair-hopping + low-rank ZZ Jastrow + single XY–ZZ commutator.

    Design is qubit-count agnostic; parameters scale O(N^2) per layer. Defaults are
    chosen for robust/high-accuracy starts (HF prep + small Gaussian preconditioner).

    Args:
        device: wrapped device
        hamiltonian: MolecularHamiltonian (access via allowed get_* methods only)
        n_layers: number of ansatz layers (supports layerwise growth externally)
        r_oo: thin patch rank for occupied manifold XY chains (<=2 recommended)
        r_vv: thin patch rank for virtual manifold XY chains (<=2 recommended)
        pair_rank: low-rank for pair-hopping factorization; if None, set adaptively
        jastrow_rank: low-rank for ZZ Jastrow factorization (Cholesky-like)
        jastrow_scale: global scale for Jastrow angles
        min_pair_overlay: small κ overlay to avoid dead directions
        pair_phase_scale: scale for layer pair phase applied via DoubleExcitationPlus
        prepare_hf: prepare Hartree–Fock |11..100..0> as reference
        use_gaussian_init: apply a fixed small Gaussian-style preconditioner
        gaussian_init_angle: strength of the Gaussian preconditioning layer
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 1,
        r_oo: int = 1,
        r_vv: int = 1,
        pair_rank: Optional[int] = None,
        jastrow_rank: Optional[int] = None,
        jastrow_scale: float = 0.2,
        min_pair_overlay: float = 0.02,
        pair_phase_scale: float = 0.25,
        prepare_hf: bool = True,
        use_gaussian_init: bool = True,
        gaussian_init_angle: float = 0.08,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes via allowed methods only
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_all = self.hamiltonian.get_spin_orbitals()
        n_spin_active = self.hamiltonian.get_active_spin_orbitals()
        ne_all = self.hamiltonian.get_electrons()
        ne_active = self.hamiltonian.get_active_electrons()

        # logical wires used by the ansatz
        self.n_spin: int = self.n_qubits

        # electron count (fallback to full if active unspecified)
        self.n_electrons: int = ne_active if (ne_active is not None and ne_active > 0) else (ne_all if ne_all is not None else 0)
        self.n_electrons = max(0, min(self.n_electrons, self.n_spin))

        # spin-orbital partitions (Jordan–Wigner, interleaved spin per spatial orbital)
        self.occ_spin: List[int] = list(range(self.n_electrons))
        self.virt_spin: List[int] = list(range(self.n_electrons, self.n_spin))

        # spatial orbitals (2 spin wires per spatial orbital assumed)
        self.n_spatial: int = self.n_spin // 2
        self.occ_spatial: int = max(0, self.n_electrons // 2)
        self.virt_spatial: int = max(0, self.n_spatial - self.occ_spatial)

        # hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.r_oo: int = max(0, int(r_oo))
        self.r_vv: int = max(0, int(r_vv))
        if pair_rank is None:
            self.pair_rank: int = max(1, min(2, self.occ_spatial, self.virt_spatial)) if (self.occ_spatial > 0 and self.virt_spatial > 0) else 1
        else:
            self.pair_rank: int = max(1, int(pair_rank))
        if jastrow_rank is None:
            self.jastrow_rank: int = max(1, min(2, self.n_spatial)) if self.n_spatial > 0 else 1
        else:
            self.jastrow_rank: int = max(1, int(jastrow_rank))
        self.jastrow_scale: float = float(jastrow_scale)
        self.min_pair_overlay: float = float(min_pair_overlay)
        self.pair_phase_scale: float = float(pair_phase_scale)
        self.prepare_hf: bool = bool(prepare_hf)
        self.use_gaussian_init: bool = bool(use_gaussian_init)
        self.gaussian_init_angle: float = float(gaussian_init_angle)

        # build two disjoint-style occ–virt matchings (graph-orthogonal via virtual shift)
        self.matching_A, self.matching_B = self._build_occ_virt_matchings()
        self.n_pairs_ov: int = len(self.matching_A)

        # parameter count
        self.n_params: int = self._count_total_params()

    def _build_occ_virt_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        n_occ = len(self.occ_spin)
        n_virt = len(self.virt_spin)
        m = min(n_occ, n_virt)
        A: List[Tuple[int, int]] = []
        B: List[Tuple[int, int]] = []
        if m == 0 or n_virt == 0:
            return A, B
        # A: direct pairing
        for i in range(m):
            A.append((self.occ_spin[i], self.virt_spin[i % n_virt]))
        # B: rotated virtual indices to enforce edge-disjointness
        offset = max(1, n_virt // 2)
        for i in range(m):
            B.append((self.occ_spin[i], self.virt_spin[(i + offset) % n_virt]))
        return A, B

    def _count_total_params(self) -> int:
        # fSim-like dual matchings: (XY + ZZ) per edge, twice (A,B)
        p_fsim = 4 * self.n_pairs_ov
        # thin patches (shared angles per rank per manifold)
        p_thin = self.r_oo + self.r_vv
        # pair-hopping low-rank + layer phase (or just phase if no pairs)
        if self.occ_spatial > 0 and self.virt_spatial > 0:
            p_pair = self.pair_rank * (self.occ_spatial + self.virt_spatial + 1) + 1  # +1 per-rank coeff, +1 phase
        else:
            p_pair = 1  # keep phase parameter for indexing consistency
        # Jastrow low-rank (per-rank scale + per-qubit vector)
        p_jast = self.jastrow_rank * (1 + self.n_spin)
        # single commutator epsilon per layer
        p_comm = 1
        per_layer = p_fsim + p_thin + p_pair + p_jast + p_comm
        return self.n_layers * per_layer

    def _apply_hf(self) -> None:
        if self.prepare_hf:
            bitstr = [1 if i < len(self.occ_spin) else 0 for i in range(self.n_spin)]
            qml.BasisState(state=bitstr, wires=range(self.n_spin))

    def _apply_gaussian_init(self) -> None:
        if not self.use_gaussian_init or self.n_spin < 2:
            return
        ang = self.gaussian_init_angle
        for i in range(self.n_spin - 1):
            qml.IsingXX(phi=ang, wires=[i, i + 1])
            qml.IsingYY(phi=ang, wires=[i, i + 1])
        if self.n_spin > 2:
            qml.IsingXX(phi=ang, wires=[0, self.n_spin - 1])
            qml.IsingYY(phi=ang, wires=[0, self.n_spin - 1])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SPJ-GC-fSim-DBφ-ortho (refined) circuit.

        Args:
            params: flat trainable vector of shape (n_params,). Do not reassign.
        """
        # reference preparation
        self._apply_hf()
        self._apply_gaussian_init()

        p = 0
        for _L in range(self.n_layers):
            # 1) Dual occ–virt fSim-style (XY + ZZ) using disjoint matchings A and B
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

            # 2) Thin oo/vv XY patches with small ranks
            for _r in range(self.r_oo):
                angle_oo = params[p]; p += 1
                if len(self.occ_spin) >= 2:
                    for k in range(len(self.occ_spin) - 1):
                        qml.IsingXY(phi=angle_oo, wires=[self.occ_spin[k], self.occ_spin[k + 1]])
            for _r in range(self.r_vv):
                angle_vv = params[p]; p += 1
                if len(self.virt_spin) >= 2:
                    for k in range(len(self.virt_spin) - 1):
                        qml.IsingXY(phi=angle_vv, wires=[self.virt_spin[k], self.virt_spin[k + 1]])

            # 3) Low-rank pair-hopping with per-layer phase
            if self.occ_spatial > 0 and self.virt_spatial > 0 and self.n_spatial >= 2:
                # collect rank factors for efficiency
                occ_fac: List[List[qml.numpy.ndarray]] = []  # [rank][occ_spatial]
                virt_fac: List[List[qml.numpy.ndarray]] = []  # [rank][virt_spatial]
                coeffs: List[qml.numpy.ndarray] = []
                for k in range(self.pair_rank):
                    occ_vec_k: List[qml.numpy.ndarray] = []
                    for i_sp in range(self.occ_spatial):
                        occ_vec_k.append(params[p]); p += 1
                    virt_vec_k: List[qml.numpy.ndarray] = []
                    for a_sp in range(self.virt_spatial):
                        virt_vec_k.append(params[p]); p += 1
                    c_k = params[p]; p += 1
                    occ_fac.append(occ_vec_k)
                    virt_fac.append(virt_vec_k)
                    coeffs.append(c_k)
                phi_layer = params[p]; p += 1

                for i_sp in range(self.occ_spatial):
                    o_a = 2 * i_sp
                    o_b = 2 * i_sp + 1
                    if o_b >= self.n_spin:
                        continue
                    for a_sp in range(self.virt_spatial):
                        v_sp = self.occ_spatial + a_sp
                        v_a = 2 * v_sp
                        v_b = 2 * v_sp + 1
                        if v_b >= self.n_spin:
                            continue
                        kappa = 0.0
                        for k in range(self.pair_rank):
                            kappa = kappa + coeffs[k] * occ_fac[k][i_sp] * virt_fac[k][a_sp]
                        kappa = kappa + self.min_pair_overlay
                        qml.DoubleExcitation(phi=kappa, wires=[o_a, o_b, v_a, v_b])
                        qml.DoubleExcitationPlus(phi=self.pair_phase_scale * phi_layer, wires=[o_a, o_b, v_a, v_b])
            else:
                # still consume the phase parameter for consistent indexing
                phi_layer = params[p]; p += 1

            # 4) Low-rank ZZ Jastrow
            for t in range(self.jastrow_rank):
                b_t = params[p]; p += 1
                l_t: List[qml.numpy.ndarray] = []
                for q in range(self.n_spin):
                    l_t.append(params[p]); p += 1
                for i in range(self.n_spin):
                    for j in range(i + 1, self.n_spin):
                        angle = self.jastrow_scale * b_t * l_t[i] * l_t[j]
                        qml.IsingZZ(phi=angle, wires=[i, j])

            # 5) Single XY–ZZ commutator using ov pairs and a single epsilon
            eps = params[p]; p += 1
            if self.n_pairs_ov > 0:
                # +epsilon passes
                for (i, j) in self.matching_A:
                    qml.IsingXY(phi=eps, wires=[i, j])
                for (i, j) in self.matching_B:
                    qml.IsingXY(phi=eps, wires=[i, j])
                for (i, j) in self.matching_A:
                    qml.IsingZZ(phi=eps, wires=[i, j])
                for (i, j) in self.matching_B:
                    qml.IsingZZ(phi=eps, wires=[i, j])
                # -epsilon passes (approximate inverse)
                for (i, j) in self.matching_A:
                    qml.IsingZZ(phi=-eps, wires=[i, j])
                for (i, j) in self.matching_B:
                    qml.IsingZZ(phi=-eps, wires=[i, j])
                for (i, j) in self.matching_A:
                    qml.IsingXY(phi=-eps, wires=[i, j])
                for (i, j) in self.matching_B:
                    qml.IsingXY(phi=-eps, wires=[i, j])

        # end of circuit; no measurements here
