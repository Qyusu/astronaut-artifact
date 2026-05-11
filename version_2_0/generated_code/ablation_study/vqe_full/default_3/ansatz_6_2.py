from typing import List, Optional, Sequence, Tuple, Set, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SymOVSU2LSv3Ansatz(BaseVQEAnsatz):
    """Sym-OVSU2-LS-v3: Symmetric OV front layer with layer-shared, distance-binned SU(2)
    later blocks and calibrated symmetric dyadic commutators.

    Design:
    - Prepare HF reference.
    - Pre-circulant XY mixing at distance bins d=1..pre_circ_depth with small, non-trainable angles kappa_d.
    - Front OV layer: per-pair SU(2) block using sandwich Sx–Sz–Sx with independent (alpha,beta) per OV pair.
    - Later layers (ℓ>=2): layer-shared parameters (s_x^{(ℓ)}, s_z^{(ℓ)}), scaled by distance-binned profiles A_d, B_d
      for every OV pair in the layer.
    - Symmetric commutator gadgets C_sym(λ_d) per distance bin (non-trainable, default enabled) to reduce
      finite-λ bias (odd-order error cancellation).

    Args:
        device (BaseDevice): Device wrapper (kept for API compatibility).
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper.
        L_main (int, optional): Number of main SU(2) layers (>=1). Defaults to 2.
        alpha_pair_budget (float, optional): Fraction of active spatial orbitals used as OV pair budget. Defaults to 0.6.
        degree_cap (int, optional): Per-qubit degree cap for pair selection. Defaults to 2.
        preserve_spin (bool, optional): Enforce even-even / odd-odd (spin-conserving) OV pairing. Defaults to True.
        ring_topology (bool, optional): Use ring distance and periodic gadget topology. Defaults to True.
        pre_circ_depth (int, optional): Number of pre-circulant distance bins. Defaults to 2.
        pre_circ_kappa (float, optional): Base kappa used when per-distance list not provided. Defaults to 0.015.
        pre_circ_kappas (Optional[Sequence[float]], optional): Optional list of kappas per distance bin. Defaults to None.
        auto_tune_pre_circ (bool, optional): Conservative tuning of kappas by size/depth. Defaults to True.
        enable_gadgets (bool, optional): Enable symmetric commutator gadgets. Defaults to True.
        higher_order_gadget (bool, optional): Use two-fold symmetric composition with half angles (lower bias). Defaults to False.
        lambda_max (float, optional): Max λ for gadgets. Defaults to 0.15.
        epsilon_target_mHa (float, optional): Target bias bound (mHa) for heuristic λ selection. Defaults to 0.5.
        gadget_lambdas (Optional[Sequence[float]], optional): Override λ_d per distance bin. Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 2,
        alpha_pair_budget: float = 0.6,
        degree_cap: int = 2,
        preserve_spin: bool = True,
        ring_topology: bool = True,
        pre_circ_depth: int = 2,
        pre_circ_kappa: float = 0.015,
        pre_circ_kappas: Optional[Sequence[float]] = None,
        auto_tune_pre_circ: bool = True,
        enable_gadgets: bool = True,
        higher_order_gadget: bool = False,
        lambda_max: float = 0.15,
        epsilon_target_mHa: float = 0.5,
        gadget_lambdas: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (strict accessor usage)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()
        self.n_spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        self.n_active_orbitals: int = self.hamiltonian.get_active_orbitals()
        self.n_active_spin_orbitals: int = self.hamiltonian.get_active_spin_orbitals()

        # Hyperparameters
        self.L_main: int = max(1, int(L_main))
        self.alpha_pair_budget: float = float(alpha_pair_budget)
        self.degree_cap: int = max(1, int(degree_cap))
        self.preserve_spin: bool = bool(preserve_spin)
        self.ring_topology: bool = bool(ring_topology)
        self.pre_circ_depth: int = max(0, int(pre_circ_depth))
        self.auto_tune_pre_circ: bool = bool(auto_tune_pre_circ)
        self.enable_gadgets: bool = bool(enable_gadgets)
        self.higher_order_gadget: bool = bool(higher_order_gadget)
        self.lambda_max: float = float(lambda_max)
        self.epsilon_target_mHa: float = float(epsilon_target_mHa)

        # Hartree–Fock reference (first n_electrons occupied)
        self.hf_bitstring: List[int] = [1 if i < self.n_electrons else 0 for i in range(self.n_qubits)]

        # Pre-circulant kappas per distance bin
        self.pre_circ_kappas: List[float] = self._choose_pre_circ_kappas(
            pre_circ_kappas=pre_circ_kappas, base_kappa=pre_circ_kappa
        )

        # OV pair selection budget
        m_active_orb = self.n_active_orbitals if self.n_active_orbitals > 0 else max(
            1, self.n_spin_orbitals // 2
        )
        ov_budget = max(1, int(self.alpha_pair_budget * float(m_active_orb)))
        self.ov_pairs: List[Tuple[int, int]] = self._select_ov_pairs(
            budget=ov_budget, preserve_spin=self.preserve_spin, degree_cap=self.degree_cap
        )

        # Distance-binned amplitude/phase profiles for later layers
        self.max_pair_distance: int = 0
        if len(self.ov_pairs) > 0:
            self.max_pair_distance = max(self._distance(i, j) for (i, j) in self.ov_pairs)
        self.A_d, self.B_d = self._build_distance_profiles(max_d=max(1, self.max_pair_distance))

        # Gadget lambdas per distance bin d=1..pre_circ_depth
        self.gadget_lambdas: List[float] = self._choose_gadget_lambdas(
            gadget_lambdas=gadget_lambdas
        )

        # Parameter count layout
        # - Front OV layer: per-pair (alpha,beta) => 2*len(ov_pairs)
        # - Later layers: for each ℓ=2..L_main, two shared params (s_x^{(ℓ)}, s_z^{(ℓ)}) => 2*(L_main-1)
        self._front_params_count = 2 * len(self.ov_pairs)
        self._shared_layer_params_count = 2 * max(0, self.L_main - 1)
        self.n_params: int = self._front_params_count + self._shared_layer_params_count

    def _distance(self, i: int, j: int) -> int:
        if not self.ring_topology:
            return abs(i - j)
        n = self.n_qubits
        d = abs(i - j)
        return min(d, n - d) if n > 0 else d

    def _partition_spin(self, indices: Sequence[int]) -> Tuple[List[int], List[int]]:
        even = [w for w in indices if (w % 2) == 0]
        odd = [w for w in indices if (w % 2) == 1]
        return even, odd

    def _candidate_pairs(self, preserve_spin: bool) -> List[Tuple[int, int, int]]:
        occ = list(range(0, min(self.n_electrons, self.n_qubits)))
        virt = list(range(min(self.n_electrons, self.n_qubits), self.n_qubits))
        if preserve_spin:
            occ_e, occ_o = self._partition_spin(occ)
            vir_e, vir_o = self._partition_spin(virt)
            groups = [(occ_e, vir_e), (occ_o, vir_o)]
        else:
            groups = [(occ, virt)]
        cand: List[Tuple[int, int, int]] = []
        for O, V in groups:
            for o in O:
                for v in V:
                    if o == v:
                        continue
                    dist = self._distance(o, v)
                    if dist == 0:
                        continue
                    cand.append((dist, o, v))
        cand.sort(key=lambda t: (t[0], t[1], t[2]))
        return cand

    def _select_ov_pairs(self, budget: int, preserve_spin: bool, degree_cap: int) -> List[Tuple[int, int]]:
        candidates = self._candidate_pairs(preserve_spin=preserve_spin)
        deg = [0] * self.n_qubits
        selected: List[Tuple[int, int]] = []
        used: Set[Tuple[int, int]] = set()
        for dist, o, v in candidates:
            if (o, v) in used or (v, o) in used:
                continue
            if deg[o] >= degree_cap or deg[v] >= degree_cap:
                continue
            selected.append((o, v))
            used.add((o, v))
            deg[o] += 1
            deg[v] += 1
            if len(selected) >= budget:
                break
        return selected

    def _build_distance_profiles(self, max_d: int) -> Tuple[List[float], List[float]]:
        # Calibrated distance attenuation (heuristic): A_d ~ 1/d, B_d ~ 0.6/d
        A_d = [0.0] * (max_d + 1)
        B_d = [0.0] * (max_d + 1)
        for d in range(1, max_d + 1):
            base = 1.0 / float(d)
            A_d[d] = base
            B_d[d] = 0.6 * base
        return A_d, B_d

    def _choose_pre_circ_kappas(
        self, pre_circ_kappas: Optional[Sequence[float]], base_kappa: float
    ) -> List[float]:
        if self.pre_circ_depth == 0:
            return []
        if pre_circ_kappas is None or len(pre_circ_kappas) == 0:
            kappas = [float(base_kappa) for _ in range(self.pre_circ_depth)]
        else:
            kappas = list(pre_circ_kappas[: self.pre_circ_depth])
            while len(kappas) < self.pre_circ_depth:
                kappas.append(kappas[-1])
        if self.auto_tune_pre_circ:
            tuned: List[float] = []
            for d_idx, k in enumerate(kappas, start=1):
                k_eff = float(k)
                if self.n_qubits >= 12 and self.pre_circ_depth >= 2:
                    k_eff *= 0.7
                if self.n_qubits >= 20 and self.pre_circ_depth >= 3:
                    k_eff *= 0.7
                # decay with distance bin
                k_eff *= (1.0 / (1.0 + 0.5 * (d_idx - 1)))
                tuned.append(min(k_eff, 0.05))
            return tuned
        return [min(float(k), 0.05) for k in kappas]

    def _choose_gadget_lambdas(self, gadget_lambdas: Optional[Sequence[float]]) -> List[float]:
        if not self.enable_gadgets or self.pre_circ_depth == 0:
            return []
        if gadget_lambdas is not None and len(gadget_lambdas) > 0:
            lam = list(gadget_lambdas[: self.pre_circ_depth])
            while len(lam) < self.pre_circ_depth:
                lam.append(lam[-1])
        else:
            # Heuristic λ_d: smaller for larger d and larger systems, upper-bounded by lambda_max
            lam = []
            for d_idx in range(1, self.pre_circ_depth + 1):
                base = 0.08 / float(d_idx)
                if self.n_qubits >= 20:
                    base *= 0.75
                if self.n_qubits >= 30:
                    base *= 0.75
                lam.append(min(base, self.lambda_max))
        return lam

    def _apply_su2_block(self, alpha: float, beta: float, i: int, j: int) -> None:
        # Symmetric sandwich around Sz-like interaction: Sx(alpha/2) -> Sz(beta) -> Sx(alpha/2)
        half_a = 0.5 * alpha
        qml.SingleExcitation(phi=half_a, wires=[i, j])
        qml.IsingZZ(phi=beta, wires=[i, j])
        qml.SingleExcitation(phi=half_a, wires=[i, j])

    def _apply_commutator_symmetric(self, lam: float, d: int) -> None:
        if lam == 0.0 or d <= 0 or self.n_qubits < 3:
            return
        seen: Set[Tuple[int, int, int]] = set()
        if self.ring_topology:
            for i in range(self.n_qubits):
                j = (i + d) % self.n_qubits
                k = (i + 2 * d) % self.n_qubits
                triple = tuple(sorted((i, j, k)))
                if len({i, j, k}) < 3 or triple in seen:
                    continue
                seen.add(triple)
                # Base commutator sequence C(λ)
                qml.SingleExcitation(phi=lam, wires=[i, j])
                qml.SingleExcitation(phi=lam, wires=[j, k])
                qml.SingleExcitation(phi=-lam, wires=[i, j])
                qml.SingleExcitation(phi=-lam, wires=[j, k])
                # Reverse sequence C_rev(λ)
                qml.SingleExcitation(phi=lam, wires=[j, k])
                qml.SingleExcitation(phi=lam, wires=[i, j])
                qml.SingleExcitation(phi=-lam, wires=[j, k])
                qml.SingleExcitation(phi=-lam, wires=[i, j])
                if self.higher_order_gadget:
                    # Repeat symmetric sequence with half-angle for reduced bias
                    lam2 = 0.5 * lam
                    qml.SingleExcitation(phi=lam2, wires=[i, j])
                    qml.SingleExcitation(phi=lam2, wires=[j, k])
                    qml.SingleExcitation(phi=-lam2, wires=[i, j])
                    qml.SingleExcitation(phi=-lam2, wires=[j, k])
                    qml.SingleExcitation(phi=lam2, wires=[j, k])
                    qml.SingleExcitation(phi=lam2, wires=[i, j])
                    qml.SingleExcitation(phi=-lam2, wires=[j, k])
                    qml.SingleExcitation(phi=-lam2, wires=[i, j])
        else:
            for i in range(0, self.n_qubits - 2 * d):
                j = i + d
                k = i + 2 * d
                # C(λ)
                qml.SingleExcitation(phi=lam, wires=[i, j])
                qml.SingleExcitation(phi=lam, wires=[j, k])
                qml.SingleExcitation(phi=-lam, wires=[i, j])
                qml.SingleExcitation(phi=-lam, wires=[j, k])
                # C_rev(λ)
                qml.SingleExcitation(phi=lam, wires=[j, k])
                qml.SingleExcitation(phi=lam, wires=[i, j])
                qml.SingleExcitation(phi=-lam, wires=[j, k])
                qml.SingleExcitation(phi=-lam, wires=[i, j])
                if self.higher_order_gadget:
                    lam2 = 0.5 * lam
                    qml.SingleExcitation(phi=lam2, wires=[i, j])
                    qml.SingleExcitation(phi=lam2, wires=[j, k])
                    qml.SingleExcitation(phi=-lam2, wires=[i, j])
                    qml.SingleExcitation(phi=-lam2, wires=[j, k])
                    qml.SingleExcitation(phi=lam2, wires=[j, k])
                    qml.SingleExcitation(phi=lam2, wires=[i, j])
                    qml.SingleExcitation(phi=-lam2, wires=[j, k])
                    qml.SingleExcitation(phi=-lam2, wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the Sym-OVSU2-LS-v3 ansatz.

        Args:
            params (qml.numpy.ndarray): 1D parameter array of length n_params.
                Layout:
                    - Front layer per-pair: for each (o,v) in ov_pairs -> [alpha_{ov}, beta_{ov}] (in this order)
                    - For layers ℓ=2..L_main: [s_x^{(ℓ)}, s_z^{(ℓ)}] per layer (in this order)
        """
        # 1) HF reference
        qml.BasisState(state=qml.numpy.array(self.hf_bitstring, dtype=int), wires=list(range(self.n_qubits)))

        # 2) Pre-circulant XY mixing (distance-binned, non-trainable)
        for d_idx, kappa in enumerate(self.pre_circ_kappas, start=1):
            if abs(kappa) <= 0.0:
                continue
            if self.ring_topology:
                for i in range(self.n_qubits):
                    j = (i + d_idx) % self.n_qubits
                    if i == j:
                        continue
                    # Use XX+YY-style mixing via IsingXY
                    qml.IsingXY(phi=2.0 * kappa, wires=[i, j])
            else:
                for i in range(0, max(0, self.n_qubits - d_idx)):
                    j = i + d_idx
                    qml.IsingXY(phi=2.0 * kappa, wires=[i, j])

        # 3) Main OV-first SU(2) layers
        p = 0
        # Front layer (per-pair parameters)
        for (o, v) in self.ov_pairs:
            alpha = params[p]
            beta = params[p + 1]
            p += 2
            self._apply_su2_block(alpha=alpha, beta=beta, i=o, j=v)

        # Later layers (layer-shared parameters, distance-binned scaling)
        for _ell in range(2, self.L_main + 1):
            s_x = params[p]
            s_z = params[p + 1]
            p += 2
            for (o, v) in self.ov_pairs:
                d = self._distance(o, v)
                A = self.A_d[d] if d < len(self.A_d) else 1.0 / max(1, d)
                B = self.B_d[d] if d < len(self.B_d) else 0.6 / max(1, d)
                self._apply_su2_block(alpha=(s_x * A), beta=(s_z * B), i=o, j=v)

        # 4) Symmetric commutator gadgets per distance bin (non-trainable)
        if self.enable_gadgets and len(self.gadget_lambdas) > 0:
            for d_idx, lam in enumerate(self.gadget_lambdas, start=1):
                if lam == 0.0:
                    continue
                self._apply_commutator_symmetric(lam=lam, d=d_idx)

        return
