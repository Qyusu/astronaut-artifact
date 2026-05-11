from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Dict, Optional
import pennylane.numpy as np


class IR_ERGD_S3J(BaseVQEAnsatz):
    """IR-ERGD-S3J ansatz.

    Irrep-aware Echoed Ring with Skip-2/3, Binned Pair-Doubles, Correlated Hopping, and Split
    Jastrow + Pair–Pair tail. Preserves particle number and spin symmetries, built on a
    spin-interleaved ordering (pα, pβ).

    Hyperparameters are auto-configured from system size; defaults target strong performance with
    O(M) parameter scaling per block.

    Args:
        device: target device
        hamiltonian: molecular Hamiltonian (use only provided get_* methods)
        n_blocks: number of echoed blocks L
        irrep_partition: optional partition of spatial orbitals into irreps as a list of lists of
            orbital indices in the range [0, M-1]. If None, a single irrep with all orbitals is used.
        strong_correlation: if True, extend distance bins for pair-doubles and pair–pair Jastrow
            to {1,2}; otherwise {1}
        include_distance3: if True, include d=3 bin for two-body Jastrow and correlated hopping
            (useful for long chains)
        activate_skip2: force activation/deactivation of skip-2 geminals. If None, auto:
            active per irrep when size>=6
        activate_skip3: force activation/deactivation of skip-3 geminals. If None, auto:
            active per irrep when size>=8
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        irrep_partition: Optional[List[List[int]]] = None,
        strong_correlation: bool = False,
        include_distance3: bool = False,
        activate_skip2: Optional[bool] = None,
        activate_skip3: Optional[bool] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = self.n_qubits // 2  # number of spatial orbitals

        # store hyperparameters
        self.n_blocks: int = max(1, int(n_blocks))
        self.strong_correlation: bool = bool(strong_correlation)
        self.include_distance3: bool = bool(include_distance3)
        self.force_skip2: Optional[bool] = activate_skip2
        self.force_skip3: Optional[bool] = activate_skip3

        # build irreps (partition of spatial orbitals)
        self.irreps: List[List[int]] = self._build_irreps(self.M, irrep_partition)

        # precompute structure per irrep: distances, matchings, activation flags
        self.structure: List[Dict] = []
        for R in self.irreps:
            MR = len(R)
            # distance bins (filtered to valid distances)
            max_d = MR // 2
            D_R = [d for d in [1, 2] if d <= max_d and d >= 1]
            if self.include_distance3 and 3 <= max_d:
                if 3 not in D_R:
                    D_R.append(3)
            D_R = sorted(list(set(D_R)))

            D_pp = [d for d in ([1, 2] if self.strong_correlation else [1]) if d <= max_d and d >= 1]
            D_pp = sorted(list(set(D_pp)))

            D_pair = [d for d in ([1, 2] if self.strong_correlation else [1]) if d <= max_d and d >= 1]
            D_pair = sorted(list(set(D_pair)))

            # activation of skip-2/3
            if self.force_skip2 is None:
                use_skip2 = MR >= 6
            else:
                use_skip2 = bool(self.force_skip2)
            if self.force_skip3 is None:
                use_skip3 = MR >= 8
            else:
                use_skip3 = bool(self.force_skip3)

            # matchings: ring (k=1), skip-2 (k=2), skip-3 (k=3)
            ring_even, ring_odd = self._matchings_k(R, k=1)
            skip2_even, skip2_odd = ([], [])
            skip3_even, skip3_odd = ([], [])
            if use_skip2:
                skip2_even, skip2_odd = self._matchings_k(R, k=2)
            if use_skip3:
                skip3_even, skip3_odd = self._matchings_k(R, k=3)

            # pairs by distance d for J, pair-doubles, and correlated hopping
            pairs_by_dist: Dict[int, List[Tuple[int, int]]] = {}
            for d in sorted(set(D_R) | set(D_pair) | set(D_pp)):
                if d < 1:
                    continue
                pairs: List[Tuple[int, int]] = []
                for i in range(MR):
                    j = (i + d) % MR
                    pi = R[i]
                    pj = R[j]
                    if pi < pj:
                        pairs.append((pi, pj))
                if pairs:
                    pairs_by_dist[d] = pairs

            self.structure.append(
                {
                    "orbitals": R,
                    "MR": MR,
                    "D_R": D_R,
                    "D_pp": D_pp,
                    "D_pair": D_pair,
                    "skip2": use_skip2,
                    "skip3": use_skip3,
                    "ring_even": ring_even,
                    "ring_odd": ring_odd,
                    "skip2_even": skip2_even,
                    "skip2_odd": skip2_odd,
                    "skip3_even": skip3_even,
                    "skip3_odd": skip3_odd,
                    "pairs_by_dist": pairs_by_dist,
                }
            )

        # count parameters per block
        phi_count = self.M
        lambda_count = sum(len(s["D_R"]) for s in self.structure)
        chi_count = sum(len(s["D_pp"]) for s in self.structure)
        gamma_ring_count = sum(len(s["ring_even"]) + len(s["ring_odd"]) for s in self.structure)
        gamma2_count = sum((2 if s["skip2"] else 0) for s in self.structure)
        gamma3_count = sum((2 if s["skip3"] else 0) for s in self.structure)
        theta_count = sum(len(s["D_pair"]) for s in self.structure)
        kappa_count = sum(len(s["D_R"]) for s in self.structure)

        block_params = (
            phi_count
            + lambda_count
            + chi_count
            + gamma_ring_count
            + gamma2_count
            + gamma3_count
            + theta_count
            + kappa_count
        )

        self.block_param_count: int = block_params
        self.n_params = self.n_blocks * self.block_param_count

    # ---------------------- helper: structure builders ----------------------
    def _build_irreps(self, M: int, partition: Optional[List[List[int]]]) -> List[List[int]]:
        if partition is None:
            return [list(range(M))]
        # validate and normalize
        flat = [x for group in partition for x in group]
        if sorted(flat) != list(range(M)):
            # If invalid, fall back to single irrep
            return [list(range(M))]
        # keep given order inside each irrep (affects ring distance)
        return [list(group) for group in partition]

    def _matchings_k(self, R: List[int], k: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Two disjoint matchings for skip distance k: offsets 0 and k with step 2k."""
        MR = len(R)
        if MR < k + 1:
            return ([], [])
        even: List[Tuple[int, int]] = []
        odd: List[Tuple[int, int]] = []
        step = 2 * k
        # offset 0
        i = 0
        while i < MR:
            p = R[i]
            q = R[(i + k) % MR]
            if p != q:
                even.append((p, q))
            i += step
        # offset k
        i = k
        while i < MR:
            p = R[i]
            q = R[(i + k) % MR]
            if p != q:
                odd.append((p, q))
            i += step
        return (even, odd)

    # ---------------------- helper: wire utilities ----------------------
    @staticmethod
    def _a(p: int) -> int:
        return 2 * p

    @staticmethod
    def _b(p: int) -> int:
        return 2 * p + 1

    # ---------------------- circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define IR-ERGD-S3J ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of shape (n_params,)
        """
        # 1) Prepare closed-shell RHF in spin-interleaved ordering (pα, pβ)
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        nelec = max(0, min(nelec, self.n_qubits))
        n_pairs = nelec // 2
        hf = np.zeros(self.n_qubits, dtype=int)
        for p in range(min(n_pairs, self.M)):
            hf[self._a(p)] = 1
            hf[self._b(p)] = 1
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # parameter reader
        idx = 0
        for _ in range(self.n_blocks):
            # phi per spatial orbital
            phi = params[idx : idx + self.M]
            idx += self.M
            lambdas_per_R: List[List[float]] = []
            for s in self.structure:
                vals = []
                for _d in s["D_R"]:
                    vals.append(params[idx])
                    idx += 1
                lambdas_per_R.append(vals)
            chis_per_R: List[List[float]] = []
            for s in self.structure:
                vals = []
                for _d in s["D_pp"]:
                    vals.append(params[idx])
                    idx += 1
                chis_per_R.append(vals)
            # gamma per ring edge (even then odd) per irrep
            gammas_ring_per_R: List[List[float]] = []
            for s in self.structure:
                n_e = len(s["ring_even"]) + len(s["ring_odd"])
                vals = [params[idx + j] for j in range(n_e)]
                idx += n_e
                gammas_ring_per_R.append(vals)
            gammas2_per_R: List[Tuple[float, float]] = []
            for s in self.structure:
                if s["skip2"]:
                    g_e = params[idx]
                    g_o = params[idx + 1]
                    idx += 2
                    gammas2_per_R.append((g_e, g_o))
                else:
                    gammas2_per_R.append((0.0, 0.0))
            gammas3_per_R: List[Tuple[float, float]] = []
            for s in self.structure:
                if s["skip3"]:
                    g_e = params[idx]
                    g_o = params[idx + 1]
                    idx += 2
                    gammas3_per_R.append((g_e, g_o))
                else:
                    gammas3_per_R.append((0.0, 0.0))
            thetas_per_R: List[List[float]] = []
            for s in self.structure:
                vals = []
                for _d in s["D_pair"]:
                    vals.append(params[idx])
                    idx += 1
                thetas_per_R.append(vals)
            kappas_per_R: List[List[float]] = []
            for s in self.structure:
                vals = []
                for _d in s["D_R"]:
                    vals.append(params[idx])
                    idx += 1
                kappas_per_R.append(vals)

            # D_z(φ)
            for p in range(self.M):
                ang = phi[p]
                qml.RZ(phi=ang, wires=self._a(p))
                qml.RZ(phi=ang, wires=self._b(p))

            # helper to get param by R-index and bin index
            def _lambda(Ri: int, d: int) -> float:
                dlist = self.structure[Ri]["D_R"]
                return lambdas_per_R[Ri][dlist.index(d)]

            def _chi(Ri: int, d: int) -> float:
                dlist = self.structure[Ri]["D_pp"]
                return chis_per_R[Ri][dlist.index(d)]

            def _theta(Ri: int, d: int) -> float:
                dlist = self.structure[Ri]["D_pair"]
                return thetas_per_R[Ri][dlist.index(d)]

            def _kappa(Ri: int, d: int) -> float:
                dlist = self.structure[Ri]["D_R"]
                return kappas_per_R[Ri][dlist.index(d)]

            # J(λ/4)
            self._apply_two_body_jastrow(scale=0.25, getter=_lambda)
            # J_pair(χ/4)
            self._apply_pairpair_jastrow(scale=0.25, getter=_chi)

            # off-diagonal half
            self._apply_pair_doubles(scale=0.5, getter=_theta)
            self._apply_ring_geminals(scale=0.5, gammas_ring_per_R=gammas_ring_per_R)
            self._apply_corr_hopping(scale=0.5, getter=_kappa)
            self._apply_skip_geminals(scale=0.5, which=2, gammas_pairs=gammas2_per_R)
            self._apply_skip_geminals(scale=0.5, which=3, gammas_pairs=gammas3_per_R)

            # J(λ/2) and J_pair(χ/2)
            self._apply_two_body_jastrow(scale=0.5, getter=_lambda)
            self._apply_pairpair_jastrow(scale=0.5, getter=_chi)

            # reverse off-diagonal half
            self._apply_skip_geminals(scale=0.5, which=3, gammas_pairs=gammas3_per_R)
            self._apply_skip_geminals(scale=0.5, which=2, gammas_pairs=gammas2_per_R)
            self._apply_corr_hopping(scale=0.5, getter=_kappa)
            self._apply_ring_geminals(scale=0.5, gammas_ring_per_R=gammas_ring_per_R)
            self._apply_pair_doubles(scale=0.5, getter=_theta)

            # tail splits J(λ/4), J_pair(χ/4)
            self._apply_two_body_jastrow(scale=0.25, getter=_lambda)
            self._apply_pairpair_jastrow(scale=0.25, getter=_chi)

    # ---------------------- layer implementations ----------------------
    def _apply_two_body_jastrow(self, scale: float, getter) -> None:
        # exp[-i λ (Z_a+Z_b)(Z_c+Z_d)/4] => 4 IsingZZ with φ = (λ*scale)/2
        for Ri, s in enumerate(self.structure):
            for d in s["D_R"]:
                lam = getter(Ri, d)
                phi = (lam * scale) / 2.0
                pairs = s["pairs_by_dist"].get(d, [])
                for (p, q) in pairs:
                    pa, pb = self._a(p), self._b(p)
                    qa, qb = self._a(q), self._b(q)
                    qml.IsingZZ(phi=phi, wires=[pa, qa])
                    qml.IsingZZ(phi=phi, wires=[pa, qb])
                    qml.IsingZZ(phi=phi, wires=[pb, qa])
                    qml.IsingZZ(phi=phi, wires=[pb, qb])

    def _apply_pairpair_jastrow(self, scale: float, getter) -> None:
        # exp[-i χ Z_pa Z_pb Z_qa Z_qb]
        for Ri, s in enumerate(self.structure):
            for d in s["D_pp"]:
                chi = getter(Ri, d)
                angle = 2.0 * chi * scale
                pairs = s["pairs_by_dist"].get(d, [])
                for (p, q) in pairs:
                    pa, pb = self._a(p), self._b(p)
                    qa, qb = self._a(q), self._b(q)
                    # accumulate parity on qa
                    qml.CNOT(wires=[pa, qa])
                    qml.CNOT(wires=[pb, qa])
                    qml.CNOT(wires=[qb, qa])
                    qml.RZ(phi=angle, wires=qa)
                    # uncompute
                    qml.CNOT(wires=[qb, qa])
                    qml.CNOT(wires=[pb, qa])
                    qml.CNOT(wires=[pa, qa])

    def _apply_ring_geminals(self, scale: float, gammas_ring_per_R: List[List[float]]) -> None:
        # per-edge angles retained; apply even matching then odd matching per irrep
        for Ri, s in enumerate(self.structure):
            edges_e = s["ring_even"]
            edges_o = s["ring_odd"]
            vals = gammas_ring_per_R[Ri]
            k = 0
            for (p, q) in edges_e:
                ang = vals[k] * scale
                k += 1
                qml.SingleExcitation(phi=ang, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=ang, wires=[self._b(p), self._b(q)])
            for (p, q) in edges_o:
                ang = vals[k] * scale
                k += 1
                qml.SingleExcitation(phi=ang, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=ang, wires=[self._b(p), self._b(q)])

    def _apply_skip_geminals(
        self, scale: float, which: int, gammas_pairs: List[Tuple[float, float]]
    ) -> None:
        # which=2 or 3
        key_even = f"skip{which}_even"
        key_odd = f"skip{which}_odd"
        for Ri, s in enumerate(self.structure):
            edges_e = s.get(key_even, [])
            edges_o = s.get(key_odd, [])
            if not edges_e and not edges_o:
                continue
            ge, go = gammas_pairs[Ri]
            for (p, q) in edges_e:
                ang = ge * scale
                qml.SingleExcitation(phi=ang, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=ang, wires=[self._b(p), self._b(q)])
            for (p, q) in edges_o:
                ang = go * scale
                qml.SingleExcitation(phi=ang, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=ang, wires=[self._b(p), self._b(q)])

    def _apply_pair_doubles(self, scale: float, getter) -> None:
        for Ri, s in enumerate(self.structure):
            for d in s["D_pair"]:
                theta = getter(Ri, d)
                ang = theta * scale
                pairs = s["pairs_by_dist"].get(d, [])
                for (p, q) in pairs:
                    # pair transfer between (qα,qβ) <-> (pα,pβ)
                    qml.DoubleExcitation(phi=ang, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

    def _apply_corr_hopping(self, scale: float, getter) -> None:
        # Use CZ conjugation to embed Z_c Z_d control into SingleExcitation on alpha/beta channels
        for Ri, s in enumerate(self.structure):
            for d in s["D_R"]:
                kappa = getter(Ri, d)
                ang = kappa * scale
                pairs = s["pairs_by_dist"].get(d, [])
                for (p, q) in pairs:
                    pa, pb = self._a(p), self._b(p)
                    qa, qb = self._a(q), self._b(q)
                    # alpha channel with control on beta pair
                    qml.CZ(wires=[pb, pa])
                    qml.CZ(wires=[qb, pa])
                    qml.SingleExcitation(phi=ang, wires=[pa, qa])
                    qml.CZ(wires=[qb, pa])
                    qml.CZ(wires=[pb, pa])
                    # beta channel with control on alpha pair
                    qml.CZ(wires=[pa, pb])
                    qml.CZ(wires=[qa, pb])
                    qml.SingleExcitation(phi=ang, wires=[pb, qb])
                    qml.CZ(wires=[qa, pb])
                    qml.CZ(wires=[pa, pb])
