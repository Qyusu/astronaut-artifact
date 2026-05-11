from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Dict, Optional
import pennylane.numpy as np


class IR_ERGD_S3J_Bias(BaseVQEAnsatz):
    """IR-ERGD-S3J-Bias ansatz.

    Irrep-aware Echoed Ring + Skip-2/3 with shared-bias ring geminals, binned pair-doubles,
    correlated hopping, and split two- and four-body Jastrow.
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
        self.M: int = self.n_qubits // 2

        self.n_blocks: int = max(1, int(n_blocks))
        self.strong_correlation: bool = bool(strong_correlation)
        self.include_distance3: bool = bool(include_distance3)
        self.force_skip2: Optional[bool] = activate_skip2
        self.force_skip3: Optional[bool] = activate_skip3

        # Irreps: user-provided partition or single group
        self.irreps: List[List[int]] = self._build_irreps(self.M, irrep_partition)

        # Precompute per-irrep structures
        self.structure: List[Dict] = []
        for R in self.irreps:
            MR = len(R)
            max_d = max(1, MR // 2)
            D_R = [d for d in [1, 2] if d <= max_d]
            if self.include_distance3 and 3 <= max_d:
                D_R.append(3)
            D_R = sorted(set(D_R))

            D_pp = [d for d in ([1, 2] if self.strong_correlation else [1]) if d <= max_d]
            D_pair = [d for d in ([1, 2] if self.strong_correlation else [1]) if d <= max_d]

            if self.force_skip2 is None:
                use_skip2 = MR >= 6
            else:
                use_skip2 = bool(self.force_skip2)
            if self.force_skip3 is None:
                use_skip3 = MR >= 8
            else:
                use_skip3 = bool(self.force_skip3)

            ring_even, ring_odd = self._matchings_k(R, k=1)
            skip2_even, skip2_odd = ([], [])
            skip3_even, skip3_odd = ([], [])
            if use_skip2:
                skip2_even, skip2_odd = self._matchings_k(R, k=2)
            if use_skip3:
                skip3_even, skip3_odd = self._matchings_k(R, k=3)

            pairs_by_dist: Dict[int, List[Tuple[int, int]]] = {}
            for d in sorted(set(D_R) | set(D_pp) | set(D_pair)):
                pairs: List[Tuple[int, int]] = []
                if MR >= 2 and d >= 1:
                    for i in range(MR):
                        j = (i + d) % MR
                        p, q = R[i], R[j]
                        if p < q:
                            pairs.append((p, q))
                if pairs:
                    pairs_by_dist[d] = pairs

            self.structure.append(
                {
                    "orbitals": R,
                    "MR": MR,
                    "D_R": D_R,
                    "D_pp": sorted(set(D_pp)),
                    "D_pair": sorted(set(D_pair)),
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

        # Parameter counting per block
        phi_count = self.M
        lambda_count = sum(len(s["D_R"]) for s in self.structure)
        chi_count = sum(len(s["D_pp"]) for s in self.structure)
        beta_ring_count = sum(len(s["ring_even"]) + len(s["ring_odd"]) for s in self.structure)
        alpha_count = 2 * len(self.structure)  # even/odd biases per irrep
        gamma2_count = sum(2 if s["skip2"] else 0 for s in self.structure)
        gamma3_count = sum(2 if s["skip3"] else 0 for s in self.structure)
        theta_count = sum(len(s["D_pair"]) for s in self.structure)
        kappa_count = sum(len(s["D_R"]) for s in self.structure)

        block_params = (
            phi_count
            + lambda_count
            + chi_count
            + beta_ring_count
            + alpha_count
            + gamma2_count
            + gamma3_count
            + theta_count
            + kappa_count
        )

        self.block_param_count: int = block_params
        self.n_params = self.n_blocks * self.block_param_count

    # ---------------------- helpers ----------------------
    def _build_irreps(self, M: int, partition: Optional[List[List[int]]]) -> List[List[int]]:
        if partition is None or M == 0:
            return [list(range(M))]
        flat = [x for g in partition for x in g]
        if sorted(flat) != list(range(M)):
            return [list(range(M))]
        return [list(g) for g in partition]

    def _matchings_k(self, R: List[int], k: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        MR = len(R)
        if MR < k + 1:
            return ([], [])
        even: List[Tuple[int, int]] = []
        odd: List[Tuple[int, int]] = []
        step = 2 * k
        i = 0
        while i < MR:
            p = R[i]
            q = R[(i + k) % MR]
            if p != q:
                even.append((p, q))
            i += step
        i = k
        while i < MR:
            p = R[i]
            q = R[(i + k) % MR]
            if p != q:
                odd.append((p, q))
            i += step
        return (even, odd)

    @staticmethod
    def _a(p: int) -> int:
        return 2 * p

    @staticmethod
    def _b(p: int) -> int:
        return 2 * p + 1

    # ---------------------- circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """IR-ERGD-S3J-Bias circuit with echoed half-block and split Jastrow terms.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # RHF reference in interleaved ordering (pα, pβ)
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        nelec = max(0, min(nelec, self.n_qubits))
        n_pairs = min(self.M, nelec // 2)
        hf = np.zeros(self.n_qubits, dtype=int)
        for p in range(n_pairs):
            hf[self._a(p)] = 1
            hf[self._b(p)] = 1
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        idx = 0
        for _ in range(self.n_blocks):
            # φ
            phi = params[idx : idx + self.M]
            idx += self.M
            # λ per irrep bins
            lambdas_per_R: List[List[float]] = []
            for s in self.structure:
                vals = []
                for _d in s["D_R"]:
                    vals.append(params[idx])
                    idx += 1
                lambdas_per_R.append(vals)
            # χ per irrep bins
            chis_per_R: List[List[float]] = []
            for s in self.structure:
                vals = []
                for _d in s["D_pp"]:
                    vals.append(params[idx])
                    idx += 1
                chis_per_R.append(vals)
            # β per-edge for ring (even then odd)
            betas_ring_per_R: List[List[float]] = []
            for s in self.structure:
                n_edges = len(s["ring_even"]) + len(s["ring_odd"]) 
                vals = [params[idx + j] for j in range(n_edges)]
                idx += n_edges
                betas_ring_per_R.append(vals)
            # α biases per irrep (even, odd)
            alphas_per_R: List[Tuple[float, float]] = []
            for _s in self.structure:
                a_e = params[idx]
                a_o = params[idx + 1]
                idx += 2
                alphas_per_R.append((a_e, a_o))
            # γ2 per irrep if active
            gammas2_per_R: List[Tuple[float, float]] = []
            for s in self.structure:
                if s["skip2"]:
                    ge = params[idx]
                    go = params[idx + 1]
                    idx += 2
                    gammas2_per_R.append((ge, go))
                else:
                    gammas2_per_R.append((0.0, 0.0))
            # γ3 per irrep if active
            gammas3_per_R: List[Tuple[float, float]] = []
            for s in self.structure:
                if s["skip3"]:
                    ge = params[idx]
                    go = params[idx + 1]
                    idx += 2
                    gammas3_per_R.append((ge, go))
                else:
                    gammas3_per_R.append((0.0, 0.0))
            # θ per irrep bins
            thetas_per_R: List[List[float]] = []
            for s in self.structure:
                vals = []
                for _d in s["D_pair"]:
                    vals.append(params[idx])
                    idx += 1
                thetas_per_R.append(vals)
            # κ per irrep bins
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

            # accessors for binned params
            def _lambda(Ri: int, d: int):
                dlist = self.structure[Ri]["D_R"]
                return lambdas_per_R[Ri][dlist.index(d)]

            def _chi(Ri: int, d: int):
                dlist = self.structure[Ri]["D_pp"]
                return chis_per_R[Ri][dlist.index(d)]

            def _theta(Ri: int, d: int):
                dlist = self.structure[Ri]["D_pair"]
                return thetas_per_R[Ri][dlist.index(d)]

            def _kappa(Ri: int, d: int):
                dlist = self.structure[Ri]["D_R"]
                return kappas_per_R[Ri][dlist.index(d)]

            # J(λ/4) and J_pair(χ/4)
            self._apply_two_body_jastrow(scale=0.25, getter=_lambda)
            self._apply_pairpair_jastrow(scale=0.25, getter=_chi)

            # half off-diagonal block
            self._apply_pair_doubles(scale=0.5, getter=_theta)
            self._apply_ring_geminals_bias(scale=0.5, betas_ring_per_R=betas_ring_per_R, alphas_per_R=alphas_per_R)
            self._apply_corr_hopping(scale=0.5, getter=_kappa)
            self._apply_skip_geminals(scale=0.5, which=2, gammas_pairs=gammas2_per_R)
            self._apply_skip_geminals(scale=0.5, which=3, gammas_pairs=gammas3_per_R)

            # middle J(λ/2), J_pair(χ/2)
            self._apply_two_body_jastrow(scale=0.5, getter=_lambda)
            self._apply_pairpair_jastrow(scale=0.5, getter=_chi)

            # reverse half off-diagonal
            self._apply_skip_geminals(scale=0.5, which=3, gammas_pairs=gammas3_per_R)
            self._apply_skip_geminals(scale=0.5, which=2, gammas_pairs=gammas2_per_R)
            self._apply_corr_hopping(scale=0.5, getter=_kappa)
            self._apply_ring_geminals_bias(scale=0.5, betas_ring_per_R=betas_ring_per_R, alphas_per_R=alphas_per_R)
            self._apply_pair_doubles(scale=0.5, getter=_theta)

            # tail J(λ/4), J_pair(χ/4)
            self._apply_two_body_jastrow(scale=0.25, getter=_lambda)
            self._apply_pairpair_jastrow(scale=0.25, getter=_chi)

    # ---------------------- layers ----------------------
    def _apply_two_body_jastrow(self, scale: float, getter) -> None:
        for Ri, s in enumerate(self.structure):
            for d in s["D_R"]:
                lam = getter(Ri, d)
                phi = (lam * scale) / 2.0
                for (p, q) in s["pairs_by_dist"].get(d, []):
                    pa, pb = self._a(p), self._b(p)
                    qa, qb = self._a(q), self._b(q)
                    qml.IsingZZ(phi=phi, wires=[pa, qa])
                    qml.IsingZZ(phi=phi, wires=[pa, qb])
                    qml.IsingZZ(phi=phi, wires=[pb, qa])
                    qml.IsingZZ(phi=phi, wires=[pb, qb])

    def _apply_pairpair_jastrow(self, scale: float, getter) -> None:
        for Ri, s in enumerate(self.structure):
            for d in s["D_pp"]:
                chi = getter(Ri, d)
                angle = 2.0 * chi * scale
                for (p, q) in s["pairs_by_dist"].get(d, []):
                    pa, pb = self._a(p), self._b(p)
                    qa, qb = self._a(q), self._b(q)
                    qml.CNOT(wires=[pa, qa])
                    qml.CNOT(wires=[pb, qa])
                    qml.CNOT(wires=[qb, qa])
                    qml.RZ(phi=angle, wires=qa)
                    qml.CNOT(wires=[qb, qa])
                    qml.CNOT(wires=[pb, qa])
                    qml.CNOT(wires=[pa, qa])

    def _apply_ring_geminals_bias(
        self,
        scale: float,
        betas_ring_per_R: List[List[float]],
        alphas_per_R: List[Tuple[float, float]],
    ) -> None:
        for Ri, s in enumerate(self.structure):
            edges_e = s["ring_even"]
            edges_o = s["ring_odd"]
            betas = betas_ring_per_R[Ri]
            alpha_e, alpha_o = alphas_per_R[Ri]
            k = 0
            for (p, q) in edges_e:
                ang = (alpha_e + betas[k]) * scale
                k += 1
                qml.SingleExcitation(phi=ang, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=ang, wires=[self._b(p), self._b(q)])
            for (p, q) in edges_o:
                ang = (alpha_o + betas[k]) * scale
                k += 1
                qml.SingleExcitation(phi=ang, wires=[self._a(p), self._a(q)])
                qml.SingleExcitation(phi=ang, wires=[self._b(p), self._b(q)])

    def _apply_skip_geminals(
        self, scale: float, which: int, gammas_pairs: List[Tuple[float, float]]
    ) -> None:
        key_even = f"skip{which}_even"
        key_odd = f"skip{which}_odd"
        for Ri, s in enumerate(self.structure):
            ge, go = gammas_pairs[Ri]
            if s.get(key_even):
                for (p, q) in s[key_even]:
                    ang = ge * scale
                    qml.SingleExcitation(phi=ang, wires=[self._a(p), self._a(q)])
                    qml.SingleExcitation(phi=ang, wires=[self._b(p), self._b(q)])
            if s.get(key_odd):
                for (p, q) in s[key_odd]:
                    ang = go * scale
                    qml.SingleExcitation(phi=ang, wires=[self._a(p), self._a(q)])
                    qml.SingleExcitation(phi=ang, wires=[self._b(p), self._b(q)])

    def _apply_pair_doubles(self, scale: float, getter) -> None:
        for Ri, s in enumerate(self.structure):
            for d in s["D_pair"]:
                theta = getter(Ri, d)
                ang = theta * scale
                for (p, q) in s["pairs_by_dist"].get(d, []):
                    qml.DoubleExcitation(phi=ang, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

    def _apply_corr_hopping(self, scale: float, getter) -> None:
        for Ri, s in enumerate(self.structure):
            for d in s["D_R"]:
                kappa = getter(Ri, d)
                ang = kappa * scale
                for (p, q) in s["pairs_by_dist"].get(d, []):
                    pa, pb = self._a(p), self._b(p)
                    qa, qb = self._a(q), self._b(q)
                    # alpha channel gated by beta pair
                    qml.CZ(wires=[pb, pa])
                    qml.CZ(wires=[qb, pa])
                    qml.SingleExcitation(phi=ang, wires=[pa, qa])
                    qml.CZ(wires=[qb, pa])
                    qml.CZ(wires=[pb, pa])
                    # beta channel gated by alpha pair
                    qml.CZ(wires=[pa, pb])
                    qml.CZ(wires=[qa, pb])
                    qml.SingleExcitation(phi=ang, wires=[pb, qb])
                    qml.CZ(wires=[qa, pb])
                    qml.CZ(wires=[pa, pb])
