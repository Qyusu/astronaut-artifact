from typing import Dict, Iterable, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class LS_OVSU2_DB_R(BaseVQEAnsatz):
    """LS-OVSU2-DB+R: Post-delocalizer overlap-screened symmetric pair-SU(2) +
    layer-shared distance-binned base with orthogonal residuals, pair-locking ZZ,
    and mod-3 ZZZ triples.

    Qubit ordering assumed interleaved (1α,1β,2α,2β,...,Mα,Mβ) and JW mapping.

    Hyperparameters default to conservative, high-accuracy-biased settings.

    Args:
        device: Wrapped device
        hamiltonian: MolecularHamiltonian (use only allowed getters)
        D: Distance bins to include (auto-pruned to < M). Default (1,2,4)
        alpha_g: Layer-1 screened pair count factor (≈1.25 M)
        w_L1: Layer-1 distance weights aligned with sorted D (default (0.60,0.30,0.10))
        K_add_factor: Residual microblocks factor (≈0.5 M)
        w_res: Residual distance weights aligned with sorted D (default (0.70,0.20,0.10))
        prepare_hf: Prepare HF reference state (default True)
        base_decay_pair: Exponential decay for A_d base (alpha) with distance (default 0.6)
        base_decay_imb: Exponential decay for B_d base (beta) with distance (default 0.8)
        base_scale_pair: Scale for A_d base (default 1.0)
        base_scale_imb: Scale for B_d base (default 0.4)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        D: Optional[Iterable[int]] = None,
        alpha_g: float = 1.25,
        w_L1: Optional[Tuple[float, float, float]] = None,
        K_add_factor: float = 0.5,
        w_res: Optional[Tuple[float, float, float]] = None,
        prepare_hf: bool = True,
        base_decay_pair: float = 0.6,
        base_decay_imb: float = 0.8,
        base_scale_pair: float = 1.0,
        base_scale_imb: float = 0.4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (allowed getters only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(0, self.n_qubits // 2)

        # Hyperparameters
        self.prepare_hf: bool = bool(prepare_hf)
        self.alpha_g: float = float(alpha_g)
        self.K_add_factor: float = float(K_add_factor)
        self.base_decay_pair: float = float(base_decay_pair)
        self.base_decay_imb: float = float(base_decay_imb)
        self.base_scale_pair: float = float(base_scale_pair)
        self.base_scale_imb: float = float(base_scale_imb)

        default_D = (1, 2, 4)
        self.D: List[int] = sorted([d for d in (list(D) if D is not None else list(default_D)) if d < max(1, self.M)])
        if len(self.D) == 0 and self.M >= 2:
            self.D = [1]

        if w_L1 is None:
            w_L1 = (0.60, 0.30, 0.10)
        if w_res is None:
            w_res = (0.70, 0.20, 0.10)
        self.w_L1 = self._normalize_weights(w_L1, len(self.D))
        self.w_res = self._normalize_weights(w_res, len(self.D))

        # Distance-binned pair lists
        self.pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.D:
            self.pairs_by_d[d] = [(p, p + d) for p in range(0, max(0, self.M - d))]

        # Occupied-virtual partition for OV-only pools
        nelec_active = int(self.hamiltonian.get_active_electrons())
        nelec_total = int(self.hamiltonian.get_electrons())
        nelec = nelec_active if nelec_active > 0 else nelec_total
        n_occ_spatial = max(0, min(self.M, nelec // 2))

        # OV-only pairs by distance
        self.ov_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.D:
            pairs = []
            for p in range(0, n_occ_spatial):
                q = p + d
                if q < self.M and q >= n_occ_spatial:
                    pairs.append((p, q))
            self.ov_pairs_by_d[d] = pairs

        # Layer-1 counts allocation (screened OV pairs)
        n_L1_total = int(round(self.alpha_g * self.M))
        self.n_L1_by_d: Dict[int, int] = self._allocate_counts(
            desired_total=n_L1_total,
            availability={d: len(self.ov_pairs_by_d[d]) for d in self.D},
            weights=self.w_L1,
        )
        self.L1_pairs: List[Tuple[int, int]] = []
        for d in self.D:
            self.L1_pairs.extend(self.ov_pairs_by_d[d][: self.n_L1_by_d[d]])

        # Residual microblocks from remaining OV pairs
        n_residual = int(round(self.K_add_factor * self.M))
        remaining_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.D:
            used = set(self.L1_pairs)
            remaining = [pq for pq in self.ov_pairs_by_d[d] if pq not in used]
            remaining_by_d[d] = remaining

        self.n_res_by_d: Dict[int, int] = self._allocate_counts(
            desired_total=n_residual,
            availability={d: len(remaining_by_d[d]) for d in self.D},
            weights=self.w_res,
        )
        self.res_pairs: List[Tuple[int, int]] = []
        for d in self.D:
            self.res_pairs.extend(remaining_by_d[d][: self.n_res_by_d[d]])

        # Layer-2 pool per distance: all pairs at d
        self.L2_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {d: list(self.pairs_by_d[d]) for d in self.D}

        # Union for pair-locking ZZ: L2 ∪ Residuals per distance
        self.ZZ_union_by_d: Dict[int, List[Tuple[int, int]]] = {}
        res_set_by_d = {d: set() for d in self.D}
        for (p, q) in self.res_pairs:
            d = q - p
            if d in res_set_by_d:
                res_set_by_d[d].add((p, q))
        for d in self.D:
            union = set(self.L2_pairs_by_d[d]) | res_set_by_d[d]
            self.ZZ_union_by_d[d] = sorted(list(union))

        # Parameter indexing
        # Order: [s_pair, s_imb]
        #        [kappa_d for d]
        #        [A_d for d] [B_d for d]
        #        [L1 pairs (alpha,beta) each]
        #        [Residual pairs (alpha,beta) each]
        #        [zeta_d for d]
        #        [tau_mod3: tau0,tau1,tau2]
        idx = 0
        self.s_pair_index: int = idx; idx += 1
        self.s_imb_index: int = idx; idx += 1

        self.kappa_index: Dict[int, int] = {}
        for d in self.D:
            self.kappa_index[d] = idx; idx += 1

        self.A_index: Dict[int, int] = {}
        for d in self.D:
            self.A_index[d] = idx; idx += 1
        self.B_index: Dict[int, int] = {}
        for d in self.D:
            self.B_index[d] = idx; idx += 1

        self.L1_param_index: List[Tuple[int, int]] = []
        for _ in self.L1_pairs:
            self.L1_param_index.append((idx, idx + 1))
            idx += 2

        self.res_param_index: List[Tuple[int, int]] = []
        for _ in self.res_pairs:
            self.res_param_index.append((idx, idx + 1))
            idx += 2

        self.zeta_index: Dict[int, int] = {}
        for d in self.D:
            self.zeta_index[d] = idx; idx += 1

        self.tau_mod3_index: Tuple[int, int, int] = (idx, idx + 1, idx + 2)
        idx += 3

        self.n_params: int = idx

        # Precompute default non-trainable bases for A_d and B_d if a user initializes params near these
        # These are not assigned to params here, but documented for convenience.
        self.default_A_d: Dict[int, float] = {d: self.base_scale_pair * math.exp(-self.base_decay_pair * float(d - 1)) for d in self.D}
        self.default_B_d: Dict[int, float] = {d: self.base_scale_imb * math.exp(-self.base_decay_imb * float(d - 1)) for d in self.D}

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the LS-OVSU2-DB+R ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params
        """
        # Hartree-Fock state (interleaved ordering)
        if self.prepare_hf and self.n_qubits > 0:
            nelec_active = int(self.hamiltonian.get_active_electrons())
            nelec_total = int(self.hamiltonian.get_electrons())
            nelec = nelec_active if nelec_active > 0 else nelec_total
            nelec = max(0, min(nelec, self.n_qubits))
            occ = qml.numpy.zeros(self.n_qubits, dtype=int)
            if nelec > 0:
                occ[:nelec] = 1
            qml.BasisState(state=occ, wires=range(self.n_qubits))

        # Wire helpers
        def a_wire(p: int) -> int:
            return 2 * p

        def b_wire(p: int) -> int:
            return 2 * p + 1

        # Symmetric SU(2) pair block
        def symmetric_su2_pair(alpha: float, beta: float, p: int, q: int) -> None:
            pa, pb, qa, qb = a_wire(p), b_wire(p), a_wire(q), b_wire(q)
            qml.IsingXY(phi=alpha / 2.0, wires=[pa, qa])
            qml.IsingXY(phi=alpha / 2.0, wires=[pb, qb])
            qml.RZ(phi=-beta / 2.0, wires=pa)
            qml.RZ(phi=-beta / 2.0, wires=pb)
            qml.RZ(phi=beta / 2.0, wires=qa)
            qml.RZ(phi=beta / 2.0, wires=qb)
            qml.IsingXY(phi=alpha / 2.0, wires=[pa, qa])
            qml.IsingXY(phi=alpha / 2.0, wires=[pb, qb])

        # Pair-locking ZZ
        def pair_locking_zz(zeta: float, p: int, q: int) -> None:
            pa, pb, qa, qb = a_wire(p), b_wire(p), a_wire(q), b_wire(q)
            qml.IsingZZ(phi=zeta, wires=[pa, pb])
            qml.IsingZZ(phi=zeta, wires=[qa, qb])
            qml.IsingZZ(phi=-zeta, wires=[pa, qb])
            qml.IsingZZ(phi=-zeta, wires=[qa, pb])

        # Layer-1: screened OV symmetric SU(2) (pair-wise params)
        for i, (p, q) in enumerate(self.L1_pairs):
            a_idx, b_idx = self.L1_param_index[i]
            alpha = params[a_idx]
            beta = params[b_idx]
            symmetric_su2_pair(alpha=alpha, beta=beta, p=p, q=q)

        # Post-delocalizer: OrbitalRotation per distance
        for d in self.D:
            kappa = params[self.kappa_index[d]]
            for (p, q) in self.pairs_by_d[d]:
                qml.OrbitalRotation(phi=kappa, wires=[a_wire(p), b_wire(p), a_wire(q), b_wire(q)])

        # Layer-2: distance-binned shared base with global scales
        s_pair = params[self.s_pair_index]
        s_imb = params[self.s_imb_index]
        for d in self.D:
            A_d = params[self.A_index[d]]
            B_d = params[self.B_index[d]]
            alpha_eff = s_pair * A_d
            beta_eff = s_imb * B_d
            for (p, q) in self.L2_pairs_by_d[d]:
                symmetric_su2_pair(alpha=alpha_eff, beta=beta_eff, p=p, q=q)

        # Residual microblocks: additional symmetric SU(2)
        for i, (p, q) in enumerate(self.res_pairs):
            a_idx, b_idx = self.res_param_index[i]
            alpha = params[a_idx]
            beta = params[b_idx]
            symmetric_su2_pair(alpha=alpha, beta=beta, p=p, q=q)

        # Pair-locking ZZ over union(L2, Residuals) per distance
        for d in self.D:
            zeta = params[self.zeta_index[d]]
            for (p, q) in self.ZZ_union_by_d[d]:
                pair_locking_zz(zeta=zeta, p=p, q=q)

        # Mod-3 ZZZ triples on both spin chains
        tau0, tau1, tau2 = (
            params[self.tau_mod3_index[0]],
            params[self.tau_mod3_index[1]],
            params[self.tau_mod3_index[2]],
        )
        if self.M >= 3:
            for p in range(0, self.M - 2):
                tau = tau0 if (p % 3) == 0 else (tau1 if (p % 3) == 1 else tau2)
                qml.PauliRot(theta=tau, pauli_word="ZZZ", wires=[a_wire(p), a_wire(p + 1), a_wire(p + 2)])
                qml.PauliRot(theta=tau, pauli_word="ZZZ", wires=[b_wire(p), b_wire(p + 1), b_wire(p + 2)])

    # ---------------- Helpers ----------------
    @staticmethod
    def _normalize_weights(w: Tuple[float, ...], k: int) -> List[float]:
        arr = list(w[:k]) if len(w) >= k else (list(w) + [0.0] * (k - len(w)))
        s = float(sum(arr))
        if s <= 0.0:
            return [1.0 / max(1, k) for _ in range(k)]
        return [wi / s for wi in arr]

    @staticmethod
    def _allocate_counts(
        desired_total: int, availability: Dict[int, int], weights: Iterable[float]
    ) -> Dict[int, int]:
        ds = sorted(availability.keys())
        ws = list(weights)
        raw = [int(round((ws[i] if i < len(ws) else 0.0) * desired_total)) for i in range(len(ds))]
        alloc = [min(raw[i], availability[ds[i]]) for i in range(len(ds))]
        diff = desired_total - sum(alloc)
        if diff > 0:
            # add greedily to smaller distances first
            while diff > 0:
                progressed = False
                for i in range(len(ds)):
                    if alloc[i] < availability[ds[i]]:
                        alloc[i] += 1
                        diff -= 1
                        progressed = True
                        if diff == 0:
                            break
                if not progressed:
                    break
        elif diff < 0:
            # remove from largest distances first
            diff = -diff
            while diff > 0:
                progressed = False
                for i in reversed(range(len(ds))):
                    if alloc[i] > 0:
                        alloc[i] -= 1
                        diff -= 1
                        progressed = True
                        if diff == 0:
                            break
                if not progressed:
                    break
        return {ds[i]: alloc[i] for i in range(len(ds))}
