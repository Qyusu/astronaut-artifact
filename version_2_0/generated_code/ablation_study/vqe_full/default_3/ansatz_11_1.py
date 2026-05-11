from typing import Dict, Iterable, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PD_OVSU2_DB_R(BaseVQEAnsatz):
    """Pair-delocalized, overlap-screened symmetric SU(2) with distance bins and residuals + ZZ pair-locking and ZZZ triples.

    Design highlights:
    - Qubit ordering: (1α,1β,2α,2β,...,Mα,Mβ) with M spatial orbitals and JW mapping implicit.
    - Layers (applied to the HF reference):
      1) Layer1: Screened symmetric SU(2) pair blocks on a short-range-biased subset of pairs.
      2) Delocalizer: Distance-binned orbital Givens rotations shared per distance (qml.OrbitalRotation).
      3) Layer2: Distance-binned symmetric SU(2) pair blocks, parameters shared per distance.
      4) Residual microblocks: Additional screened symmetric SU(2) pair blocks.
      5) Pair-locking ZZ terms for pairs in Layer2 ∪ Residuals (shared per distance).
      6) ZZZ triples along the chain (shared parameter across all triples).

    Parameterization (counts):
      - For each d in D: κ_d (delocalizer), α_d and β_d (Layer2), ζ_d (pair-locking ZZ) -> 4*|D| params
      - Layer1 screened pairs: each pair has (α_{pq}, β_{pq}) -> 2*n_L1 pairs
      - Residual pairs: each pair has (â_{pq}, ̂β_{pq}) -> 2*n_res pairs
      - Triples: τ (single) -> 1 param

    Notes:
      - Symmetric SU(2) blocks are implemented as a sandwich:
            U(α, β) = XY(α/2) on α,β spins + imbalance RZ on orbital populations + XY(α/2)
        with shared α on both sides to enable exact 4-shift gradients for α-type parameters.
      - Pair-locking ZZ per pair uses a four-term ZZ pattern consistent with the formula.
      - The pool selection is deterministic, short-range biased, and independent of the device size beyond M.

    Args:
        device: Backend device wrapper.
        hamiltonian: MolecularHamiltonian (use only allowed getters).
        D (Optional[Iterable[int]]): Distance bins used; default (1, 2, 4), auto-pruned to < M.
        alpha_g (float): Layer1 screening intensity factor; default 1.25.
        w_L1 (Optional[Tuple[float, float, float]]): Layer1 distance weights (for d in sorted D). Default (0.60, 0.30, 0.10).
        K_add_factor (float): Residual microblocks as fraction of M. Default 0.5.
        w_res (Optional[Tuple[float, float, float]]): Residual distance weights (for d in sorted D). Default (0.70, 0.20, 0.10).
        K_safe_factor (float): Safety floor for residuals (fraction of M). Default 0.10.
        prepare_hf (bool): Whether to prepare HF reference. Default True.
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
        K_safe_factor: float = 0.10,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters only
        n_qubits = self.hamiltonian.get_n_qubits()
        self.n_qubits: int = n_qubits
        self.M: int = max(0, n_qubits // 2)  # spatial orbitals

        # Hyperparameters (defaults consistent with the design)
        default_D = (1, 2, 4)
        self.D: List[int] = sorted([d for d in (list(D) if D is not None else list(default_D)) if d < max(1, self.M)])
        if len(self.D) == 0 and self.M >= 2:
            # ensure we have at least nearest-neighbour bin if possible
            self.D = [1]
        self.alpha_g: float = float(alpha_g)
        self.K_add_factor: float = float(K_add_factor)
        self.K_safe_factor: float = float(K_safe_factor)
        self.prepare_hf: bool = bool(prepare_hf)

        # Weights per distance (ordered as sorted D)
        if w_L1 is None:
            w_L1 = (0.60, 0.30, 0.10)
        if w_res is None:
            w_res = (0.70, 0.20, 0.10)
        # If D has fewer than 3 distances, renormalize the first len(D) weights
        self.w_L1 = self._normalize_weights(w_L1, len(self.D))
        self.w_res = self._normalize_weights(w_res, len(self.D))

        # Precompute pair pools per distance
        self.pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.D:
            pairs = [(p, p + d) for p in range(0, max(0, self.M - d))]
            self.pairs_by_d[d] = pairs

        # Layer1 counts and pairs (screened, short-range biased)
        n_L1_total_desired = int(round(self.alpha_g * self.M))
        self.n_L1_by_d: Dict[int, int] = self._allocate_counts(
            desired_total=n_L1_total_desired,
            availability={d: len(self.pairs_by_d[d]) for d in self.D},
            weights=self.w_L1,
        )
        self.L1_pairs: List[Tuple[int, int]] = []
        for idx_d, d in enumerate(self.D):
            cnt = self.n_L1_by_d[d]
            self.L1_pairs.extend(self.pairs_by_d[d][:cnt])

        # Residual microblocks counts and pairs
        n_residual_desired = max(int(round(self.K_add_factor * self.M)), int(round(self.K_safe_factor * self.M)))
        self.n_res_by_d: Dict[int, int] = self._allocate_counts(
            desired_total=n_residual_desired,
            availability={d: len(self.pairs_by_d[d]) for d in self.D},
            weights=self.w_res,
        )
        self.res_pairs: List[Tuple[int, int]] = []
        for idx_d, d in enumerate(self.D):
            cnt = self.n_res_by_d[d]
            self.res_pairs.extend(self.pairs_by_d[d][:cnt])

        # Layer2 pairs per distance (all pairs at that distance)
        self.L2_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {d: list(self.pairs_by_d[d]) for d in self.D}

        # ZZ union per distance: Layer2 ∪ Residuals
        self.ZZ_union_by_d: Dict[int, List[Tuple[int, int]]] = {}
        res_set_by_d: Dict[int, set] = {d: set() for d in self.D}
        for d in self.D:
            for (p, q) in self.res_pairs:
                if q - p == d:
                    res_set_by_d[d].add((p, q))
        for d in self.D:
            union = set(self.L2_pairs_by_d[d]) | res_set_by_d[d]
            self.ZZ_union_by_d[d] = sorted(list(union))

        # Parameter indexing plan
        # Order: [kappa_d for d in D] [alpha_d (L2) for d in D] [beta_d (L2) for d in D]
        #        [L1 (alpha,beta) per pair] [Residuals (alpha,beta) per pair]
        #        [zeta_d for d in D] [tau]
        self.kappa_index: Dict[int, int] = {}
        self.alpha_L2_index: Dict[int, int] = {}
        self.beta_L2_index: Dict[int, int] = {}
        self.L1_param_index: List[Tuple[int, int]] = []
        self.res_param_index: List[Tuple[int, int]] = []
        self.zeta_index: Dict[int, int] = {}
        idx = 0
        # kappa_d
        for d in self.D:
            self.kappa_index[d] = idx
            idx += 1
        # alpha_L2_d
        for d in self.D:
            self.alpha_L2_index[d] = idx
            idx += 1
        # beta_L2_d
        for d in self.D:
            self.beta_L2_index[d] = idx
            idx += 1
        # L1 per-pair (alpha, beta)
        for _ in self.L1_pairs:
            self.L1_param_index.append((idx, idx + 1))
            idx += 2
        # Residual per-pair (alpha, beta)
        for _ in self.res_pairs:
            self.res_param_index.append((idx, idx + 1))
            idx += 2
        # zeta_d
        for d in self.D:
            self.zeta_index[d] = idx
            idx += 1
        # tau
        self.tau_index: int = idx
        idx += 1

        self.n_params: int = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PD-OVSU2-DB+R ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare HF reference state with interleaved spin ordering (1α,1β,2α,2β,...)
        if self.prepare_hf and self.n_qubits > 0:
            nelec_active = self.hamiltonian.get_active_electrons()
            nelec_total = self.hamiltonian.get_electrons()
            nelec = int(nelec_active) if int(nelec_active) > 0 else int(nelec_total)
            nelec = max(0, min(nelec, self.n_qubits))
            occ = qml.numpy.zeros(self.n_qubits, dtype=int)
            if nelec > 0:
                occ[:nelec] = 1
            qml.BasisState(state=occ, wires=range(self.n_qubits))

        # Helper lambdas for wire indexing
        def a_wire(p: int) -> int:
            return 2 * p

        def b_wire(p: int) -> int:
            return 2 * p + 1

        # Symmetric SU(2) pair block (exact 4-shift on alpha since used twice)
        def symmetric_su2_pair(alpha: float, beta: float, p: int, q: int) -> None:
            pa, pb, qa, qb = a_wire(p), b_wire(p), a_wire(q), b_wire(q)
            # Left half: XY on each spin
            qml.IsingXY(phi=alpha / 2.0, wires=[pa, qa])
            qml.IsingXY(phi=alpha / 2.0, wires=[pb, qb])
            # Imbalance: e^{-i beta/4 [-(Z_pa+Z_pb) + (Z_qa+Z_qb)]} up to a global phase
            qml.RZ(phi=-beta / 2.0, wires=pa)
            qml.RZ(phi=-beta / 2.0, wires=pb)
            qml.RZ(phi=beta / 2.0, wires=qa)
            qml.RZ(phi=beta / 2.0, wires=qb)
            # Right half
            qml.IsingXY(phi=alpha / 2.0, wires=[pa, qa])
            qml.IsingXY(phi=alpha / 2.0, wires=[pb, qb])

        # Pair-locking ZZ block per pair with shared zeta per distance
        def pair_locking_zz(zeta: float, p: int, q: int) -> None:
            pa, pb, qa, qb = a_wire(p), b_wire(p), a_wire(q), b_wire(q)
            qml.IsingZZ(phi=zeta, wires=[pa, pb])
            qml.IsingZZ(phi=zeta, wires=[qa, qb])
            qml.IsingZZ(phi=-zeta, wires=[pa, qb])
            qml.IsingZZ(phi=-zeta, wires=[qa, pb])

        # 1) Layer1: screened symmetric SU(2) pairs (pair-wise parameters)
        for i, (p, q) in enumerate(self.L1_pairs):
            a_idx, b_idx = self.L1_param_index[i]
            alpha = params[a_idx]
            beta = params[b_idx]
            symmetric_su2_pair(alpha=alpha, beta=beta, p=p, q=q)

        # 2) Delocalizer: shared OrbitalRotation per distance bin
        for d in self.D:
            kappa = params[self.kappa_index[d]]
            for (p, q) in self.pairs_by_d[d]:
                qml.OrbitalRotation(phi=kappa, wires=[a_wire(p), b_wire(p), a_wire(q), b_wire(q)])

        # 3) Layer2: distance-binned symmetric SU(2) with shared params per distance
        for d in self.D:
            alpha_d = params[self.alpha_L2_index[d]]
            beta_d = params[self.beta_L2_index[d]]
            for (p, q) in self.L2_pairs_by_d[d]:
                symmetric_su2_pair(alpha=alpha_d, beta=beta_d, p=p, q=q)

        # 4) Residual microblocks: additional symmetric SU(2) with pair-wise params
        for i, (p, q) in enumerate(self.res_pairs):
            a_idx, b_idx = self.res_param_index[i]
            alpha = params[a_idx]
            beta = params[b_idx]
            symmetric_su2_pair(alpha=alpha, beta=beta, p=p, q=q)

        # 5) Pair-locking ZZ over union(Layer2, Residuals) per distance (shared zeta per d)
        for d in self.D:
            zeta = params[self.zeta_index[d]]
            for (p, q) in self.ZZ_union_by_d[d]:
                pair_locking_zz(zeta=zeta, p=p, q=q)

        # 6) ZZZ triples along chain for both spins (shared tau)
        tau = params[self.tau_index]
        if self.M >= 3:
            for p in range(0, self.M - 2):
                # alpha spin chain
                qml.PauliRot(theta=tau, pauli_word="ZZZ", wires=[a_wire(p), a_wire(p + 1), a_wire(p + 2)])
                # beta spin chain
                qml.PauliRot(theta=tau, pauli_word="ZZZ", wires=[b_wire(p), b_wire(p + 1), b_wire(p + 2)])

    # -------------------------------
    # Internal helpers
    # -------------------------------
    @staticmethod
    def _normalize_weights(w: Tuple[float, ...], k: int) -> List[float]:
        arr = list(w[:k]) if len(w) >= k else list(w) + [0.0] * (k - len(w))
        s = float(sum(arr))
        if s <= 0.0:
            # uniform fallback
            return [1.0 / max(1, k) for _ in range(k)]
        return [wi / s for wi in arr]

    @staticmethod
    def _allocate_counts(
        desired_total: int, availability: Dict[int, int], weights: Iterable[float]
    ) -> Dict[int, int]:
        # availability and weights correspond to the same order of keys sorted ascending
        ds = sorted(availability.keys())
        ws = list(weights)
        # initial allocation
        raw = [int(round(ws[i] * desired_total)) for i in range(len(ds))]
        alloc = [min(raw[i], availability[ds[i]]) for i in range(len(ds))]
        # adjust to meet desired_total if possible
        diff = desired_total - sum(alloc)
        # add greedily to smaller distances first (short-range bias)
        if diff > 0:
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
                    break  # capacity reached
        elif diff < 0:
            # trim from largest distances first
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
