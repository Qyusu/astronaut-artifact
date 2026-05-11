from typing import cast, Dict, List, Optional, Set, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PDOVSU2DBHeisR(BaseVQEAnsatz):
    """PD-OVSU2-DB+HeisR ansatz (refined v2).

    Layering (paired-JW wire convention assumed: [1α,1β,2α,2β,...]):
      1) OV layer: symmetric SU(2) pair blocks on occupied→virtual pairs with per-pair (alpha,beta).
      2) Delocalizer: distance-binned DoubleExcitation with shared kappa_d.
      3) Distance-binned shared symmetric SU(2) with shared (alpha_d,beta_d) per distance.
      4) Sparse residual symmetric SU(2) on K residual pairs with per-pair (alpha,beta).
      5) Heisenberg singlet projector per distance (on union of 3)∪(4)), Trotterized.

    Hyperparameters default to settings expected to yield strong performance per design guidance.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (accessed only through allowed getters)
        ov_pairs_per_occ: number of virtual partners each occupied orbital couples to in Layer-1
        deloc_distances: distances d used in delocalizer layer
        shared_distances: distances d used in distance-binned shared SU(2) layer
        residual_count: number of residual pairs (R) added in Layer-4
        include_heisenberg: whether to include Heisenberg projector layer
        heis_distances: distances used in Heisenberg layer (if None, equals shared_distances plus distances present in residual pairs)
        heis_tau_default: default τ_d value (recommended 0.015)
        heis_trotter_order: Suzuki–Trotter order (recommended 2 for symmetric)
        heis_trotter_slices: number of Trotter slices (recommended 2)
        heis_trainable: whether τ_d are trainable parameters
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        ov_pairs_per_occ: int = 2,
        deloc_distances: Optional[List[int]] = None,
        shared_distances: Optional[List[int]] = None,
        residual_count: int = 1,
        include_heisenberg: bool = True,
        heis_distances: Optional[List[int]] = None,
        heis_tau_default: float = 0.015,
        heis_trotter_order: int = 2,
        heis_trotter_slices: int = 2,
        heis_trainable: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Spatial orbitals count under paired-JW convention
        self.M: int = max(1, self.n_qubits // 2)

        # Defaults for distances (bounded by system size)
        def valid_distances(cands: List[int]) -> List[int]:
            return [d for d in cands if 1 <= d <= max(1, self.M - 1)]

        self.deloc_distances: List[int] = (
            valid_distances([1, 2, 4]) if deloc_distances is None else valid_distances(deloc_distances)
        )
        self.shared_distances: List[int] = (
            valid_distances([1, 2, 4]) if shared_distances is None else valid_distances(shared_distances)
        )

        # Electrons and occupied/virtual partition (closed-shell heuristic)
        ne_active = 0
        try:
            ne_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne_active = 0
        if ne_active <= 0:
            try:
                ne_active = int(self.hamiltonian.get_electrons())
            except Exception:
                ne_active = 0
        self.ne: int = max(0, min(self.n_qubits, ne_active))
        self.ne_pairs: int = max(0, min(self.M, self.ne // 2))

        # OV pairs: for each occupied p, couple to closest virtuals
        self.ov_pairs_per_occ: int = max(0, int(ov_pairs_per_occ))
        occ = list(range(self.ne_pairs))
        virt = list(range(self.ne_pairs, self.M))
        self.ov_pairs: List[Tuple[int, int]] = []
        if len(occ) > 0 and len(virt) > 0 and self.ov_pairs_per_occ > 0:
            for p in occ:
                # sort virtuals by |q-p|
                v_sorted = sorted(virt, key=lambda q: abs(q - p))
                for q in v_sorted[: self.ov_pairs_per_occ]:
                    pair = (min(p, q), max(p, q))
                    if pair not in self.ov_pairs:
                        self.ov_pairs.append(pair)

        # Distance-based pair lists
        def pairs_at_distance(d: int) -> List[Tuple[int, int]]:
            return [(p, p + d) for p in range(self.M - d)]

        self.deloc_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: pairs_at_distance(d) for d in self.deloc_distances
        }
        self.shared_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: pairs_at_distance(d) for d in self.shared_distances
        }

        # Residual pairs R: choose farthest pairs not already in shared set
        all_used: Set[Tuple[int, int]] = set()
        for d in self.shared_distances:
            all_used.update(self.shared_pairs_by_d[d])
        candidates: List[Tuple[int, int]] = []
        for d in range(1, max(1, self.M - 0)):
            candidates.extend(pairs_at_distance(d))
        # remove already used
        candidates = [pq for pq in candidates if pq not in all_used]
        # sort by distance descending, then by centrality
        candidates.sort(key=lambda pq: (-(pq[1] - pq[0]), abs((pq[0] + pq[1]) / 2 - (self.M - 1) / 2)))
        K = max(0, int(residual_count))
        self.residual_pairs: List[Tuple[int, int]] = candidates[:K]

        # Heisenberg layer configuration
        self.include_heisenberg: bool = bool(include_heisenberg)
        base_heis_dists = self.shared_distances if heis_distances is None else valid_distances(heis_distances)
        # Ensure distances of residuals are included
        resid_dists = sorted({q - p for (p, q) in self.residual_pairs})
        heis_dists_full = sorted(set(base_heis_dists).union(resid_dists))
        self.heis_distances: List[int] = heis_dists_full
        self.heis_tau_default: float = float(heis_tau_default)
        self.heis_trotter_order: int = int(heis_trotter_order)
        if self.heis_trotter_order != 1 and self.heis_trotter_order % 2 == 1:
            # ensure valid order (1 or even)
            self.heis_trotter_order = 2
        self.heis_trotter_slices: int = max(1, int(heis_trotter_slices))
        self.heis_trainable: bool = bool(heis_trainable)

        # Build parameter indexing
        self.param_index: Dict[str, object] = {}
        pos = 0

        # Layer-1 OV symmetric SU(2): per-pair (alpha, beta)
        self.param_index["ov"] = []  # list of tuples ((p,q), alpha_idx, beta_idx)
        for (p, q) in self.ov_pairs:
            self.param_index["ov"].append(((p, q), pos, pos + 1))
            pos += 2

        # Layer-2 delocalizer: per-distance kappa_d shared across all (p,p+d)
        self.param_index["deloc"] = {}
        for d in self.deloc_distances:
            if len(self.deloc_pairs_by_d.get(d, [])) > 0:
                self.param_index["deloc"][d] = pos
                pos += 1

        # Layer-3 shared symmetric SU(2): per-distance (alpha_d, beta_d)
        self.param_index["shared"] = {}
        for d in self.shared_distances:
            if len(self.shared_pairs_by_d.get(d, [])) > 0:
                self.param_index["shared"][d] = (pos, pos + 1)
                pos += 2

        # Layer-4 residual symmetric SU(2): per-pair (alpha, beta)
        self.param_index["residual"] = []
        for (p, q) in self.residual_pairs:
            self.param_index["residual"].append(((p, q), pos, pos + 1))
            pos += 2

        # Layer-5 Heisenberg: per-distance tau_d (optional trainable)
        self.heis_tau_map: Dict[int, float] = {d: self.heis_tau_default for d in self.heis_distances}
        if self.include_heisenberg and self.heis_trainable:
            self.param_index["heis"] = {}
            for d in self.heis_distances:
                self.param_index["heis"][d] = pos
                pos += 1

        # Total number of parameters
        self.n_params: int = max(1, pos)

    # ------------------- wire helpers -------------------
    def _wa(self, p: int) -> int:
        return 2 * p

    def _wb(self, p: int) -> int:
        return 2 * p + 1

    # ------------------- gate blocks -------------------
    def _number_diff_rotation(self, p: int, q: int, beta: float) -> None:
        # exp(-i beta/2 (N_p - N_q)) = product of RZ with angles {-beta/2 on pα,pβ, +beta/2 on qα,qβ}
        qml.RZ(phi=-beta / 2.0, wires=self._wa(p))
        qml.RZ(phi=-beta / 2.0, wires=self._wb(p))
        qml.RZ(phi=beta / 2.0, wires=self._wa(q))
        qml.RZ(phi=beta / 2.0, wires=self._wb(q))

    def _pair_su2_block(self, p: int, q: int, alpha: float, beta: float) -> None:
        wires = [self._wa(p), self._wb(p), self._wa(q), self._wb(q)]
        qml.DoubleExcitation(phi=alpha, wires=wires)
        self._number_diff_rotation(p=p, q=q, beta=beta)
        qml.DoubleExcitation(phi=alpha, wires=wires)

    def _double_excitation(self, p: int, q: int, kappa: float) -> None:
        # Implements exp(-i kappa P_{pq}) by setting phi = 2*kappa on DoubleExcitation
        wires = [self._wa(p), self._wb(p), self._wa(q), self._wb(q)]
        qml.DoubleExcitation(phi=2.0 * kappa, wires=wires)

    def _heisenberg_pair(self, p: int, q: int, tau: float) -> None:
        # Build H = -(1/2) * sum_{sigma in {a,b}} (XX+YY+ZZ) on (p_sigma, q_sigma)
        ops = []
        for w1, w2 in [(self._wa(p), self._wa(q)), (self._wb(p), self._wb(q))]:
            ops.extend(
                [
                    qml.PauliX(w1) @ qml.PauliX(w2),
                    qml.PauliY(w1) @ qml.PauliY(w2),
                    qml.PauliZ(w1) @ qml.PauliZ(w2),
                ]
            )
        coeffs = [-0.5] * len(ops)
        H = qml.Hamiltonian(coeffs=coeffs, observables=ops)
        qml.TrotterProduct(
            hamiltonian=H,
            time=tau,
            n=self.heis_trotter_slices,
            order=self.heis_trotter_order,
            check_hermitian=True,
        )

    # ------------------- state preparation -------------------
    def _prepare_hf(self) -> None:
        # Prepare a paired-JW closed-shell HF: occupy first ne spin-orbitals
        for i in range(self.ne):
            qml.PauliX(wires=i)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PD-OVSU2-DB+HeisR ansatz circuit.

        Args:
            params: trainable parameters, shape (n_params,)
        """
        # 0) Reference state
        self._prepare_hf()

        # Protect against unused trailing dummy param
        def get_param(i: int):
            if i < len(params):
                return params[i]
            return qml.numpy.array(0.0)

        # 1) OV symmetric SU(2)
        for (p, q), ia, ib in self.param_index.get("ov", []):
            alpha = get_param(ia)
            beta = get_param(ib)
            self._pair_su2_block(p=p, q=q, alpha=alpha, beta=beta)

        # 2) Delocalizer
        for d, idx in self.param_index.get("deloc", {}).items():
            kappa_d = get_param(idx)
            for (p, q) in self.deloc_pairs_by_d.get(d, []):
                self._double_excitation(p=p, q=q, kappa=kappa_d)

        # 3) Shared symmetric SU(2) per distance
        for d, (ia, ib) in self.param_index.get("shared", {}).items():
            alpha_d = get_param(ia)
            beta_d = get_param(ib)
            for (p, q) in self.shared_pairs_by_d.get(d, []):
                self._pair_su2_block(p=p, q=q, alpha=alpha_d, beta=beta_d)

        # 4) Residual symmetric SU(2)
        for (p, q), ia, ib in self.param_index.get("residual", []):
            hat_alpha = get_param(ia)
            hat_beta = get_param(ib)
            self._pair_su2_block(p=p, q=q, alpha=hat_alpha, beta=hat_beta)

        # 5) Heisenberg layer
        if self.include_heisenberg and self.M >= 2:
            # Collect pairs per distance from shared and residual sets (union)
            heis_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.heis_distances}
            for d in self.heis_distances:
                heis_pairs_by_d[d].extend(self.shared_pairs_by_d.get(d, []))
            for (p, q) in self.residual_pairs:
                d = q - p
                if d in heis_pairs_by_d:
                    if (p, q) not in heis_pairs_by_d[d]:
                        heis_pairs_by_d[d].append((p, q))
            for d in self.heis_distances:
                tau_d = (
                    get_param(self.param_index.get("heis", {}).get(d, -1))
                    if self.heis_trainable
                    else float(self.heis_tau_map.get(d, self.heis_tau_default))
                )
                if tau_d == 0.0:
                    continue
                for (p, q) in heis_pairs_by_d.get(d, []):
                    self._heisenberg_pair(p=p, q=q, tau=tau_d)
