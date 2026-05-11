from typing import Dict, Iterable, List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SagaLRPBPalV3Ansatz(BaseVQEAnsatz):
    """SAGA-LRPB-Pal v3 ansatz: Quantified Locality, Cost-Bound Pruning, and Low-Cost Thouless Aids.

    Design (concise):
    - Palindromic, number-conserving layers with local RZ, intra-occupied/virtual Givens chains, matched occ→vir pairs, and a pruned set of additional XY edges.
    - Cost-bound pruning via a conservative CNOT cost model and a linear per-layer budget C_target(N)=c*N_sp with c=8 by default.
    - Optional protected edges can be supplied (e.g., from external MP2/CISD diagnostics) and are always kept.
    - Default choices are intentionally conservative and independent of qubit count; works for any number of qubits.

    Circuit layer (for each layer ℓ):
        [∏_r RZ_r(φ_r^ℓ)] · U_occ(γ_occ^ℓ/2) · U_vir(γ_vir^ℓ/2)
        · [∏_{p∈occ} XY_{p,q*(p)}(θ_p^ℓ)] · [∏_{(p,q)∈M_kept} XY_{p,q}(Θ_{pq}^ℓ)]
        · U_vir(γ_vir^ℓ/2) · U_occ(γ_occ^ℓ/2)

    Notes:
    - XY_{i,j}(α) is implemented as IsingXX(α) followed by IsingYY(α), which equals exp(-i α (XX+YY)/2) since XX and YY commute.
    - HF reference state is prepared by default.

    Hyperparameters are set to reasonable accuracy-oriented defaults aligned with the v3 spec.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (only allowed methods are used)
        layers (int, default=3): number of palindromic layers L
        c_per_sp (float, default=8.0): per-layer CNOT budget coefficient c in C_target(N)=c*N_sp
        compile_mode (str, default='parity'): cost model for pruning; choices {'parity','matchgate'}
        slack_factor (float, default=1.5): conservative slack multiplier in cost estimates
        beta_cancel (float, default=0.65): two-qubit cancellation factor in palindromic compilation estimates
        C_base (int, default=2): CNOTs per hop in parity/JW mapping cost model
        C_matchgate (int, default=6): CNOTs per nearest-neighbor XY/matchgate primitive
        SWAP_cost (int, default=3): CNOTs per SWAP (used in amortized estimates)
        max_candidate_range (int, default=3): maximum |i-j| to include for extra candidate edges beyond nearest neighbors
        backbone_mandatory (bool, default=True): always include nearest-neighbor chain edges
        prepare_hf (bool, default=True): prepare Hartree-Fock reference determinant |Φ_HF⟩
        protected_edges (Optional[Sequence[Tuple[int,int]]], default=None): externally mandated edges to always keep

        Note: Thouless-related meta-parameters are stored for reproducibility but not executed inside this circuit.
        K_thouless (int, default=2), alpha_thouless (float, default=0.5).

    Example:
        ansatz = SagaLRPBPalV3Ansatz(device, hamil)  # params must have shape (ansatz.n_params,)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        c_per_sp: float = 8.0,
        compile_mode: str = "parity",
        slack_factor: float = 1.5,
        beta_cancel: float = 0.65,
        C_base: int = 2,
        C_matchgate: int = 6,
        SWAP_cost: int = 3,
        max_candidate_range: int = 3,
        backbone_mandatory: bool = True,
        prepare_hf: bool = True,
        protected_edges: Optional[Sequence[Tuple[int, int]]] = None,
        K_thouless: int = 2,
        alpha_thouless: float = 0.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (only allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_so: int = int(self.hamiltonian.get_active_spin_orbitals())
        if n_so <= 0 or n_so != self.n_qubits:
            # Fall back to n_qubits as active spin orbitals in case active info is not distinct
            n_so = self.n_qubits
        n_sp: int = max(1, n_so // 2)
        self.n_sp: int = n_sp

        # Electrons (active if available)
        n_elec: int = int(self.hamiltonian.get_active_electrons())
        if n_elec <= 0:
            n_elec = int(self.hamiltonian.get_electrons())
        self.n_elec: int = max(0, min(n_elec, self.n_qubits))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.c_per_sp: float = float(c_per_sp)
        self.compile_mode: str = compile_mode if compile_mode in {"parity", "matchgate"} else "parity"
        self.slack_factor: float = float(slack_factor)
        self.beta_cancel: float = float(beta_cancel)
        self.C_base: int = int(C_base)
        self.C_matchgate: int = int(C_matchgate)
        self.SWAP_cost: int = int(SWAP_cost)
        self.max_candidate_range: int = max(1, int(max_candidate_range))
        self.backbone_mandatory: bool = bool(backbone_mandatory)
        self.prepare_hf: bool = bool(prepare_hf)
        self.protected_edges: List[Tuple[int, int]] = []
        if protected_edges is not None:
            # sanitize and keep within [0, n_qubits)
            for (i, j) in protected_edges:
                if i == j:
                    continue
                a, b = (int(i), int(j))
                if 0 <= a < self.n_qubits and 0 <= b < self.n_qubits:
                    self.protected_edges.append((min(a, b), max(a, b)))
        # Thouless meta (not executed here; stored for reproducibility)
        self.K_thouless: int = max(1, int(K_thouless))
        self.alpha_thouless: float = float(alpha_thouless)

        # Define occupied/virtual index sets (simple HF filling convention)
        self.occ_indices: List[int] = list(range(self.n_elec))
        self.vir_indices: List[int] = list(range(self.n_elec, self.n_qubits))

        # Pair map q*(p): map each occupied spin-orbital to a virtual one (greedy, aligned by index)
        self.qstar_map: Dict[int, int] = {}
        if len(self.vir_indices) > 0:
            for k, p in enumerate(self.occ_indices):
                q = self.vir_indices[min(k, len(self.vir_indices) - 1)]
                self.qstar_map[p] = q

        # Construct candidate edges and select pruned set under the cost model
        self.candidate_edges: List[Tuple[int, int]] = self._build_candidate_edges()
        self.kept_edges: List[Tuple[int, int]] = self._select_edges_under_budget(
            self.candidate_edges
        )

        # Parameter counting per layer:
        # - local RZ on all qubits: n_qubits
        # - U_occ and U_vir chain parameters: γ_occ, γ_vir (2 scalars)
        # - occ→q*(p) couplings: len(occ_indices)
        # - kept edges: len(kept_edges)
        params_per_layer = self.n_qubits + 2 + len(self.occ_indices) + len(self.kept_edges)
        self.n_params = self.layers * params_per_layer

    # ------------------------- internal helpers -------------------------
    def _edge_key(self, i: int, j: int) -> Tuple[int, int]:
        return (min(i, j), max(i, j))

    def _distance_linear(self, i: int, j: int) -> int:
        return abs(i - j)

    def _edge_cost(self, i: int, j: int) -> float:
        # Conservative CNOT cost per edge under selected compile mode
        d = self._distance_linear(i, j)
        if self.compile_mode == "matchgate":
            # Nearest-neighbor matchgate cost plus conservative routing; keep simple and pessimistic
            # Use per-edge cost = C_matchgate + SWAP_cost * max(0, d-1)
            return float(self.C_matchgate + self.SWAP_cost * max(0, d - 1))
        # parity/JW default: 2*C_base per hop + endpoint overhead (2)
        return float(2 * self.C_base * d + 2)

    def _build_candidate_edges(self) -> List[Tuple[int, int]]:
        edges_set = set()
        edges: List[Tuple[int, int]] = []

        # 1) Backbone nearest-neighbor chain
        for i in range(self.n_qubits - 1):
            e = self._edge_key(i, i + 1)
            if e not in edges_set:
                edges_set.add(e)
                edges.append(e)

        # 2) Occ-vir aligned pairs (q*(p))
        for p, q in self.qstar_map.items():
            e = self._edge_key(p, q)
            if e not in edges_set:
                edges_set.add(e)
                edges.append(e)

        # 3) Extra localized pairs up to a maximum range
        for d in range(2, self.max_candidate_range + 1):
            for i in range(self.n_qubits - d):
                e = self._edge_key(i, i + d)
                if e not in edges_set:
                    edges_set.add(e)
                    edges.append(e)

        # 4) Include any protected edges explicitly
        for (i, j) in self.protected_edges:
            e = self._edge_key(i, j)
            if e not in edges_set:
                edges_set.add(e)
                edges.append(e)

        return edges

    def _edge_benefit(self, i: int, j: int) -> float:
        # Heuristic benefit proxy B_{ij}: prefer occ-vir and short-range
        e = self._edge_key(i, j)
        d = self._distance_linear(*e)
        base = 1.0 / (1.0 + d)
        if (i in self.occ_indices and j in self.vir_indices) or (
            j in self.occ_indices and i in self.vir_indices
        ):
            base *= 2.5  # prioritize occ-vir couplings
        # Slight bump for backbone edges
        if d == 1:
            base *= 1.5
        return base

    def _select_edges_under_budget(self, candidates: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        # Per-layer target and conservative effective budget after slack/cancellation
        C_target = self.c_per_sp * float(self.n_sp)

        # Mandatory set: backbone and protected edges
        mandatory_set = set()
        if self.backbone_mandatory:
            for i in range(self.n_qubits - 1):
                mandatory_set.add(self._edge_key(i, i + 1))
        for e in self.protected_edges:
            mandatory_set.add(self._edge_key(*e))

        # Start with mandatory edges
        selected: List[Tuple[int, int]] = []
        raw_cost = 0.0
        for e in candidates:
            if self._edge_key(*e) in mandatory_set:
                selected.append(e)
                raw_cost += self._edge_cost(*e)

        # Greedy add of remaining edges by utility U = B/C
        remaining: List[Tuple[Tuple[int, int], float]] = []
        for e in candidates:
            if self._edge_key(*e) in mandatory_set:
                continue
            C = self._edge_cost(*e)
            B = self._edge_benefit(*e)
            U = B / max(1e-9, C)
            remaining.append((e, U))
        remaining.sort(key=lambda x: x[1], reverse=True)

        # Effective cost after slack and cancellation
        def effective(cost_sum: float) -> float:
            return self.slack_factor * self.beta_cancel * cost_sum

        for e, _ in remaining:
            trial_cost = raw_cost + self._edge_cost(*e)
            if effective(trial_cost) <= C_target:
                selected.append(e)
                raw_cost = trial_cost

        # Ensure determinism and uniqueness
        uniq = []
        seen = set()
        for e in selected:
            k = self._edge_key(*e)
            if k not in seen:
                seen.add(k)
                uniq.append(k)
        return uniq

    def _apply_xy(self, i: int, j: int, angle: float) -> None:
        # XY(θ) = exp(-i θ/2 (XX + YY)) implemented via commuting factors
        qml.IsingXX(phi=angle, wires=[i, j])
        qml.IsingYY(phi=angle, wires=[i, j])

    def _givens_chain(self, indices: Sequence[int], angle: float) -> None:
        # Apply nearest-neighbor XY rotations with a uniform angle across the provided index list
        if len(indices) < 2:
            return
        for a, b in zip(indices[:-1], indices[1:]):
            self._apply_xy(a, b, angle)

    # --------------------------- circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-LRPB-Pal v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters with shape (n_params,).
                Ordering per layer ℓ (0-indexed):
                    - RZ angles φ_r^ℓ for r=0..n_qubits-1
                    - γ_occ^ℓ (scalar)
                    - γ_vir^ℓ (scalar)
                    - θ_p^ℓ for p in occ_indices (order as stored)
                    - Θ_{pq}^ℓ for (p,q) in kept_edges (order as stored)
        """
        # Optional HF state preparation
        if self.prepare_hf:
            bitstr = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
            if self.n_elec > 0:
                bitstr = qml.numpy.array(
                    [1] * self.n_elec + [0] * (self.n_qubits - self.n_elec), dtype=int
                )
            qml.BasisState(state=bitstr, wires=list(range(self.n_qubits)))

        idx = 0
        for _ in range(self.layers):
            # 1) Local RZ layer
            for r in range(self.n_qubits):
                qml.RZ(phi=params[idx], wires=r)
                idx += 1

            # 2) U_occ(γ_occ/2) and U_vir(γ_vir/2)
            gamma_occ = params[idx]
            idx += 1
            gamma_vir = params[idx]
            idx += 1
            self._givens_chain(self.occ_indices, angle=gamma_occ / 2.0)
            self._givens_chain(self.vir_indices, angle=gamma_vir / 2.0)

            # 3) Matched occ→vir pairs with individual angles θ_p
            for p in self.occ_indices:
                q = self.qstar_map.get(p, None)
                if q is None:
                    continue
                theta_p = params[idx]
                idx += 1
                self._apply_xy(p, q, theta_p)

            # 4) Additional kept edges with angles Θ_{pq}
            for (p, q) in self.kept_edges:
                theta_pq = params[idx]
                idx += 1
                self._apply_xy(p, q, theta_pq)

            # 5) Palindromic closure
            self._givens_chain(self.vir_indices, angle=gamma_vir / 2.0)
            self._givens_chain(self.occ_indices, angle=gamma_occ / 2.0)
