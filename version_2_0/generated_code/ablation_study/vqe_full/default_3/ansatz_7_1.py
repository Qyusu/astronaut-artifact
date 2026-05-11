from typing import cast, Dict, List, Tuple, Optional

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SymOVSU2DBv12(BaseVQEAnsatz):
    """Sym-OVSU2-DB v1.2 ansatz.

    Particle-number and Sz-preserving ansatz with:
      - Dyadic prelayer (pair-hopping) across pruned dyadic distances.
      - Main layers: first layer fully untied per pair; subsequent layers tied per distance.
      - Per-layer Z-phase on each spin orbital.

    The ansatz auto-scales with the number of qubits and prepares an HF reference state.

    Args:
        device: target device wrapper
        hamiltonian: molecular Hamiltonian (qxmt wrapper)
        L_main: number of main layers (>=1)
        mapping_choice: one of {"auto","JW","BK","ancilla","fSWAP","native"}; used for preflight cost model
        preflight_mode: {"simulator","hardware"}; in simulator mode prelayer is enabled by default (light pruning)
        ancilla_use: whether ancilla mapping can be used by preflight if selected
        D_candidate: optional list of dyadic distances to consider; if None, use full dyadic set up to floor(M/2)
        routing_factor: topology overhead multiplier r
        c_swap: CNOTs per SWAP-like primitive (for fSWAP cost model)
        c_ent: local entangler overhead constant (for fSWAP cost model)
        L_est: estimated JW parity length; default round(max(1, N/3))
        p2: average two-qubit gate error rate (hardware preflight)
        F_target: desired circuit fidelity (hardware preflight)
        max_two_qubit_budget: hard cap on two-qubit budget (if provided)
        alpha_g: gradient-explained heuristic scalar for main-layer pair count
        a_amp: ancilla amortization factor in [1,2]
        c_BK: BK cost model slope
        c_BK0: BK cost model offset
        c_native: native entangler CNOT-equivalent
        d_avg: average orbital distance for fSWAP model; if None, estimated as mean(D_pruned)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 3,
        mapping_choice: str = "BK",
        preflight_mode: str = "simulator",
        ancilla_use: bool = False,
        D_candidate: Optional[List[int]] = None,
        routing_factor: float = 1.0,
        c_swap: int = 3,
        c_ent: int = 4,
        L_est: Optional[int] = None,
        p2: Optional[float] = None,
        F_target: Optional[float] = None,
        max_two_qubit_budget: Optional[int] = None,
        alpha_g: float = 1.25,
        a_amp: float = 1.0,
        c_BK: int = 3,
        c_BK0: int = 4,
        c_native: int = 6,
        d_avg: Optional[float] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # spatial orbitals

        # Defaults chosen for high accuracy on simulators and reasonable hardware paths
        self.L_main: int = max(1, int(L_main))
        self.mapping_choice: str = mapping_choice
        self.preflight_mode: str = preflight_mode
        self.ancilla_use: bool = ancilla_use
        self.routing_factor: float = float(routing_factor)
        self.c_swap: int = int(c_swap)
        self.c_ent: int = int(c_ent)
        self.L_est: int = int(L_est) if L_est is not None else max(1, round(self.n_qubits / 3))
        self.p2: Optional[float] = p2
        self.F_target: Optional[float] = F_target
        self.max_two_qubit_budget: Optional[int] = max_two_qubit_budget
        self.alpha_g: float = float(alpha_g)
        self.a_amp: float = max(1.0, min(2.0, float(a_amp)))
        self.c_BK: int = int(c_BK)
        self.c_BK0: int = int(c_BK0)
        self.c_native: int = int(c_native)
        self.d_avg: Optional[float] = d_avg

        # Dyadic candidate set
        full_dyadic = self._full_dyadic_set(self.M)
        if D_candidate is None or len(D_candidate) == 0:
            D_candidate = full_dyadic[:]
        else:
            D_candidate = sorted([d for d in D_candidate if 1 <= d <= max(1, self.M // 2)])
            if len(D_candidate) == 0:
                D_candidate = full_dyadic[:]

        # Default pruning for simulator: keep up to min(ceil(log2 M), 4) scales
        default_keep = min(max(1, math.ceil(math.log2(self.M)) if self.M > 1 else 1), 4)
        D_default = D_candidate[:default_keep]

        # Preflight pruning / mapping recommendation
        self.recommended_mapping: str = self.mapping_choice
        if self.preflight_mode == "hardware" or (self.max_two_qubit_budget is not None) or (
            self.p2 is not None and self.F_target is not None
        ) or (self.mapping_choice == "auto"):
            D_pruned, recommended_mapping = self._preflight_recommend(
                N=self.n_qubits,
                M=self.M,
                D_candidate=D_candidate,
                mapping_choice=self.mapping_choice,
                ancilla_use=self.ancilla_use,
                L_est=self.L_est,
                routing_factor=self.routing_factor,
                c_swap=self.c_swap,
                c_ent=self.c_ent,
                p2=self.p2,
                F_target=self.F_target,
                max_two_qubit_budget=self.max_two_qubit_budget,
                alpha_g=self.alpha_g,
                a_amp=self.a_amp,
                c_BK=self.c_BK,
                c_BK0=self.c_BK0,
                c_native=self.c_native,
            )
            self.D_pruned: List[int] = D_pruned if len(D_pruned) > 0 else D_default
            if recommended_mapping is not None:
                self.recommended_mapping = recommended_mapping
        else:
            self.D_pruned = D_default

        # Pair lists grouped by distance (unique unordered pairs, p<q)
        self.pairs_by_d: Dict[int, List[Tuple[int, int]]] = self._build_pair_lists(self.M, self.D_pruned)
        self.all_pairs: List[Tuple[int, int]] = [
            pq for d in self.D_pruned for pq in self.pairs_by_d[d]
        ]

        # Parameter counting
        K = len(self.D_pruned)
        P = len(self.all_pairs)
        # prelayer: kappa per distance
        n_pre = K
        # main layer 1: alpha, beta per pair
        n_layer1 = 2 * P
        # subsequent layers: tied per distance (alpha, beta for each d)
        n_tied = (self.L_main - 1) * 2 * K if self.L_main >= 2 else 0
        # per-layer single-qubit Z phases
        n_phi = self.L_main * self.n_qubits
        self.n_params = n_pre + n_layer1 + n_tied + n_phi

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define Sym-OVSU2-DB v1.2 circuit.

        - HF reference preparation
        - Dyadic prelayer: pair-hopping DoubleExcitations with kappa_d per distance
        - Main layers: SU(2) blocks per pair (untied in layer 1, distance-tied in later layers)
        - Per-layer on-site Z phases on all spin orbitals

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Prepare HF state
        self._prepare_hf_reference()

        idx = 0
        K = len(self.D_pruned)

        # Prelayer: one DoubleExcitation angle per distance (applied to all pairs at that distance)
        for d_i, d in enumerate(self.D_pruned):
            kappa_d = params[idx + d_i]
            for (p, q) in self.pairs_by_d[d]:
                wires = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
                qml.DoubleExcitation(phi=kappa_d, wires=wires)
        idx += K

        # Main layers
        # Layer 1: fully untied per pair (alpha,beta per pair)
        # SU(2) block: DoubleExcitation(alpha/2) -> Sz(beta) -> DoubleExcitation(alpha/2)
        for (p, q) in self.all_pairs:
            alpha = params[idx]
            beta = params[idx + 1]
            idx += 2
            self._su2_pair_block(p=p, q=q, alpha=alpha, beta=beta)
        # Per-layer on-site Z phases (RZ(phi) implements exp(-i phi/2 Z))
        for w in range(self.n_qubits):
            phi = params[idx + w]
            qml.RZ(phi=phi, wires=w)
        idx += self.n_qubits

        # Layers 2..L_main: tied per distance
        for _layer in range(2, self.L_main + 1):
            # distance-tied alphas and betas for this layer
            alphas = []
            betas = []
            for _ in self.D_pruned:
                alphas.append(params[idx])
                betas.append(params[idx + 1])
                idx += 2
            # apply per distance to all corresponding pairs
            for d_i, d in enumerate(self.D_pruned):
                a_d = alphas[d_i]
                b_d = betas[d_i]
                for (p, q) in self.pairs_by_d[d]:
                    self._su2_pair_block(p=p, q=q, alpha=a_d, beta=b_d)
            # per-layer Z phases
            for w in range(self.n_qubits):
                phi = params[idx + w]
                qml.RZ(phi=phi, wires=w)
            idx += self.n_qubits

    # -------------------- helpers --------------------

    def _su2_pair_block(self, p: int, q: int, alpha: float, beta: float) -> None:
        """Applies symmetric SU(2) block for a spatial-orbital pair (p,q).

        Implemented with DoubleExcitation (pair hopping) and Sz-like Z phase:
          U = e^{-i (alpha/2) Sx} e^{-i beta Sz} e^{-i (alpha/2) Sx}
        where Sz is realized via Z rotations on spin orbitals of p and q.
        """
        wires = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
        # Pair-hopping half-rotation
        qml.DoubleExcitation(phi=alpha / 2.0, wires=wires)
        # Sz-phase via Z rotations (up to global phase):
        # Apply RZ(-beta/2) to p alpha/beta, and RZ(+beta/2) to q alpha/beta
        qml.RZ(phi=-beta / 2.0, wires=2 * p)
        qml.RZ(phi=-beta / 2.0, wires=2 * p + 1)
        qml.RZ(phi=beta / 2.0, wires=2 * q)
        qml.RZ(phi=beta / 2.0, wires=2 * q + 1)
        # Pair-hopping half-rotation
        qml.DoubleExcitation(phi=alpha / 2.0, wires=wires)

    def _prepare_hf_reference(self) -> None:
        """Prepare a closed-shell-like HF reference by filling lowest spin orbitals.
        Uses active electrons if provided; otherwise total electrons.
        """
        # Use active_electrons if available; fall back to total electrons
        try:
            e_total = int(self.hamiltonian.get_active_electrons())
        except Exception:
            e_total = int(self.hamiltonian.get_electrons())
        e_total = max(0, min(e_total, self.n_qubits))
        occ = [0] * self.n_qubits
        remaining = e_total
        # Fill spin orbitals in (p,alpha)->(p,beta) order
        for p in range(self.M):
            for s in (0, 1):
                if remaining <= 0:
                    break
                w = 2 * p + s
                if w < self.n_qubits:
                    occ[w] = 1
                    remaining -= 1
            if remaining <= 0:
                break
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    @staticmethod
    def _full_dyadic_set(M: int) -> List[int]:
        """Return full dyadic set {1,2,4,...} up to floor(M/2)."""
        max_d = max(1, M // 2)
        ds: List[int] = []
        val = 1
        while val <= max_d:
            ds.append(val)
            val *= 2
        return ds

    @staticmethod
    def _build_pair_lists(M: int, D_list: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        """Unique unordered ring pairs for each distance d with p<q.
        Wires per spatial orbital p: (2p, 2p+1).
        """
        pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for d in D_list:
            seen: set = set()
            plist: List[Tuple[int, int]] = []
            for p in range(M):
                q = (p + d) % M
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                plist.append((a, b))
            pairs_by_d[d] = plist
        return pairs_by_d

    def _preflight_recommend(
        self,
        N: int,
        M: int,
        D_candidate: List[int],
        mapping_choice: str,
        ancilla_use: bool,
        L_est: int,
        routing_factor: float,
        c_swap: int,
        c_ent: int,
        p2: Optional[float],
        F_target: Optional[float],
        max_two_qubit_budget: Optional[int],
        alpha_g: float,
        a_amp: float,
        c_BK: int,
        c_BK0: int,
        c_native: int,
    ) -> Tuple[List[int], Optional[str]]:
        """Preflight estimator for dyadic pruning and mapping recommendation.
        Returns (D_pruned, recommended_mapping)
        """
        # Per-pair CNOT-equivalents
        def c_pair_for(mapping: str, Nq: int, Lp: int) -> float:
            if mapping == "JW":
                return 4 * Lp + 8
            if mapping in ("BK", "parity"):
                return c_BK * math.ceil(math.log2(max(2, Nq))) + c_BK0
            if mapping == "ancilla":
                base = 2 * Lp + 6
                return base / max(1.0, min(2.0, a_amp))
            if mapping == "fSWAP":
                # Need an average orbital distance; approximate from candidates
                if len(D_candidate) == 0:
                    davg = 1.0
                else:
                    davg = sum(D_candidate) / len(D_candidate)
                return 2 * c_swap * davg + c_ent
            if mapping == "native":
                return float(c_native)
            # default conservative
            return c_BK * math.ceil(math.log2(max(2, Nq))) + c_BK0

        mappings = [
            "JW",
            "BK",
            "ancilla" if ancilla_use else None,
            "fSWAP",
            "native",
        ]
        mappings = [m for m in mappings if m is not None]
        # Select mapping if auto
        chosen_mapping = mapping_choice
        if mapping_choice == "auto":
            costs = {m: c_pair_for(m, Nq=N, Lp=L_est) for m in mappings}
            chosen_mapping = min(costs, key=costs.get)

        # Effective per-pair cost
        c_pair = c_pair_for(chosen_mapping, Nq=N, Lp=L_est) * routing_factor

        # Pair counts for budget (conservative as in spec)
        P_pre = M * len(D_candidate)
        P_main = int(self.L_main * math.ceil(alpha_g * M))
        predicted_total_pairs = P_pre + P_main
        predicted_two_qubit_budget = predicted_total_pairs * c_pair

        # Budget from fidelity or explicit cap
        budget_from_fidelity: Optional[float] = None
        if p2 is not None and F_target is not None and p2 > 0 and 0.0 < F_target < 1.0:
            budget_from_fidelity = -math.log(F_target) / p2
        hard_cap = max_two_qubit_budget if max_two_qubit_budget is not None else None

        def within_budget(B: float) -> bool:
            return predicted_two_qubit_budget <= B

        # Decide pruning
        D_sorted = sorted(D_candidate)
        D_pruned = D_sorted[:]
        if self.preflight_mode == "hardware" or hard_cap is not None or budget_from_fidelity is not None:
            # Define active budget
            if hard_cap is not None:
                B = float(hard_cap)
            elif budget_from_fidelity is not None:
                B = budget_from_fidelity
            else:
                B = float("inf")
            # Greedy prune largest distances until within budget
            while len(D_pruned) > 0:
                P_pre_now = M * len(D_pruned)
                predicted_now = (P_pre_now + P_main) * c_pair
                if predicted_now <= B:
                    break
                # remove largest dyadic
                D_pruned.pop(-1)

            if len(D_pruned) == 0:
                # ensure at least nearest-neighbor if budget allows a tiny circuit
                if (P_main + M) * c_pair <= (budget_from_fidelity if budget_from_fidelity is not None else float("inf")):
                    D_pruned = [1]
        else:
            # simulator path: modest prune to 1..min(ceil(log2 M), 4)
            keep = min(max(1, math.ceil(math.log2(M)) if M > 1 else 1), 4)
            D_pruned = D_sorted[:keep]

        return D_pruned, (chosen_mapping if mapping_choice == "auto" else None)
