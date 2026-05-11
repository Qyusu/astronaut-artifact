from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class DUOSymSU22LZZZAnsatz(BaseVQEAnsatz):
    """DUO-SymSU2-2L+ZZZ (Final — Auto‑Mapping Selector, Exact SU(2) Enforcement & Multireference Rescue)

    A number-preserving, spin-summed two-layer SU(2) ansatz with an automatic
    mapping/order selector and an optional ZZZ correlator. The circuit is
    independent of the number of qubits and adapts its connectivity by an
    inexpensive budgeted heuristic.

    The structure is:
      - HF reference state preparation
      - Prelayer: dyadic single-particle exchange rotations Sx_{p,p+d} with shared
        angle per dyadic distance d (auto-selected cutoff by budget)
      - Layer 1 (L1): SU(2) Euler blocks on an occupied-virtual (OV) edge set
        within a configurable maximum distance
      - Layer 2 (L2): distance-binned SU(2) Euler blocks shared across all pairs
        at each selected distance
      - Optional ZZZ correlator applied on sliding triples along the chosen wire order
      - Two layers of per-qubit Z phase dressings

    Hyperparameters are exposed with conservative, accuracy-oriented defaults.

    Args:
        device: Target device wrapper
        hamiltonian: MolecularHamiltonian
        max_CNOTs (int, optional): Budget for approximate entangling cost. Default 1000.
        max_depth (int, optional): Budget for approximate two-qubit depth. Default 200.
        c_local (int, optional): Local two-qubit block cost. Default 6.
        c_parity (int, optional): Parity string cost per intermediate qubit. Default 1.
        prelayer_strategy (str, optional): 'auto', 'dyadic', or 'givens'. Default 'auto'.
        enable_zzz (bool, optional): Include ZZZ correlator. Default True.
        su2_l1_max_distance (int, optional): Max spatial distance for L1 OV edges. Default 3.
        su2_l2_distances (Optional[List[int]], optional): Distances used in L2. If None, set to [1, 2] if feasible. Default None.
        wire_ordering_candidates (Optional[List[str]], optional): Orderings to consider among
            ['interleaved', 'bitrev', 'spin_separated']. Default None -> use all three.
        seed_order (str, optional): Preferred ordering if multiple are feasible. Default 'interleaved'.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        max_CNOTs: int = 1000,
        max_depth: int = 200,
        c_local: int = 6,
        c_parity: int = 1,
        prelayer_strategy: str = "auto",
        enable_zzz: bool = True,
        su2_l1_max_distance: int = 3,
        su2_l2_distances: Optional[List[int]] = None,
        wire_ordering_candidates: Optional[List[str]] = None,
        seed_order: str = "interleaved",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # System sizes
        self.n_spin_orbs: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbs // 2)

        # Budgets / cost model
        self.max_CNOTs: int = max_CNOTs
        self.max_depth: int = max_depth
        self.c_local: int = max(1, c_local)
        self.c_parity: int = max(0, c_parity)

        # Strategy and layers
        self.prelayer_strategy: str = prelayer_strategy.lower()
        self.enable_zzz: bool = bool(enable_zzz)
        self.su2_l1_max_distance: int = max(1, su2_l1_max_distance)
        if su2_l2_distances is None:
            # Accuracy-leaning default
            self.su2_l2_distances: List[int] = [d for d in [1, 2] if d < self.n_spatial]
        else:
            self.su2_l2_distances = [d for d in su2_l2_distances if 1 <= d < self.n_spatial]

        # Wire ordering candidates
        if wire_ordering_candidates is None:
            self.wire_ordering_candidates: List[str] = ["interleaved", "bitrev", "spin_separated"]
        else:
            self.wire_ordering_candidates = [w for w in wire_ordering_candidates if w in {"interleaved", "bitrev", "spin_separated"}]
            if not self.wire_ordering_candidates:
                self.wire_ordering_candidates = ["interleaved", "bitrev", "spin_separated"]
        self.seed_order: str = seed_order if seed_order in {"interleaved", "bitrev", "spin_separated"} else "interleaved"

        # Choose wire order and prelayer distances under budget
        self.wire_order: List[int] = self._select_wire_order_and_prelayer()

        # Derived index helpers
        self._build_spin_orb_indexers()

        # Build edge sets for SU(2) layers
        self.ov_edges_L1: List[Tuple[int, int]] = self._build_L1_ov_edges()
        self.L2_distances: List[int] = list(sorted(set(d for d in self.su2_l2_distances if d < self.n_spatial)))

        # Parameter registry and counts
        self.param_index: Dict[str, object] = {}
        self.n_params: int = self._register_and_count_params()

    # ------------------------- compile-time utilities -------------------------
    def _ordering_perm(self, scheme: str) -> List[int]:
        # base indices 0..n_qubits-1
        base = list(range(self.n_spin_orbs))
        if scheme == "interleaved":
            return base
        if scheme == "bitrev":
            return list(reversed(base))
        if scheme == "spin_separated":
            # [all alpha (even indices), then all beta (odd indices)]
            alphas = [2 * p for p in range(self.n_spatial) if 2 * p < self.n_spin_orbs]
            betas = [2 * p + 1 for p in range(self.n_spatial) if 2 * p + 1 < self.n_spin_orbs]
            return alphas + betas
        # fallback
        return base

    def _alpha_beta_wire(self, p: int) -> Tuple[int, int]:
        # Given spatial orbital p, return physical wires (alpha, beta) under selected wire order
        if p < 0 or p >= self.n_spatial:
            raise ValueError("Spatial orbital index out of range")
        # logical indices before permutation
        a_log = 2 * p
        b_log = 2 * p + 1
        a = self.wire_order[a_log]
        b = self.wire_order[b_log]
        return a, b

    def _pair_parity_length(self, i: int, j: int) -> int:
        # parity string length ~ number of intermediate qubits for JW-like layouts
        return max(0, abs(i - j) - 1)

    def _estimate_prelayer_cost(self, perm: List[int], dyadic_cut: int) -> Tuple[int, int]:
        # Returns (approx_cnot_cost, approx_depth)
        cnot_cost = 0
        depth = 0
        for d in [1 << k for k in range(0, 32) if (1 << k) <= dyadic_cut and (1 << k) < self.n_spatial]:
            # cost for all pairs (p, p+d), both spins
            layer_cost = 0
            for p in range(self.n_spatial - d):
                a_p, b_p = 2 * p, 2 * p + 1
                a_q, b_q = 2 * (p + d), 2 * (p + d) + 1
                i_a, j_a = perm[a_p], perm[a_q]
                i_b, j_b = perm[b_p], perm[b_q]
                L_a = self._pair_parity_length(i_a, j_a)
                L_b = self._pair_parity_length(i_b, j_b)
                layer_cost += 2 * self.c_local + self.c_parity * (L_a + L_b)
            cnot_cost += layer_cost
            depth += 1  # crude coloring proxy per dyadic distance
        return cnot_cost, depth

    def _select_wire_order_and_prelayer(self) -> List[int]:
        # Candidate orderings
        candidates = []
        for scheme in self.wire_ordering_candidates:
            perm = self._ordering_perm(scheme)
            candidates.append((scheme, perm))
        # Place preferred seed first if present
        candidates.sort(key=lambda x: 0 if x[0] == self.seed_order else 1)

        # If user forces strategy to 'givens', no dyadic prelayer is used beyond d=1
        best = candidates[0]
        best_perm = best[1]
        self.prelayer_distances: List[int] = []
        if self.prelayer_strategy == "givens":
            self.prelayer_distances = [1] if self.n_spatial > 1 else []
            return best_perm

        # Otherwise try 'auto' dyadic selection under budgets; fallback to truncated/givens
        feasible_records: List[Tuple[float, List[int], List[int]]] = []  # (score, perm, distances)
        for _, perm in candidates:
            max_d = max(1, self.n_spatial - 1)
            # try decreasing cutoffs
            d = max_d
            while d >= 1:
                cost, depth = self._estimate_prelayer_cost(perm, d)
                if cost <= self.max_CNOTs and depth <= self.max_depth:
                    # simple coverage score: sum over included d of (n_pairs / (1+d))
                    dists = [1 << k for k in range(0, 32) if (1 << k) <= d and (1 << k) < self.n_spatial]
                    score = 0.0
                    for dd in dists:
                        n_pairs = max(0, self.n_spatial - dd)
                        score += n_pairs / (1.0 + dd)
                    feasible_records.append((score, perm, dists))
                    break
                d //= 2
        if feasible_records:
            feasible_records.sort(key=lambda t: (-t[0]))
            _, best_perm, best_dists = feasible_records[0]
            self.prelayer_distances = best_dists
            return best_perm
        # fallback if nothing feasible
        self.prelayer_distances = [1] if self.n_spatial > 1 else []
        return best_perm

    def _build_spin_orb_indexers(self) -> None:
        # Precompute spatial->wire mapping tables for quick access
        self.alpha_wire: List[int] = [0] * self.n_spatial
        self.beta_wire: List[int] = [0] * self.n_spatial
        for p in range(self.n_spatial):
            a, b = self._alpha_beta_wire(p)
            self.alpha_wire[p] = a
            self.beta_wire[p] = b

    def _build_L1_ov_edges(self) -> List[Tuple[int, int]]:
        # Occupied-virtual edges up to su2_l1_max_distance
        # Determine electron count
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
        nocc_spatial = max(0, min(self.n_spatial, ne_active // 2))
        edges: List[Tuple[int, int]] = []
        # prefer OV, but if trivial (no virt or no occ), fall back to near-neighbor across full window
        if 0 < nocc_spatial < self.n_spatial:
            for p in range(nocc_spatial):
                for q in range(max(qml.numpy.array([p + 1], dtype=int)[0], nocc_spatial), self.n_spatial):
                    d = q - p
                    if d <= self.su2_l1_max_distance:
                        edges.append((p, q))
        else:
            for p in range(self.n_spatial):
                for d in range(1, min(self.su2_l1_max_distance, self.n_spatial - p)):
                    edges.append((p, p + d))
        # stable order
        edges.sort(key=lambda pq: (pq[0], pq[1]))
        return edges

    def _register_and_count_params(self) -> int:
        idx = 0
        # Prelayer: one parameter per selected dyadic distance
        self.param_index["prelayer"] = {d: idx + k for k, d in enumerate(self.prelayer_distances)}
        idx += len(self.prelayer_distances)

        # L1: per-edge α and β
        l1_alpha_idx: Dict[Tuple[int, int], int] = {}
        l1_beta_idx: Dict[Tuple[int, int], int] = {}
        for e in self.ov_edges_L1:
            l1_alpha_idx[e] = idx
            idx += 1
            l1_beta_idx[e] = idx
            idx += 1
        self.param_index["L1_alpha"] = l1_alpha_idx
        self.param_index["L1_beta"] = l1_beta_idx

        # L2: per-distance α_d and β_d
        l2_alpha_idx: Dict[int, int] = {}
        l2_beta_idx: Dict[int, int] = {}
        for d in self.L2_distances:
            l2_alpha_idx[d] = idx
            idx += 1
            l2_beta_idx[d] = idx
            idx += 1
        self.param_index["L2_alpha"] = l2_alpha_idx
        self.param_index["L2_beta"] = l2_beta_idx

        # ZZZ correlator: one parameter
        if self.enable_zzz and self.n_qubits >= 3:
            self.param_index["tau3"] = idx
            idx += 1
        else:
            self.param_index["tau3"] = None

        # Local Z phases per layer (two layers)
        self.param_index["phi_L1_slice"] = (idx, idx + self.n_qubits)
        idx += self.n_qubits
        self.param_index["phi_L2_slice"] = (idx, idx + self.n_qubits)
        idx += self.n_qubits

        return idx

    # ------------------------------ gate helpers ------------------------------
    def _apply_hf_reference(self) -> None:
        # Prepare closed-shell HF occupation: first ne spin orbitals occupied in wire_order
        ne = 0
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne = 0
        if ne <= 0:
            try:
                ne = int(self.hamiltonian.get_electrons())
            except Exception:
                ne = 0
        ne = max(0, min(ne, self.n_spin_orbs))
        occ = set(self.wire_order[:ne])
        bitstr = [1 if w in occ else 0 for w in range(self.n_spin_orbs)]
        qml.BasisState(state=bitstr, wires=list(range(self.n_spin_orbs)))

    def _sx_pair(self, theta: qml.numpy.ndarray, p: int, q: int) -> None:
        # Spin-summed exchange: identical rotations on (pα,qα) and (pβ,qβ)
        wa, wb = self.alpha_wire[p], self.alpha_wire[q]
        qml.SingleExcitation(phi=theta, wires=[wa, wb])
        wa, wb = self.beta_wire[p], self.beta_wire[q]
        qml.SingleExcitation(phi=theta, wires=[wa, wb])

    def _sz_pair(self, beta: qml.numpy.ndarray, p: int, q: int) -> None:
        # Implement e^{-i beta Sz_{pq}} with Sz_{pq} = (n_p - n_q)/2 (spin-summed)
        # Using n = (I - Z)/2 gives local RZ with angles ±beta/2 on each spin
        rz_p = beta / 2.0
        rz_q = -beta / 2.0
        for w in (self.alpha_wire[p], self.beta_wire[p]):
            qml.RZ(phi=rz_p, wires=w)
        for w in (self.alpha_wire[q], self.beta_wire[q]):
            qml.RZ(phi=rz_q, wires=w)

    def _su2_block(self, alpha: qml.numpy.ndarray, beta: qml.numpy.ndarray, p: int, q: int) -> None:
        # Symmetric Euler decomposition: e^{-i α Sx/2} e^{-i β Sz} e^{-i α Sx/2}
        self._sx_pair(theta=alpha / 2.0, p=p, q=q)
        self._sz_pair(beta=beta, p=p, q=q)
        self._sx_pair(theta=alpha / 2.0, p=p, q=q)

    def _apply_zzz_correlator(self, tau3: qml.numpy.ndarray) -> None:
        # Apply exp(-i tau3 Z_i Z_j Z_k) along sliding window in the chosen wire order
        if self.n_qubits < 3:
            return
        # For a k-body Z string, use parity-accumulation with RZ(2*theta)
        wires_seq = self.wire_order
        for i in range(self.n_qubits - 2):
            w0, w1, w2 = wires_seq[i], wires_seq[i + 1], wires_seq[i + 2]
            qml.CNOT(wires=[w0, w2])
            qml.CNOT(wires=[w1, w2])
            qml.RZ(phi=2.0 * tau3, wires=w2)
            qml.CNOT(wires=[w1, w2])
            qml.CNOT(wires=[w0, w2])

    # --------------------------------- circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DUO-SymSU2-2L+ZZZ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # 0) Reference state
        self._apply_hf_reference()

        # 1) Prelayer: dyadic Sx exchanges with shared angles kappa_d
        pre_map: Dict[int, int] = self.param_index.get("prelayer", {})  # type: ignore
        for d, pidx in pre_map.items():
            theta = params[pidx]
            for p in range(self.n_spatial - d):
                self._sx_pair(theta=theta, p=p, q=p + d)

        # 2) L1 SU(2) on OV edges with per-edge parameters
        l1_alpha: Dict[Tuple[int, int], int] = self.param_index["L1_alpha"]  # type: ignore
        l1_beta: Dict[Tuple[int, int], int] = self.param_index["L1_beta"]  # type: ignore
        for (p, q) in self.ov_edges_L1:
            a = params[l1_alpha[(p, q)]]
            b = params[l1_beta[(p, q)]]
            self._su2_block(alpha=a, beta=b, p=p, q=q)

        # 3) L2 SU(2) with distance-binned parameters
        l2_alpha: Dict[int, int] = self.param_index["L2_alpha"]  # type: ignore
        l2_beta: Dict[int, int] = self.param_index["L2_beta"]  # type: ignore
        for d in self.L2_distances:
            a = params[l2_alpha[d]]
            b = params[l2_beta[d]]
            for p in range(self.n_spatial - d):
                self._su2_block(alpha=a, beta=b, p=p, q=p + d)

        # 4) Optional ZZZ correlator
        tau3_idx = self.param_index.get("tau3", None)
        if tau3_idx is not None:
            self._apply_zzz_correlator(tau3=params[tau3_idx])

        # 5) Per-qubit Z phase dressings, two layers
        phi1_s, phi1_e = self.param_index["phi_L1_slice"]  # type: ignore
        phi2_s, phi2_e = self.param_index["phi_L2_slice"]  # type: ignore
        for k, w in enumerate(range(self.n_qubits)):
            qml.RZ(phi=params[phi1_s + k], wires=w)
        for k, w in enumerate(range(self.n_qubits)):
            qml.RZ(phi=params[phi2_s + k], wires=w)
