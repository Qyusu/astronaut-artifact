from typing import Dict, List, Optional, Tuple, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class QMVFAnsatz(BaseVQEAnsatz):
    """Quasi-Matchgate Variational Fermionization (QMVF).

    Layer structure per depth layer ℓ:
      1) Gaussian block G(Θ, Φ): particle-conserving exchanges within spin sectors via
         qml.SingleExcitation on selected occupied–virtual pairs, followed by per-qubit RZ phases.
      2) Non-Gaussian kicker block K(Κ): sparse PauliRot("ZX") entanglers across selected pairs.

    Edge selection is automatic from a distance-based heuristic that emulates Fock off-diagonal
    magnitude, ensuring O(N)–O(N log N) edges per layer by default.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        L (int, optional): Number of layers. Defaults to 2.
        gaussian_budget_factor (float, optional): Target number of Gaussian (XY) edges per spin sector
            per layer as floor(gaussian_budget_factor * N_spin). Defaults to 2.0 (≈2N per spin).
        tau_g (float, optional): Relative threshold [0,1] to prune weak Gaussian edges by weight
            before selecting top-k. Defaults to 0.0.
        kicker_count (Optional[int], optional): Number of ZX kickers per layer. If None, set to
            max(1, n_qubits // 2) when n_qubits >= 2, else 0. Defaults to None.
        tie_phi_mode (str, optional): Tying of RZ phases: {'none','by-spin'}. 'none' gives per-qubit
            phases; 'by-spin' uses one shared phase for alpha wires and one for beta wires.
            Defaults to 'none'.
        spin_order (str, optional): Spin-wire ordering: {'interleaved','block'}. Defaults to 'interleaved'.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        gaussian_budget_factor: float = 2.0,
        tau_g: float = 0.0,
        kicker_count: Optional[int] = None,
        tie_phi_mode: str = "none",
        spin_order: str = "interleaved",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L = max(1, int(L))
        self.gaussian_budget_factor = max(0.0, float(gaussian_budget_factor))
        self.tau_g = max(0.0, min(1.0, float(tau_g)))
        self.tie_phi_mode = tie_phi_mode if tie_phi_mode in {"none", "by-spin"} else "none"
        self.spin_order = spin_order if spin_order in {"interleaved", "block"} else "interleaved"

        # Electron counts and spin partition (closed-shell default if only total electrons available)
        ne_active = self._safe_int(self.hamiltonian.get_active_electrons())
        ne_total = self._safe_int(self.hamiltonian.get_electrons())
        ne = ne_active if ne_active > 0 else ne_total
        self.n_alpha = math.ceil(ne / 2)
        self.n_beta = math.floor(ne / 2)

        # Spin wire lists and occupancy
        self.alpha_wires, self.beta_wires = self._build_spin_wires(self.n_qubits, self.spin_order)
        self.n_alpha = min(self.n_alpha, len(self.alpha_wires))
        self.n_beta = min(self.n_beta, len(self.beta_wires))
        self.occ_alpha = self.alpha_wires[: self.n_alpha]
        self.virt_alpha = self.alpha_wires[self.n_alpha :]
        self.occ_beta = self.beta_wires[: self.n_beta]
        self.virt_beta = self.beta_wires[self.n_beta :]

        # Kicker budget
        if kicker_count is None:
            self.kicker_count = max(1, self.n_qubits // 2) if self.n_qubits >= 2 else 0
        else:
            self.kicker_count = max(0, int(kicker_count))

        # Precompute Gaussian edges (occ-virt within each spin) by score and pruning
        self.gaussian_edges: List[Tuple[int, int]] = self._build_gaussian_edges()

        # Precompute kicker pairs
        self.kicker_pairs: List[Tuple[int, int]] = self._build_kicker_pairs()

        # Build parameter indexing per layer
        self.gaussian_param_idx_per_layer: List[List[int]] = []
        self.phi_param_idx_per_layer: List[List[int]] = []  # mapping wire -> param index
        self.kicker_param_idx_per_layer: List[List[int]] = []

        param_counter = 0
        for _ in range(self.L):
            # Gaussian params
            g_idx_list: List[int] = []
            for _edge in self.gaussian_edges:
                g_idx_list.append(param_counter)
                param_counter += 1
            self.gaussian_param_idx_per_layer.append(g_idx_list)

            # RZ phase params
            phi_idx_map: List[int] = [0] * self.n_qubits
            if self.tie_phi_mode == "by-spin":
                if len(self.alpha_wires) > 0:
                    phi_alpha_idx = param_counter
                    param_counter += 1
                    for w in self.alpha_wires:
                        phi_idx_map[w] = phi_alpha_idx
                if len(self.beta_wires) > 0:
                    phi_beta_idx = param_counter
                    param_counter += 1
                    for w in self.beta_wires:
                        phi_idx_map[w] = phi_beta_idx
            else:
                for w in range(self.n_qubits):
                    phi_idx_map[w] = param_counter
                    param_counter += 1
            self.phi_param_idx_per_layer.append(phi_idx_map)

            # Kicker params
            k_idx_list: List[int] = []
            for _pair in self.kicker_pairs:
                k_idx_list.append(param_counter)
                param_counter += 1
            self.kicker_param_idx_per_layer.append(k_idx_list)

        self.n_params = param_counter

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the QMVF ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare Hartree–Fock reference state in JW mapping
        for w in self.occ_alpha:
            qml.PauliX(wires=w)
        for w in self.occ_beta:
            qml.PauliX(wires=w)

        # Apply layers
        for layer in range(self.L):
            # Gaussian exchanges (particle-conserving) within spin sectors
            g_indices = self.gaussian_param_idx_per_layer[layer]
            for (edge, idx) in zip(self.gaussian_edges, g_indices):
                i, j = edge
                qml.SingleExcitation(phi=params[idx], wires=[i, j])

            # Local Z phases
            phi_idx_map = self.phi_param_idx_per_layer[layer]
            for w in range(self.n_qubits):
                qml.RZ(phi=params[phi_idx_map[w]], wires=w)

            # Non-Gaussian kickers: PauliRot("ZX") = exp(-i theta/2 Z⊗X). To implement exp(i κ Z X), set theta = -2κ
            k_indices = self.kicker_param_idx_per_layer[layer]
            for (pair, idx) in zip(self.kicker_pairs, k_indices):
                i, j = pair
                qml.PauliRot(theta=-2.0 * params[idx], pauli_word="ZX", wires=[i, j])

    # ---------------------- Helpers ----------------------
    @staticmethod
    def _safe_int(x: Optional[int]) -> int:
        try:
            return int(x) if x is not None else 0
        except Exception:
            return 0

    @staticmethod
    def _build_spin_wires(n_qubits: int, spin_order: str) -> Tuple[List[int], List[int]]:
        if spin_order == "block":
            half = n_qubits // 2
            alpha = list(range(0, half))
            beta = list(range(half, n_qubits))
        else:  # interleaved: even -> alpha, odd -> beta
            alpha = [w for w in range(n_qubits) if w % 2 == 0]
            beta = [w for w in range(n_qubits) if w % 2 == 1]
        return alpha, beta

    @staticmethod
    def _dist_weight(i: int, j: int) -> float:
        return 1.0 / (1.0 + float(abs(i - j)))

    def _build_gaussian_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        # Alpha occ-virt pairs
        edges += self._select_top_pairs(self.occ_alpha, self.virt_alpha, budget_factor=self.gaussian_budget_factor)
        # Beta occ-virt pairs
        edges += self._select_top_pairs(self.occ_beta, self.virt_beta, budget_factor=self.gaussian_budget_factor)
        # Deduplicate and keep stable order by score (recompute combined list with scores)
        seen = set()
        unique_edges: List[Tuple[int, int]] = []
        for (i, j) in edges:
            key = (min(i, j), max(i, j))
            if key not in seen:
                seen.add(key)
                unique_edges.append((i, j))
        return unique_edges

    def _select_top_pairs(self, A: List[int], B: List[int], budget_factor: float) -> List[Tuple[int, int]]:
        pairs: List[Tuple[float, Tuple[int, int]]] = []
        if len(A) == 0 or len(B) == 0:
            return []
        for i in A:
            for j in B:
                w = self._dist_weight(i, j)
                pairs.append((w, (i, j)))
        if len(pairs) == 0:
            return []
        # Prune by relative threshold tau_g
        maxw = max(w for w, _ in pairs)
        thr = self.tau_g * maxw
        pairs = [(w, e) for (w, e) in pairs if w >= thr]
        # Budget: ~factor * N_spin
        N_spin = len(A) + len(B)
        budget = int(math.floor(budget_factor * max(len(A), len(B))))
        budget = max(0, min(budget, len(pairs)))
        pairs.sort(key=lambda t: t[0], reverse=True)
        selected = [e for _, e in pairs[:budget]]
        return selected

    def _build_kicker_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[float, Tuple[int, int]]] = []
        if self.n_qubits < 2 or self.kicker_count <= 0:
            return []
        occ_set = set(self.occ_alpha + self.occ_beta)
        virt_set = set(w for w in range(self.n_qubits) if w not in occ_set)
        for i in range(self.n_qubits):
            for j in range(self.n_qubits):
                if i == j:
                    continue
                base = self._dist_weight(i, j)
                boost = 1.5 if (i in occ_set and j in virt_set) else 1.0
                w = base * boost
                pairs.append((w, (i, j)))
        pairs.sort(key=lambda t: t[0], reverse=True)
        # Greedy selection avoiding duplicates; keep top kicker_count
        selected: List[Tuple[int, int]] = []
        used = set()
        for _, e in pairs:
            if len(selected) >= self.kicker_count:
                break
            if e not in used:
                selected.append(e)
                used.add(e)
        return selected
