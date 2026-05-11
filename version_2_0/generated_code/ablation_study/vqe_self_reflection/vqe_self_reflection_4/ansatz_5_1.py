from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class AsymmetricSandwichCASTreeGaussianV2(BaseVQEAnsatz):
    """Asymmetric-Sandwich CAS with Tree-Gaussian Backbone, Fully-Untied L1,
    Brickwork d=1–3, Stirred Diagonals, and Compact Pair-Hopping (Refined v2).

    Fixed-topology, size-adaptive ansatz implementing the block order:
    U = U_bridges · (∏_ell U_sand^{(ell)}) · U_PD^stir · U_pair · U_J^stir · U_BW(d=1..3)
        · U_L1_full · U_G^tree · U_ref, acting on an HF reference state.

    The ansatz is independent of the number of qubits; it configures edge sets and
    parameters based on the system size. Seed angles for non-commuting components are
    added as constant offsets to parameters to realize identity-anchored initialization
    while keeping all trainable angles optimizable.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)

        d_max (int, optional): per-orbital degree cap for CAS edge set E_CAS. Default: 3
        include_d2 (bool, optional): include distance-2 brickwork pass. Default: True
        include_d3 (bool, optional): include distance-3 brickwork pass. Default: True
        bins (int, optional): number of parameter-tying bins for sandwich/PD (2 or 3). Default: 2
        L_extra (int, optional): extra sandwich layers beyond L1 (ℓ = 2..L). Default: 1
        K_ref (int, optional): number of small reference-seed single excitations. Default: 2
        K_pair (Optional[int], optional): number of compact pair-hopping double excitations. If None, chosen automatically. Default: None
        include_bridges (bool, optional): include optional long-range bridge Givens layer. Default: False
        stir_scale (float, optional): global scale for stirred-conjugation seeds ε, ε'. Default: 1.0
        entanglement_budget_scale (float, optional): scale for per-layer seed EB relative to m*0.06. Default: 1.0

    Example:
        ansatz = AsymmetricSandwichCASTreeGaussianV2(device, hamiltonian)
        params = qml.numpy.zeros(ansatz.n_params)
        # used by the hosting VQE framework
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        d_max: int = 3,
        include_d2: bool = True,
        include_d3: bool = True,
        bins: int = 2,
        L_extra: int = 1,
        K_ref: int = 2,
        K_pair: Optional[int] = None,
        include_bridges: bool = False,
        stir_scale: float = 1.0,
        entanglement_budget_scale: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use only allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()
        try:
            m_active = self.hamiltonian.get_active_spin_orbitals()
            if not isinstance(m_active, int) or m_active <= 0:
                m_active = self.n_qubits
        except Exception:
            m_active = self.n_qubits

        # Hyperparameters (sanitized)
        self.d_max: int = max(1, min(d_max, max(1, self.n_qubits - 1)))
        self.include_d2: bool = bool(include_d2)
        self.include_d3: bool = bool(include_d3)
        self.bins: int = 3 if bins == 3 else 2
        self.L_extra: int = max(0, int(L_extra))  # number of sandwich layers beyond L1
        self.K_ref: int = max(0, int(K_ref))
        self.include_bridges: bool = bool(include_bridges)
        self.stir_scale: float = float(stir_scale)
        self.entanglement_budget_scale: float = float(entanglement_budget_scale)

        # Reference HF preparation: fill first n_electrons spin orbitals
        self.hf_occ_wires: List[int] = list(range(max(0, min(self.n_electrons, self.n_qubits))))

        # Heuristic energy-scale surrogates for seeds (no direct Hamiltonian energies available)
        # Occupancy ratio-based proxy for Δ_orb and CAS gap
        ratio = self.n_electrons / float(max(1, self.n_qubits))
        delta_orb = max(0.05, min(5.0, 0.5 + abs(0.5 - ratio)))  # [0.05, 5.0]
        delta_cas_est = max(0.05, (self.n_qubits - self.n_electrons) / float(max(1, self.n_electrons)))
        alpha_gap = max(0.0, 0.5 - delta_cas_est)

        # Seed rules
        base_stir = max(0.005, min(0.02, delta_orb / 200.0))
        self.eps_stir: float = self.stir_scale * base_stir
        self.epsp_stir: float = 0.8 * self.eps_stir
        self.chi_T: float = max(0.02, min(0.06, 0.03 * (delta_orb / 0.5)))
        self.chi_T2: float = 0.5 * self.chi_T
        xi_base = max(0.01, min(0.08, 0.03 * (1.0 + alpha_gap)))

        # Entanglement budget per seed-layer
        default_EB = m_active * 0.06
        self.ent_budget = default_EB * self.entanglement_budget_scale

        # Edge/topology construction
        self._build_topology()

        # Reference-seed targets near the HF boundary
        self.ref_excitations: List[Tuple[int, int]] = self._pick_ref_excitations(count=self.K_ref)
        # Scale xi seeds to budget
        if len(self.ref_excitations) > 0:
            s = min(1.0, self.ent_budget / (len(self.ref_excitations) * abs(xi_base) + 1e-12))
        else:
            s = 1.0
        self.xi_seeds: List[float] = [s * xi_base for _ in self.ref_excitations]

        # Tree seeds scaled to budget
        tree_seed_sum = len(self.tree_edges_1) * abs(self.chi_T)
        if tree_seed_sum > 1e-12:
            sf_tree = min(1.0, self.ent_budget / tree_seed_sum)
        else:
            sf_tree = 1.0
        self.chi_T *= sf_tree
        # distance-2 product uses chi_T2 derived from chi_T
        self.chi_T2 = 0.5 * self.chi_T

        # L1 small directed seeds on top-weight edges across the HF boundary
        self.theta1_seeds: List[float] = [0.0 for _ in self.E_CAS]
        cross_idx = [k for k, (p, q) in enumerate(self.E_CAS) if (p < self.n_electrons <= q)]
        top_d = min(3, len(cross_idx))
        seed_mag = 0.015
        if top_d > 0:
            sL = min(1.0, self.ent_budget / (top_d * seed_mag + 1e-12))
            for k in cross_idx[:top_d]:
                self.theta1_seeds[k] = sL * seed_mag
        # lambdas initialized around 0 via params only; no seed offsets for lambda1

        # Stirred layer seed scaling to EB
        eps_sum = len(self.E_CAS) * abs(self.eps_stir)
        if eps_sum > 1e-12:
            sf_eps = min(1.0, self.ent_budget / eps_sum)
        else:
            sf_eps = 1.0
        self.eps_stir *= sf_eps
        self.epsp_stir = 0.8 * self.eps_stir

        # Pair-hopping compact double excitations (auto K_pair if None)
        self.occ_pairs, self.virt_pairs = self._compact_pairs()
        auto_K_pair = min(len(self.occ_pairs), len(self.virt_pairs), 3)
        self.K_pair: int = auto_K_pair if K_pair is None else max(0, min(int(K_pair), auto_K_pair))
        self.pair_list: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
            (self.occ_pairs[i], self.virt_pairs[i]) for i in range(self.K_pair)
        ]

        # Optional bridges
        self.bridges_edges: List[Tuple[int, int]] = self._bridge_edges() if self.include_bridges else []

        # Parameter indexing
        self._build_param_indexing()

    # ---------------------------
    # Topology helpers
    # ---------------------------
    def _build_topology(self) -> None:
        n = self.n_qubits
        # Tree backbone: chain (i, i+1); optional distance-2 as separate product
        self.tree_edges_1: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, n - 1)]
        self.tree_edges_2: List[Tuple[int, int]] = [(i, i + 2) for i in range(0, n - 2)]

        # CAS edges with degree cap d_max using nearest-neighbor priority
        edges: List[Tuple[int, int]] = []
        for p in range(n):
            cnt = 0
            for dq in range(1, n - p):
                q = p + dq
                edges.append((p, q))
                cnt += 1
                if cnt >= self.d_max:
                    break
        # Deduplicate (already unique by construction)
        self.E_CAS: List[Tuple[int, int]] = edges

        # Weights for binning based on distance (shorter is higher)
        weights = [1.0 / float((q - p)) for (p, q) in self.E_CAS]
        # Bin assignment: 2 or 3 bins via percentile cuts on weights
        if self.bins == 3 and len(weights) >= 3:
            w_sorted = sorted(weights)
            t1 = w_sorted[len(w_sorted) // 3]
            t2 = w_sorted[(2 * len(w_sorted)) // 3]
            def assign(w: float) -> int:
                if w <= t1:
                    return 0
                elif w <= t2:
                    return 1
                else:
                    return 2
        else:
            # 2 bins by median
            t = sorted(weights)[len(weights) // 2] if len(weights) > 0 else 0.0
            def assign(w: float) -> int:
                return 0 if w <= t else 1
        self.edge_bin: List[int] = [assign(w) for w in weights]

        # Brickwork sets
        self.bw1_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, n - 1, 2)]
        self.bw1_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, n - 1, 2)]
        self.bw2: List[Tuple[int, int]] = [(i, i + 2) for i in range(0, n - 2)] if self.include_d2 else []
        self.bw3: List[Tuple[int, int]] = [(i, i + 3) for i in range(0, n - 3)] if self.include_d3 else []

    def _pick_ref_excitations(self, count: int) -> List[Tuple[int, int]]:
        if count <= 0 or self.n_electrons <= 0 or self.n_electrons >= self.n_qubits:
            return []
        occ_candidates = list(range(max(0, self.n_electrons - min(2, self.n_electrons)), self.n_electrons))
        virt_candidates = list(range(self.n_electrons, min(self.n_qubits, self.n_electrons + 2)))
        pairs: List[Tuple[int, int]] = []
        for i in occ_candidates:
            for a in virt_candidates:
                if i < a:
                    pairs.append((i, a))
        return pairs[:count]

    def _compact_pairs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Pair consecutive wires into (2k,2k+1)
        pairs = [(2 * k, 2 * k + 1) for k in range(self.n_qubits // 2) if 2 * k + 1 < self.n_qubits]
        occ_pairs = [pr for pr in pairs if pr[1] < self.n_electrons]
        virt_pairs = [pr for pr in pairs if pr[0] >= self.n_electrons]
        return occ_pairs, virt_pairs

    def _bridge_edges(self) -> List[Tuple[int, int]]:
        # Bridge first half to second half (if sizes permit)
        n = self.n_qubits
        half = n // 2
        edges: List[Tuple[int, int]] = []
        for i in range(half):
            j = i + half
            if j < n:
                edges.append((i, j))
        return edges

    # ---------------------------
    # Parameter indexing builder
    # ---------------------------
    def _build_param_indexing(self) -> None:
        # Layout:
        # [theta1 over E_CAS] [lambda1 over E_CAS]
        # [bw theta_d=1] [bw theta_d=2?] [bw theta_d=3?]
        # [kappa over K_pair]
        # [eta over bins]
        # For each extra sandwich layer ℓ: [thetaA_bin...] [lambda_bin...] [thetaB_bin...]
        # [phi_bridges?]
        idx = 0
        E = len(self.E_CAS)
        self.idx_theta1: List[int] = list(range(idx, idx + E))
        idx += E
        self.idx_lambda1: List[int] = list(range(idx, idx + E))
        idx += E

        # Brickwork shared parameters
        self.idx_bw: Dict[str, Optional[int]] = {"d1": None, "d2": None, "d3": None}
        self.idx_bw["d1"] = idx
        idx += 1
        if self.include_d2:
            self.idx_bw["d2"] = idx
            idx += 1
        if self.include_d3:
            self.idx_bw["d3"] = idx
            idx += 1

        # Pair hopping
        self.idx_kappa: List[int] = list(range(idx, idx + len(self.pair_list)))
        idx += len(self.pair_list)

        # Stirred PD bin couplings
        self.idx_eta: List[int] = list(range(idx, idx + self.bins))
        idx += self.bins

        # Sandwich layers
        self.idx_sand: List[Dict[str, List[int]]]= []
        for _ in range(self.L_extra):
            idx_map = {
                "thetaA": list(range(idx, idx + self.bins)),
                "lambda": list(range(idx + self.bins, idx + 2 * self.bins)),
                "thetaB": list(range(idx + 2 * self.bins, idx + 3 * self.bins)),
            }
            idx += 3 * self.bins
            self.idx_sand.append(idx_map)

        # Bridges
        self.idx_bridges: Optional[int] = None
        if self.include_bridges and len(self.bridges_edges) > 0:
            self.idx_bridges = idx
            idx += 1

        self.n_params = idx  # total trainable parameters

    # ---------------------------
    # Utility: apply fermionic single excitation over (p,q) with parity chain
    # ---------------------------
    @staticmethod
    def _apply_FSE(angle: float, p: int, q: int) -> None:
        a, b = (p, q) if p <= q else (q, p)
        qml.FermionicSingleExcitation(weight=angle, wires=list(range(a, b + 1)))

    # ---------------------------
    # Circuit definition
    # ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit using the provided trainable parameters.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Prepare HF reference by flipping first n_electrons wires
        for w in self.hf_occ_wires:
            qml.PauliX(wires=w)

        # U_ref: small non-commuting seeds (constant offsets)
        for (i, a), xi in zip(self.ref_excitations, self.xi_seeds):
            self._apply_FSE(angle=xi, p=i, q=a)

        # U_G^tree: spanning-like Givens with capped seed strengths
        for (p, q) in self.tree_edges_1:
            self._apply_FSE(angle=self.chi_T, p=p, q=q)
        for (p, q) in self.tree_edges_2:
            self._apply_FSE(angle=self.chi_T2, p=p, q=q)

        # U_L1_full: fully untied per-edge G (theta1 + seed) and ZZ-Jastrow (lambda1)
        for k, (p, q) in enumerate(self.E_CAS):
            theta = params[self.idx_theta1[k]] + self.theta1_seeds[k]
            self._apply_FSE(angle=theta, p=p, q=q)
        for k, (p, q) in enumerate(self.E_CAS):
            lam = params[self.idx_lambda1[k]]
            qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[p, q])

        # U_BW(d=1..3): brickwork layers with shared angles per distance
        th_d1 = params[self.idx_bw["d1"]] if self.idx_bw["d1"] is not None else None
        if th_d1 is not None:
            for (p, q) in self.bw1_even:
                self._apply_FSE(angle=th_d1, p=p, q=q)
            for (p, q) in self.bw1_odd:
                self._apply_FSE(angle=th_d1, p=p, q=q)
        if self.idx_bw["d2"] is not None:
            th_d2 = params[self.idx_bw["d2"]]
            for (p, q) in self.bw2:
                self._apply_FSE(angle=th_d2, p=p, q=q)
        if self.idx_bw["d3"] is not None:
            th_d3 = params[self.idx_bw["d3"]]
            for (p, q) in self.bw3:
                self._apply_FSE(angle=th_d3, p=p, q=q)

        # U_J^stir: for each CAS edge, conjugate ZZ by small FSE stir using lambda1
        if abs(self.eps_stir) > 0.0:
            for k, (p, q) in enumerate(self.E_CAS):
                self._apply_FSE(angle=+self.eps_stir, p=p, q=q)
                lam = params[self.idx_lambda1[k]]
                qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[p, q])
                self._apply_FSE(angle=-self.eps_stir, p=p, q=q)

        # U_pair: compact pair-hopping via FermionicDoubleExcitation with trainable kappa
        for j, ((i0, i1), (a0, a1)) in enumerate(self.pair_list):
            kappa = params[self.idx_kappa[j]]
            qml.FermionicDoubleExcitation(weight=kappa, wires1=[i1, i0], wires2=[a0, a1])

        # U_PD^stir: bin-wise ZZ couplings conjugated by small Givens
        if abs(self.epsp_stir) > 0.0:
            for b in range(self.bins):
                eta_b = params[self.idx_eta[b]]
                for (p, q), bin_id in zip(self.E_CAS, self.edge_bin):
                    if bin_id != b:
                        continue
                    self._apply_FSE(angle=+self.epsp_stir, p=p, q=q)
                    qml.PauliRot(theta=eta_b, pauli_word="ZZ", wires=[p, q])
                    self._apply_FSE(angle=-self.epsp_stir, p=p, q=q)

        # Sandwich layers U_sand^{(ell)} with asymmetric A/B Givens and ZZ per bin
        for ell in range(self.L_extra):
            idx_map = self.idx_sand[ell]
            for b in range(self.bins):
                thA = params[idx_map["thetaA"][b]]
                lam = params[idx_map["lambda"][b]]
                thB = params[idx_map["thetaB"][b]]
                for (p, q), bin_id in zip(self.E_CAS, self.edge_bin):
                    if bin_id != b:
                        continue
                    self._apply_FSE(angle=thA, p=p, q=q)
                    qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[p, q])
                    self._apply_FSE(angle=thB, p=p, q=q)

        # Optional bridges with shared angle
        if self.idx_bridges is not None:
            phi_br = params[self.idx_bridges]
            for (p, q) in self.bridges_edges:
                self._apply_FSE(angle=phi_br, p=p, q=q)
