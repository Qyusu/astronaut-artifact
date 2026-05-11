from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Dict, Optional


class SplitPairDelocSU2(BaseVQEAnsatz):
    """SPLIT-PairDeloc SU(2) ansatz (practical compilation baseline).

    This ansatz follows the design described in the idea, using a JW ordering
    with spatial-orbital grouping (pα, pβ) mapped to wires (2p, 2p+1).

    Hyperparameters are set to conservative, reproducible defaults and the
    structure is independent of the number of qubits.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        distances (Optional[List[int]]): candidate inter-orbital distances D. Default [1, 2, 4]
        depth_budget (int): conservative two-qubit depth budget per delocalizer layer. Default 36
        per_pair_cnots (int): conservative CNOT cost per P_{pq} exponential. Default 6
        l_phi (int): number of terminal on-site phase layers. Default 1
        k_add (Optional[int]): number of add-on microblocks. If None, set to min(M//2, 8)
        use_addon_su2 (bool): if True, use SU(2) sandwich for add-ons (guaranteed fallback).
            If False, use conjugation form P-ΔN-P^†. Default True
        use_zz_correction (bool): include ZZ stitching layer with ζ_d. Default True
        optimistic_mode (bool): toggles optimistic reporting elsewhere; circuit unchanged here. Default False

    Notes:
        - Only allowed MolecularHamiltonian getters are used.
        - No measurements are performed inside this circuit.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        distances: Optional[List[int]] = None,
        depth_budget: int = 36,
        per_pair_cnots: int = 6,
        l_phi: int = 1,
        k_add: Optional[int] = None,
        use_addon_su2: bool = True,
        use_zz_correction: bool = True,
        optimistic_mode: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed getters
        n_qubits_min = self.hamiltonian.get_n_qubits()
        n_spin_orb_active = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb_active is None or n_spin_orb_active <= 0:
            n_spin_orb_active = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb_active <= 0:
            # Final fallback to required n_qubits
            n_spin_orb_active = n_qubits_min
        # Do not exceed device-required qubit count
        self.n_qubits = min(n_qubits_min, n_spin_orb_active)
        # Enforce even number for spin-orbital pairing
        if self.n_qubits % 2 == 1:
            self.n_qubits -= 1
        self.M_spatial = max(0, self.n_qubits // 2)

        # Electrons for HF init
        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        if ne_act is None:
            ne_act = 0
        self.n_electrons = int(max(0, min(ne_act, self.n_qubits)))

        # Hyperparameters and deterministic pruning
        self.optimistic_mode = optimistic_mode
        self.per_pair_cnots = max(1, int(per_pair_cnots))
        self.depth_budget = max(1, int(depth_budget))
        self.use_addon_su2 = bool(use_addon_su2)
        self.use_zz_correction = bool(use_zz_correction)
        self.l_phi = max(0, int(l_phi))

        # Candidate distances D and pruning by budget (χ' = 2|D|, depth = χ' * per_pair_cnots)
        if distances is None:
            distances = [1, 2, 4]
        distances = sorted({d for d in distances if isinstance(d, int) and d >= 1})
        self.D_all: List[int] = [d for d in distances if d < self.M_spatial]
        self.D_eff: List[int] = self._prune_distances_by_budget(self.D_all)

        # Deterministic pair sets
        self.pairs_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: self._pairs_for_distance(self.M_spatial, d) for d in self.D_eff
        }
        # Overlapped Layer-1 uses NN pairs (d=1) if available
        self.O_ov: List[Tuple[int, int]] = (
            self._pairs_for_distance(self.M_spatial, 1) if self.M_spatial > 1 else []
        )
        # Second-layer non-overlapping matchings per distance
        self.O2_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: self._nonoverlapping_pairs_for_distance(self.M_spatial, d, start_offset=0)
            for d in self.D_eff
        }

        # Add-on selection: deterministic, compact pairs across increasing distance
        all_candidates: List[Tuple[int, int]] = []
        for d in self.D_eff:
            all_candidates.extend(self._nonoverlapping_pairs_for_distance(self.M_spatial, d, 0))
            all_candidates.extend(self._nonoverlapping_pairs_for_distance(self.M_spatial, d, 1))
        # Add missing distances if needed
        for d in range(1, max(self.M_spatial, 1)):
            if d not in self.D_eff:
                all_candidates.extend(self._pairs_for_distance(self.M_spatial, d))
        # Unique preserve order
        seen = set()
        uniq_candidates: List[Tuple[int, int]] = []
        for p, q in all_candidates:
            key = (p, q) if p < q else (q, p)
            if key not in seen:
                seen.add(key)
                uniq_candidates.append(key)

        if k_add is None:
            k_add = min(max(0, self.M_spatial // 2), 8)
        self.K_add = max(0, min(int(k_add), len(uniq_candidates)))
        self.addon_pairs: List[Tuple[int, int]] = uniq_candidates[: self.K_add]

        # Build parameter index mapping and count
        self.idx_kappa: Dict[int, int] = {}  # per distance d
        self.idx_layer1: List[Tuple[int, int]] = []  # (alpha_idx, beta_idx) per (p,q) in O_ov
        self.idx_layer2: Dict[int, Tuple[int, int]] = {}  # per distance d -> (alpha_d, beta_d)
        self.idx_addons: List[Tuple[int, int]] = []  # per add-on -> (delta_alpha_idx, eps_idx)
        self.idx_zeta: Dict[int, int] = {}  # per distance d
        self.idx_phi: List[List[int]] = []  # per layer ℓ -> list of wire-wise indices length n_qubits

        # Parameter ordering follows the formula and layer order
        idx = 0
        # κ_d for front/back delocalizer
        for d in self.D_eff:
            self.idx_kappa[d] = idx
            idx += 1
        # Layer-1 overlapped NN SU(2) (untied per pair): α_{pq}^{(1)}, β_{pq}^{(1)}
        for _ in self.O_ov:
            self.idx_layer1.append((idx, idx + 1))
            idx += 2
        # Layer-2 distance-binned SU(2): α_d, β_d
        for d in self.D_eff:
            self.idx_layer2[d] = (idx, idx + 1)
            idx += 2
        # Add-ons: two-parameter microblocks
        for _ in range(self.K_add):
            self.idx_addons.append((idx, idx + 1))
            idx += 2
        # ZZ stitching ζ_d (optional)
        if self.use_zz_correction:
            for d in self.D_eff:
                self.idx_zeta[d] = idx
                idx += 1
        # On-site Z phases φ_{pσ}^{(ℓ)}
        for _ in range(self.l_phi):
            layer_indices: List[int] = []
            for _w in range(self.n_qubits):
                layer_indices.append(idx)
                idx += 1
            self.idx_phi.append(layer_indices)

        self.n_params = idx

    # ---------------------
    # Circuit construction
    # ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SPLIT-PairDeloc SU(2) circuit with the provided parameters.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,)
                Access parameters by index only; do not modify 'params'.
        """
        # Prepare HF reference state with (pα, pβ) grouped ordering
        if self.n_qubits > 0:
            occ = qml.numpy.zeros(self.n_qubits, dtype=int)
            electrons_left = int(self.n_electrons)
            for p in range(self.M_spatial):
                if electrons_left <= 0:
                    break
                # fill α then β within each spatial orbital
                if electrons_left > 0:
                    occ[2 * p] = 1
                    electrons_left -= 1
                if electrons_left > 0:
                    occ[2 * p + 1] = 1
                    electrons_left -= 1
            qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

        # Helper lambdas for wire access
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        # Microblocks
        def apply_pair_exchange(p: int, q: int, theta: float) -> None:
            # XY-like exchange on both spin channels via SingleExcitation
            qml.SingleExcitation(theta, wires=[w_alpha(p), w_alpha(q)])
            qml.SingleExcitation(theta, wires=[w_beta(p), w_beta(q)])

        def apply_deltaN_phase(p: int, q: int, beta: float) -> None:
            # Implements exp[-i (beta/2) (N_p - N_q)] up to global phase
            qml.RZ(-beta / 2.0, wires=w_alpha(p))
            qml.RZ(-beta / 2.0, wires=w_beta(p))
            qml.RZ(beta / 2.0, wires=w_alpha(q))
            qml.RZ(beta / 2.0, wires=w_beta(q))

        def apply_su2_block(p: int, q: int, alpha: float, beta: float) -> None:
            # Symmetric SU(2) sandwich
            apply_pair_exchange(p, q, alpha)
            apply_deltaN_phase(p, q, beta)
            apply_pair_exchange(p, q, alpha)

        def apply_conjugation_block(p: int, q: int, d_alpha: float, eps: float) -> None:
            # Conjugation microblock: P(δα) ΔN(ε) P^†(δα)
            apply_pair_exchange(p, q, d_alpha)
            apply_deltaN_phase(p, q, eps)
            apply_pair_exchange(p, q, -d_alpha)

        def apply_zz_stitch(p: int, q: int, zeta: float) -> None:
            # exp[-i (zeta/2)(ZpαZpβ + ZqαZqβ - ZpαZqβ - ZqαZpβ)]
            qml.IsingZZ(zeta, wires=[w_alpha(p), w_beta(p)])
            qml.IsingZZ(zeta, wires=[w_alpha(q), w_beta(q)])
            qml.IsingZZ(-zeta, wires=[w_alpha(p), w_beta(q)])
            qml.IsingZZ(-zeta, wires=[w_alpha(q), w_beta(p)])

        # 1) Front delocalizer layers: prod_d prod_p exp(-i κ_d/2 P_{p,p+d})
        for d, k_idx in self.idx_kappa.items():
            theta = params[k_idx]
            for (p, q) in self.pairs_by_d.get(d, []):
                apply_pair_exchange(p, q, theta)

        # 2) Layer-1 overlapped SU(2) with untied parameters per NN pair
        for (pair, (a_idx, b_idx)) in zip(self.O_ov, self.idx_layer1):
            p, q = pair
            alpha = params[a_idx]
            beta = params[b_idx]
            apply_su2_block(p, q, alpha, beta)

        # 3) Symmetric repeat of the front delocalizer
        for d, k_idx in self.idx_kappa.items():
            theta = params[k_idx]
            for (p, q) in self.pairs_by_d.get(d, []):
                apply_pair_exchange(p, q, theta)

        # 4) Second layer per-distance SU(2) (binned), add-ons, and ZZ stitching
        # 4a) SU(2) binned
        for d, (a_idx, b_idx) in self.idx_layer2.items():
            alpha_d = params[a_idx]
            beta_d = params[b_idx]
            for (p, q) in self.O2_by_d.get(d, []):
                apply_su2_block(p, q, alpha_d, beta_d)

        # 4b) Add-ons
        for (pair, (da_idx, eps_idx)) in zip(self.addon_pairs, self.idx_addons):
            p, q = pair
            d_alpha = params[da_idx]
            eps = params[eps_idx]
            if self.use_addon_su2:
                apply_su2_block(p, q, d_alpha, eps)
            else:
                apply_conjugation_block(p, q, d_alpha, eps)

        # 4c) ZZ stitching per distance (optional)
        if self.use_zz_correction:
            for d, z_idx in self.idx_zeta.items():
                zeta_d = params[z_idx]
                for (p, q) in self.O2_by_d.get(d, []):
                    apply_zz_stitch(p, q, zeta_d)

        # 5) Terminal on-site Z phases
        for layer in self.idx_phi:
            for w, idx_phi in enumerate(layer):
                qml.RZ(params[idx_phi], wires=w)

    # ---------------------
    # Utilities
    # ---------------------
    @staticmethod
    def _pairs_for_distance(M: int, d: int) -> List[Tuple[int, int]]:
        if M <= 0 or d <= 0:
            return []
        return [(p, p + d) for p in range(0, M - d)]

    @staticmethod
    def _nonoverlapping_pairs_for_distance(M: int, d: int, start_offset: int = 0) -> List[Tuple[int, int]]:
        if M <= 0 or d <= 0:
            return []
        start = 0 if (start_offset % 2 == 0) else 1
        return [(p, p + d) for p in range(start, M - d, 2)]

    def _prune_distances_by_budget(self, distances: List[int]) -> List[int]:
        # Conservative depth model: depth_per_layer = χ' * per_pair_cnots with χ' = 2|D|
        D_eff = list(sorted(distances))
        while True:
            chi_prime = 2 * len(D_eff)
            depth = chi_prime * self.per_pair_cnots
            if depth <= self.depth_budget or not D_eff:
                break
            # Remove the largest distance first (deterministic pruning)
            D_eff.pop(-1)
        return D_eff
