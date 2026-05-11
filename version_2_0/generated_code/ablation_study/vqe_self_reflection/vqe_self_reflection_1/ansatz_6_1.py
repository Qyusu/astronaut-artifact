from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
from pennylane import numpy as qnp


class NCSchmidt2EXPGEMRingME(BaseVQEAnsatz):
    """NC-Schmidt-2EXP-GEM-Ring-ME ansatz with topology-aware, HV-informed, and control-aware refinements.

    The ansatz is number-conserving and adapts automatically to the problem size (n_qubits).

    Hyperparameters are capped and auto-set to safe defaults; optional features can be enabled via flags.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        n_layers (int, optional): number of repeating layers L. Default is 2.
        enable_local (bool, optional): enable local Z phases U_loc. Default True.
        share_loc_across_layers (bool, optional): share U_loc parameters across layers. Default True.
        schmidt_bandwidth (int|None, optional): number of Schmidt/Givens distance bands per spin. If None, set automatically.
        bg_bandwidth (int|None, optional): background band-limited XY distance count per spin. If None, set automatically.
        jastrow_bandwidth (int|None, optional): number of Jastrow shells (spatial distance). If None, set automatically.
        k_gem (int|None, optional): number of geminal pairs. If None, set automatically.
        enable_hv_blocks (bool, optional): enable small Hamiltonian-variational ZZ mixer block per layer. Default False.
        hv_terms_per_block (int|None, optional): number of ZZ terms in each HV block. If None, set automatically.
        anneal_lambda (float, optional): scale factor for interaction-like angles (Jastrow/HV) to enable annealed schedules. Default 1.0.
        ctrlvqe_mode (bool, optional): enable short non-trainable seed (ctrl-VQE-inspired) state preparation before layers. Default False.
        schur_mode (str, optional): symmetry twirl level: 'off'|'light'|'approx'. Default 'light'.
        enable_mog_pruning (bool, optional): enable simple budget-aware topology pruning. Default False.
        cnots_budget (int|None, optional): approximate two-qubit gate budget per full circuit; if set and pruning enabled, sparsify to fit.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        enable_local: bool = True,
        share_loc_across_layers: bool = True,
        schmidt_bandwidth: Optional[int] = None,
        bg_bandwidth: Optional[int] = None,
        jastrow_bandwidth: Optional[int] = None,
        k_gem: Optional[int] = None,
        enable_hv_blocks: bool = False,
        hv_terms_per_block: Optional[int] = None,
        anneal_lambda: float = 1.0,
        ctrlvqe_mode: bool = False,
        schur_mode: str = "light",
        enable_mog_pruning: bool = False,
        cnots_budget: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (access via allowed getters only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # electrons: prefer active if available
        try:
            _ne_act = self.hamiltonian.get_active_electrons()
        except Exception:
            _ne_act = None
        try:
            _ne_total = self.hamiltonian.get_electrons()
        except Exception:
            _ne_total = None
        self.n_electrons: int = int(_ne_act) if (_ne_act is not None and int(_ne_act) > 0) else (int(_ne_total) if _ne_total is not None else max(0, self.n_qubits // 2))

        # Spatial orbitals assumed as paired spin-orbitals (alpha=2p, beta=2p+1)
        self.n_orb: int = max(1, self.n_qubits // 2)
        self.alpha_wires: List[int] = [2 * p for p in range(self.n_orb) if 2 * p < self.n_qubits]
        self.beta_wires: List[int] = [2 * p + 1 for p in range(self.n_orb) if 2 * p + 1 < self.n_qubits]

        # Layers
        self.n_layers: int = max(1, int(n_layers))

        # Feature flags
        self.enable_local: bool = bool(enable_local)
        self.share_loc_across_layers: bool = bool(share_loc_across_layers)
        self.enable_hv_blocks: bool = bool(enable_hv_blocks)
        self.ctrlvqe_mode: bool = bool(ctrlvqe_mode)
        self.schur_mode: str = schur_mode if schur_mode in {"off", "light", "approx"} else "light"
        self.enable_mog_pruning: bool = bool(enable_mog_pruning)
        self.cnots_budget: Optional[int] = int(cnots_budget) if cnots_budget is not None else None

        # Schedules / scaling
        self.anneal_lambda: float = float(anneal_lambda)

        # Automatic caps
        def _cap(val: int, lo: int, hi: int) -> int:
            return int(max(lo, min(hi, val)))

        # Default caps following low-depth, high-accuracy heuristic
        default_schmidt_bw = _cap(2, 0, max(0, self.n_orb - 1))
        default_bg_bw = _cap(1, 0, max(0, self.n_orb - 1))
        default_j_bw = _cap(3, 0, max(0, self.n_orb - 1))
        default_k_gem = _cap(max(1, self.n_orb - 1), 0, min(8, (self.n_orb * (self.n_orb - 1)) // 2))
        default_hv_terms = _cap(min(self.n_orb, 6), 0, (self.n_orb * (self.n_orb - 1)) // 2)

        self.schmidt_bandwidth: int = default_schmidt_bw if schmidt_bandwidth is None else _cap(schmidt_bandwidth, 0, max(0, self.n_orb - 1))
        self.bg_bandwidth: int = default_bg_bw if bg_bandwidth is None else _cap(bg_bandwidth, 0, max(0, self.n_orb - 1))
        self.jastrow_bandwidth: int = default_j_bw if jastrow_bandwidth is None else _cap(jastrow_bandwidth, 0, max(0, self.n_orb - 1))
        self.k_gem: int = default_k_gem if k_gem is None else _cap(k_gem, 0, (self.n_orb * (self.n_orb - 1)) // 2)
        self.hv_terms_per_block: int = default_hv_terms if hv_terms_per_block is None else _cap(hv_terms_per_block, 0, (self.n_orb * (self.n_orb - 1)) // 2)

        # Optional Schur/twirl coarse tying: if 'approx', reduce Schmidt bandwidth to 1 for extra symmetry economy
        if self.schur_mode == "approx":
            self.schmidt_bandwidth = min(self.schmidt_bandwidth, 1)

        # Precompute connectivity/topology
        self._build_topology()

        # Optional simple budget-aware pruning
        if self.enable_mog_pruning and (self.cnots_budget is not None):
            self._prune_to_budget()

        # Parameter accounting
        self._compute_param_layout()

    # ----------------- Topology helpers -----------------
    def _ring_pairs(self, wires: List[int], offset: int) -> List[Tuple[int, int]]:
        # Non-overlapping ring matching with given offset
        if len(wires) < 2:
            return []
        n = len(wires)
        pairs: List[Tuple[int, int]] = []
        used = set()
        for s in range(n):
            i = s
            j = (s + 1) % n
            if (s + offset) % 2 != 0:
                continue
            if i in used or j in used:
                continue
            used.add(i)
            used.add(j)
            pairs.append((wires[i], wires[j]))
        return pairs

    def _distance_matching(self, wires: List[int], d: int) -> List[Tuple[int, int]]:
        # Non-overlapping matching at distance d on ring
        if len(wires) < 2 or d <= 0:
            return []
        n = len(wires)
        pairs: List[Tuple[int, int]] = []
        used = set()
        for i in range(n):
            j = (i + d) % n
            if i in used or j in used or i == j:
                continue
            # enforce unordered uniqueness
            if i < j:
                used.add(i)
                used.add(j)
                pairs.append((wires[i], wires[j]))
        return pairs

    def _spatial_pairs_by_distance(self, d: int) -> List[Tuple[int, int]]:
        # Pairs of spatial orbitals (p,q) with q-p == d
        ps: List[Tuple[int, int]] = []
        for p in range(self.n_orb - d):
            q = p + d
            ps.append((p, q))
        return ps

    def _first_k_geminal_pairs(self, k: int) -> List[Tuple[int, int]]:
        # Choose geminal pairs by increasing spatial distance, then lexicographic
        sel: List[Tuple[int, int]] = []
        for d in range(1, self.n_orb):
            for p in range(self.n_orb - d):
                q = p + d
                sel.append((p, q))
                if len(sel) >= k:
                    return sel
        return sel

    def _all_spatial_pairs(self) -> List[Tuple[int, int]]:
        ps: List[Tuple[int, int]] = []
        for p in range(self.n_orb):
            for q in range(p + 1, self.n_orb):
                ps.append((p, q))
        return ps

    def _build_topology(self) -> None:
        # Schmidt XY per-spin matchings by distance bands
        self.schmidt_alpha: Dict[int, List[Tuple[int, int]]] = {}
        self.schmidt_beta: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.schmidt_bandwidth + 1):
            self.schmidt_alpha[d] = self._distance_matching(self.alpha_wires, d)
            self.schmidt_beta[d] = self._distance_matching(self.beta_wires, d)

        # Background XY bands per spin by distance
        self.bg_alpha: Dict[int, List[Tuple[int, int]]] = {}
        self.bg_beta: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.bg_bandwidth + 1):
            self.bg_alpha[d] = self._distance_matching(self.alpha_wires, d)
            self.bg_beta[d] = self._distance_matching(self.beta_wires, d)

        # Two EXP ring layers (offset 0 and 1) per spin
        self.exp_ring_alpha_0 = self._ring_pairs(self.alpha_wires, offset=0)
        self.exp_ring_alpha_1 = self._ring_pairs(self.alpha_wires, offset=1)
        self.exp_ring_beta_0 = self._ring_pairs(self.beta_wires, offset=0)
        self.exp_ring_beta_1 = self._ring_pairs(self.beta_wires, offset=1)

        # Geminal pairs: list of spatial (p,q)
        self.gem_pairs_spatial: List[Tuple[int, int]] = self._first_k_geminal_pairs(self.k_gem)

        # Jastrow shells by spatial distance
        self.jastrow_shells: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.jastrow_bandwidth + 1):
            self.jastrow_shells[d] = self._spatial_pairs_by_distance(d)

        # HV block pairs (ZZ on spin-orbital wires for density-density approx): choose top by small distances
        hv_all = []  # as spin-orbital pairs mapping density-density to ZZ pairs across all four combos would be heavy
        # We pick alpha-alpha ZZ on spatial near neighbors as surrogates; beta-beta follow next
        for d in range(1, min(3, self.n_orb - 0) + 1):
            for (p, q) in self._spatial_pairs_by_distance(d):
                if 2 * p < self.n_qubits and 2 * q < self.n_qubits:
                    hv_all.append((2 * p, 2 * q))
                if 2 * p + 1 < self.n_qubits and 2 * q + 1 < self.n_qubits:
                    hv_all.append((2 * p + 1, 2 * q + 1))
        self.hv_pairs: List[Tuple[int, int]] = hv_all[: self.hv_terms_per_block]

        # SPB ring: non-overlapping nearest-neighbor spatial pairs (p,p+1) with stride 2 to keep depth low
        self.spb_ring_pairs_spatial: List[Tuple[int, int]] = []
        for p in range(0, self.n_orb - 1, 2):
            self.spb_ring_pairs_spatial.append((p, p + 1))

    # ----------------- Budget pruning (simple heuristic) -----------------
    def _estimate_cnot_per_layer(self) -> int:
        # rough counts
        cnot_single = 2
        cnot_double = 8
        cnot_zz = 1
        cnt = 0
        # Schmidt
        for d in range(1, self.schmidt_bandwidth + 1):
            cnt += cnot_single * (len(self.schmidt_alpha.get(d, [])) + len(self.schmidt_beta.get(d, [])))
        # BG
        for d in range(1, self.bg_bandwidth + 1):
            cnt += cnot_single * (len(self.bg_alpha.get(d, [])) + len(self.bg_beta.get(d, [])))
        # EXP rings
        cnt += cnot_single * (
            len(self.exp_ring_alpha_0)
            + len(self.exp_ring_alpha_1)
            + len(self.exp_ring_beta_0)
            + len(self.exp_ring_beta_1)
        )
        # MGJ: geminals 3 times per pair
        cnt += 3 * cnot_double * len(self.gem_pairs_spatial)
        # MGJ: Jastrow shells twice per shell, 4 ZZ per spatial pair
        for d in range(1, self.jastrow_bandwidth + 1):
            cnt += 2 * cnot_zz * 4 * len(self.jastrow_shells.get(d, []))
        # SPB ring
        cnt += cnot_double * len(self.spb_ring_pairs_spatial)
        # HV
        if self.enable_hv_blocks:
            cnt += cnot_zz * len(self.hv_pairs)
        # Local Z are one-qubit (ignore)
        return cnt

    def _prune_to_budget(self) -> None:
        # reduce topology until L*per_layer <= budget
        if self.cnots_budget is None or self.cnots_budget <= 0:
            return
        per_layer = self._estimate_cnot_per_layer()
        total = per_layer * self.n_layers
        if total <= self.cnots_budget:
            return
        # simple order: reduce geminals -> reduce BG -> reduce Schmidt BW -> reduce Jastrow BW -> reduce EXP rings (by dropping offset 1)
        def _rebuild_after_change():
            self._build_topology()

        # Reduce geminal pairs
        while total > self.cnots_budget and len(self.gem_pairs_spatial) > 0:
            self.k_gem = max(0, len(self.gem_pairs_spatial) - 1)
            _rebuild_after_change()
            per_layer = self._estimate_cnot_per_layer()
            total = per_layer * self.n_layers
        # Reduce background bandwidth
        while total > self.cnots_budget and self.bg_bandwidth > 0:
            self.bg_bandwidth -= 1
            _rebuild_after_change()
            per_layer = self._estimate_cnot_per_layer()
            total = per_layer * self.n_layers
        # Reduce Schmidt bandwidth
        while total > self.cnots_budget and self.schmidt_bandwidth > 0:
            self.schmidt_bandwidth -= 1
            _rebuild_after_change()
            per_layer = self._estimate_cnot_per_layer()
            total = per_layer * self.n_layers
        # Reduce Jastrow bandwidth
        while total > self.cnots_budget and self.jastrow_bandwidth > 0:
            self.jastrow_bandwidth -= 1
            _rebuild_after_change()
            per_layer = self._estimate_cnot_per_layer()
            total = per_layer * self.n_layers
        # Drop EXP_2 (offset 1) if still over
        if total > self.cnots_budget:
            self.exp_ring_alpha_1 = []
            self.exp_ring_beta_1 = []

    # ----------------- Parameter layout -----------------
    def _compute_param_layout(self) -> None:
        # Count parameters
        n_loc = self.n_qubits if self.enable_local else 0
        per_layer = 0
        # Schmidt: alphas for A (alpha spin) and B (beta spin) per distance
        self.n_alphaA = self.schmidt_bandwidth
        self.n_alphaB = self.schmidt_bandwidth
        per_layer += self.n_alphaA + self.n_alphaB
        # BG gammas per distance (shared across spins)
        self.n_gamma_bg = self.bg_bandwidth
        per_layer += self.n_gamma_bg
        # EXP1 and EXP2 (shared per spin and distance)
        self.n_exp = 2
        per_layer += self.n_exp
        # Geminal thetas per selected pair
        self.n_gem = len(self.gem_pairs_spatial)
        per_layer += self.n_gem
        # Jastrow chis per shell distance
        self.n_jastrow = self.jastrow_bandwidth
        per_layer += self.n_jastrow
        # HV terms per block (if enabled)
        self.n_hv = self.hv_terms_per_block if self.enable_hv_blocks else 0
        per_layer += self.n_hv
        # SPB ring lam
        self.n_spb = 1 if len(self.spb_ring_pairs_spatial) > 0 else 0
        per_layer += self.n_spb

        # total
        total = (n_loc if self.share_loc_across_layers else n_loc * self.n_layers) + per_layer * self.n_layers
        self.n_params: int = int(total)

        # Store layout slice indices for fast parsing
        self._layout = {
            "n_loc": n_loc,
            "per_layer": per_layer,
        }

    # ----------------- Utilities -----------------
    def _prepare_hf(self) -> None:
        # Prepare Hartree-Fock reference by occupying lowest spin orbitals
        if self.n_qubits == 0:
            return
        occ = qnp.zeros(self.n_qubits, dtype=int)
        k = int(min(max(0, self.n_electrons), self.n_qubits))
        if k > 0:
            occ[:k] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def _apply_local(self, angles: np.ndarray) -> None:
        if not self.enable_local:
            return
        for w in range(self.n_qubits):
            qml.RZ(phi=angles[w], wires=w)

    def _apply_schmidt_layers(self, alphas_A: List[float], alphas_B: List[float]) -> None:
        # per distance shared angles
        for d, angle in enumerate(alphas_A, start=1):
            for (i, j) in self.schmidt_alpha.get(d, []):
                qml.SingleExcitation(phi=angle, wires=[i, j])
        for d, angle in enumerate(alphas_B, start=1):
            for (i, j) in self.schmidt_beta.get(d, []):
                qml.SingleExcitation(phi=angle, wires=[i, j])

    def _apply_bg(self, gammas: List[float]) -> None:
        for d, angle in enumerate(gammas, start=1):
            for (i, j) in self.bg_alpha.get(d, []):
                qml.SingleExcitation(phi=angle, wires=[i, j])
            for (i, j) in self.bg_beta.get(d, []):
                qml.SingleExcitation(phi=angle, wires=[i, j])

    def _apply_exp_rings(self, phi1: float, phi2: float) -> None:
        for (i, j) in self.exp_ring_alpha_0:
            qml.SingleExcitation(phi=phi1, wires=[i, j])
        for (i, j) in self.exp_ring_beta_0:
            qml.SingleExcitation(phi=phi1, wires=[i, j])
        for (i, j) in self.exp_ring_alpha_1:
            qml.SingleExcitation(phi=phi2, wires=[i, j])
        for (i, j) in self.exp_ring_beta_1:
            qml.SingleExcitation(phi=phi2, wires=[i, j])

    def _apply_geminal(self, thetas: List[float]) -> None:
        # Double excitations over spatial pairs (p,q)
        for idx, (p, q) in enumerate(self.gem_pairs_spatial):
            a_i = 2 * p
            b_i = 2 * p + 1
            a_j = 2 * q
            b_j = 2 * q + 1
            wires = [a_i, b_i, a_j, b_j]
            ok = all(w < self.n_qubits for w in wires)
            if ok:
                qml.DoubleExcitation(phi=thetas[idx], wires=wires)

    def _apply_jastrow(self, chis: List[float], scale: float) -> None:
        # (Z_pα+Z_pβ)(Z_qα+Z_qβ)/4 implemented via four ZZ terms with angle = chi/2 per ZZ
        for d, chi in enumerate(chis, start=1):
            for (p, q) in self.jastrow_shells.get(d, []):
                za = 2 * p
                zb = 2 * p + 1
                wa = 2 * q
                wb = 2 * q + 1
                if za < self.n_qubits and wa < self.n_qubits:
                    qml.IsingZZ(phi=(chi * scale) / 2.0, wires=[za, wa])
                if za < self.n_qubits and wb < self.n_qubits:
                    qml.IsingZZ(phi=(chi * scale) / 2.0, wires=[za, wb])
                if zb < self.n_qubits and wa < self.n_qubits:
                    qml.IsingZZ(phi=(chi * scale) / 2.0, wires=[zb, wa])
                if zb < self.n_qubits and wb < self.n_qubits:
                    qml.IsingZZ(phi=(chi * scale) / 2.0, wires=[zb, wb])

    def _apply_hv(self, hv_angles: List[float], scale: float) -> None:
        # HV block: ZZ terms on selected spin-orbital pairs
        for k, (i, j) in enumerate(self.hv_pairs[: len(hv_angles)]):
            qml.IsingZZ(phi=hv_angles[k] * scale, wires=[i, j])

    def _apply_spb_ring(self, lam: float) -> None:
        for (p, q) in self.spb_ring_pairs_spatial:
            a_i = 2 * p
            b_i = 2 * p + 1
            a_j = 2 * q
            b_j = 2 * q + 1
            wires = [a_i, b_i, a_j, b_j]
            ok = all(w < self.n_qubits for w in wires)
            if ok:
                qml.DoubleExcitation(phi=lam, wires=wires)

    # ----------------- Circuit -----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the NC-Schmidt-2EXP-GEM-Ring-ME circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign, only index.
        """
        # Prepare HF reference
        self._prepare_hf()

        # Optional ctrl-VQE preparatory seed (gate-based surrogate, non-trainable)
        if self.ctrlvqe_mode and self.n_orb > 1:
            seed_s1 = 0.05
            seed_s2 = 0.05
            # light global XY on both spin rings
            for (i, j) in self._ring_pairs(self.alpha_wires, offset=0):
                qml.SingleExcitation(phi=seed_s1, wires=[i, j])
            for (i, j) in self._ring_pairs(self.beta_wires, offset=1):
                qml.SingleExcitation(phi=seed_s2, wires=[i, j])

        # Parse params
        idx = 0
        # Local Z either shared or per-layer
        if self.enable_local:
            if self.share_loc_across_layers:
                loc = params[idx : idx + self.n_qubits]
                idx += self.n_qubits
                self._apply_local(qnp.array(loc))

        # Layers
        for _layer in range(self.n_layers):
            # If local not shared, apply per-layer Zs now
            if self.enable_local and not self.share_loc_across_layers:
                loc = params[idx : idx + self.n_qubits]
                idx += self.n_qubits
                self._apply_local(qnp.array(loc))

            # HV block (ZZ mixers), scaled by anneal_lambda
            if self.enable_hv_blocks and self.n_hv > 0:
                hv_angles = params[idx : idx + self.n_hv]
                idx += self.n_hv
                self._apply_hv(list(hv_angles), scale=self.anneal_lambda)

            # Schmidt NC matchings (per-spin, per-distance shared angles)
            alphas_A = params[idx : idx + self.n_alphaA]
            idx += self.n_alphaA
            alphas_B = params[idx : idx + self.n_alphaB]
            idx += self.n_alphaB
            self._apply_schmidt_layers(list(alphas_A), list(alphas_B))

            # Background XY bands
            gammas = params[idx : idx + self.n_gamma_bg]
            idx += self.n_gamma_bg
            self._apply_bg(list(gammas))

            # Two EXP ring layers
            phi1 = params[idx]
            phi2 = params[idx + 1] if self.n_exp > 1 else 0.0
            idx += self.n_exp
            self._apply_exp_rings(phi1, phi2)

            # MGJ composite: geminal-Jastrow-geminal(-)-Jastrow-geminal
            # First geminal half: use theta/2
            if self.n_gem > 0:
                thetas = params[idx : idx + self.n_gem]
                idx += self.n_gem
                self._apply_geminal(list(qnp.array(thetas) / 2.0))
            else:
                thetas = []
            # Jastrow half (scaled)
            if self.n_jastrow > 0:
                chis = params[idx : idx + self.n_jastrow]
                idx += self.n_jastrow
                self._apply_jastrow(list(chis), scale=self.anneal_lambda / 2.0)
            else:
                chis = []
            # Central geminal negative
            if self.n_gem > 0:
                self._apply_geminal(list(-qnp.array(thetas)))
            # Jastrow half again
            if self.n_jastrow > 0:
                self._apply_jastrow(list(chis), scale=self.anneal_lambda / 2.0)
            # Final geminal half
            if self.n_gem > 0:
                self._apply_geminal(list(qnp.array(thetas) / 2.0))

            # SPB ring (pair-exchange inspired)
            if self.n_spb > 0:
                lam = params[idx]
                idx += 1
                self._apply_spb_ring(lam)

        # End circuit: no measurements here
        return
