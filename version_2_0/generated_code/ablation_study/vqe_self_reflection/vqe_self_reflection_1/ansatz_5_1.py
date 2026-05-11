from typing import cast, Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SEED_EXP_GEM_RDelta_ME_SEA(BaseVQEAnsatz):
    """SEED-EXP-GEM-RΔ-ME (SEA-tuned): Seeded Expander Geminal Echo with Δ-binned Ring-SPB and Micro-Echo

    State-efficient, number- and S_z-conserving, hardware-efficient ansatz with SEA-style Schmidt block,
    seeded XY expanders, Jastrow, geminal micro-echo, and Δ-binned SPB ring excitations.

    Hyperparameters default to conservative, trainable-friendly values.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        # SEA block controls
        sea_shells: int = 1,
        sea_full_local_B: bool = False,
        M_ent: Optional[int] = None,
        # Seeded expander
        seed_s1: float = 0.12,
        seed_s2: float = 0.06,
        # Background Jastrow (distance shells)
        jastrow_shells: int = 2,
        # Expander shared angle per layer
        # EX per-edge controls
        ex_degree: int = 1,
        ex_max_edges: Optional[int] = None,
        # Geminal controls
        k_gem: Optional[int] = None,
        # SPB Δ-ring controls
        spb_per_occ: int = 2,
        delta_threshold: int = 2,
        # MGJ chi usage
        mgj_separate_chi: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        # Fallback if get_spin_orbitals not equal (robustness)
        if n_spin_orb != self.n_qubits:
            n_spin_orb = self.n_qubits
        self.n_spatial: int = max(1, n_spin_orb // 2)

        # Electrons for HF reference
        nelec: int = self.hamiltonian.get_electrons()
        self.n_alpha: int = (nelec + 1) // 2
        self.n_beta: int = nelec // 2
        self.occ_spatial: int = int(min(self.n_spatial, self.n_alpha))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.sea_shells: int = max(1, int(sea_shells))
        self.sea_full_local_B: bool = bool(sea_full_local_B)
        self.seed_s1: float = float(seed_s1)
        self.seed_s2: float = float(seed_s2)
        self.jastrow_shells: int = max(1, int(jastrow_shells))
        self.ex_degree: int = max(0, int(ex_degree))
        self.spb_per_occ: int = max(0, int(spb_per_occ))
        self.delta_threshold: int = max(0, int(delta_threshold))
        self.mgj_separate_chi: bool = bool(mgj_separate_chi)

        # Derived default caps
        # SEA inter-subsystem edges M_ent
        default_M_ent = max(2, int(np.ceil(self.n_spatial / 10)))
        max_M_ent = int(np.ceil(self.n_spatial / 2))
        if M_ent is None:
            self.M_ent = min(default_M_ent, max_M_ent)
        else:
            self.M_ent = int(max(0, min(M_ent, max_M_ent)))

        # EX edges cap
        if ex_max_edges is None:
            self.ex_max_edges = max(0, min(self.n_spatial, 4 * max(1, self.ex_degree)))
        else:
            self.ex_max_edges = int(max(0, ex_max_edges))

        # Geminal k_gem
        if k_gem is None:
            self.k_gem = max(0, min(self.n_spatial - 1, 3))
        else:
            self.k_gem = int(max(0, min(k_gem, max(0, self.n_spatial - 1))))

        # Wire helpers
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Partition spatial orbitals for SEA (contiguous split)
        self.NA: int = self.n_spatial // 2
        self.NB: int = self.n_spatial - self.NA
        self.A_orbs: List[int] = list(range(0, self.NA))
        self.B_orbs: List[int] = list(range(self.NA, self.NA + self.NB))

        # Precompute structure sets
        self.seed_matchings = self._build_seed_matchings()
        self.exp_edges_spatial = self._build_expander_edges()
        self.ex_edges_spatial = self._build_ex_edges()
        self.gem_edges_spatial = self._build_gem_edges()
        self.jastrow_pairs_by_d = self._build_jastrow_pairs()
        self.spb_pairs_low, self.spb_pairs_high = self._build_spb_pairs()
        self.sea_edges_by_shell = self._build_sea_edges_by_shell()

        # Parameter bookkeeping
        # SEA-local params
        sea_A_len = 2 * self.NA  # (RY,RZ) per spatial orbital, tied across spins
        sea_B_len = (2 if self.sea_full_local_B else 1) * self.NB
        sea_ent_len = self.sea_shells
        self._sea_A_len = sea_A_len
        self._sea_B_len = sea_B_len
        self._sea_ent_len = sea_ent_len
        sea_total = sea_A_len + sea_B_len + sea_ent_len

        # Per-layer params
        loc_len = self.n_spatial
        jastrow_len = self.jastrow_shells
        exp_len = 1
        ex_len = len(self.ex_edges_spatial)
        gem_len = len(self.gem_edges_spatial)
        spb_len = 2  # lowΔ, highΔ shared per layer
        mgj_chi_len = jastrow_len if self.mgj_separate_chi else 0
        self._per_layer_slices = {
            "loc_len": loc_len,
            "jastrow_len": jastrow_len,
            "exp_len": exp_len,
            "ex_len": ex_len,
            "gem_len": gem_len,
            "spb_len": spb_len,
            "mgj_chi_len": mgj_chi_len,
        }
        per_layer_len = (
            loc_len
            + jastrow_len
            + exp_len
            + ex_len
            + gem_len
            + spb_len
            + mgj_chi_len
        )
        self._per_layer_len = per_layer_len

        # Total trainable parameters
        self.n_params = sea_total + self.layers * per_layer_len

    # ---------- structure builders ----------
    def _build_seed_matchings(self) -> Dict[str, List[Tuple[int, int]]]:
        # Same-spin neighbor matchings over spatial orbitals
        # alpha wires are even indices; beta wires are odd
        # Build two disjoint matchings (even/odd) for parallel application
        def matchings_for_spin(is_alpha: bool) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            # spatial indices 0..n_spatial-1 mapped to wires
            wires = [self.alpha(p) if is_alpha else self.beta(p) for p in range(self.n_spatial)]
            # matching 1: pairs (0,1), (2,3), ... in the spatial index sense
            m1 = [(wires[i], wires[i + 1]) for i in range(0, len(wires) - 1, 2)]
            # matching 2: pairs (1,2), (3,4), ...
            m2 = [(wires[i], wires[i + 1]) for i in range(1, len(wires) - 1, 2)]
            return m1, m2

        a_m1, a_m2 = matchings_for_spin(True)
        b_m1, b_m2 = matchings_for_spin(False)
        return {
            "alpha_odd": a_m1,
            "alpha_even": a_m2,
            "beta_odd": b_m1,
            "beta_even": b_m2,
        }

    def _build_expander_edges(self) -> List[Tuple[int, int]]:
        # Spatial neighbor edges for chain/ring entanglement
        return [(p, p + 1) for p in range(self.n_spatial - 1)]

    def _build_ex_edges(self) -> List[Tuple[int, int]]:
        # Greedy selection with degree cap ex_degree and max edges
        degrees = [0] * self.n_spatial
        edges: List[Tuple[int, int]] = []
        if self.ex_degree <= 0 or self.ex_max_edges <= 0:
            return edges
        # consider distances from 2 upward
        for d in range(2, self.n_spatial):
            for p in range(0, self.n_spatial - d):
                q = p + d
                if degrees[p] < self.ex_degree and degrees[q] < self.ex_degree:
                    edges.append((p, q))
                    degrees[p] += 1
                    degrees[q] += 1
                    if len(edges) >= self.ex_max_edges:
                        return edges
        return edges

    def _build_gem_edges(self) -> List[Tuple[int, int]]:
        # k_gem nearest neighbor pairs starting from left; ensure unique
        edges: List[Tuple[int, int]] = []
        for p in range(self.n_spatial - 1):
            if len(edges) >= self.k_gem:
                break
            edges.append((p, p + 1))
        return edges

    def _build_jastrow_pairs(self) -> Dict[int, List[Tuple[int, int]]]:
        # Pairs grouped by distance d = q - p, for d=1..jastrow_shells
        pairs: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.jastrow_shells + 1):
            lst: List[Tuple[int, int]] = []
            for p in range(self.n_spatial - d):
                q = p + d
                lst.append((p, q))
            pairs[d] = lst
        return pairs

    def _build_spb_pairs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Occupied/virtual based on HF (spatial orbitals)
        occ = list(range(self.occ_spatial))
        virt = list(range(self.occ_spatial, self.n_spatial))
        low: List[Tuple[int, int]] = []
        high: List[Tuple[int, int]] = []
        # limit pairs per occupied orbital
        for i in occ:
            cnt = 0
            # consider virtuals ordered by increasing Δ = a - i
            for a in virt:
                delta = abs(a - i)
                if delta <= self.delta_threshold:
                    low.append((i, a))
                else:
                    high.append((i, a))
                cnt += 1
                if cnt >= self.spb_per_occ:
                    break
        return low, high

    def _build_sea_edges_by_shell(self) -> List[List[Tuple[int, int]]]:
        # Cross-subsystem edges A<->B, rank by distance, split into shells
        candidates: List[Tuple[int, int, int]] = []  # (p in A, q in B, dist)
        for p in self.A_orbs:
            for q in self.B_orbs:
                candidates.append((p, q, abs(q - p)))
        # sort by distance then by indices
        candidates.sort(key=lambda t: (t[2], t[0], t[1]))
        chosen = candidates[: self.M_ent]
        # Distribute to shells by distance binning (round-robin over distinct distances)
        shells: List[List[Tuple[int, int]]] = [[] for _ in range(self.sea_shells)]
        if not chosen:
            return shells
        # group by distance
        dist_groups: Dict[int, List[Tuple[int, int]]] = {}
        for p, q, d in chosen:
            dist_groups.setdefault(d, []).append((p, q))
        shell_idx = 0
        for d in sorted(dist_groups.keys()):
            for e in dist_groups[d]:
                shells[shell_idx % self.sea_shells].append(e)
                shell_idx += 1
        return shells

    # ---------- quantum subroutines ----------
    def _prepare_hf(self) -> None:
        # BasisState preparation under interleaved spin ordering (alpha=even, beta=odd)
        state = np.zeros(self.n_qubits, dtype=int)
        # fill alpha
        for p in range(min(self.n_spatial, self.n_alpha)):
            a = self.alpha(p)
            if a < self.n_qubits:
                state[a] = 1
        # fill beta
        for p in range(min(self.n_spatial, self.n_beta)):
            b = self.beta(p)
            if b < self.n_qubits:
                state[b] = 1
        qml.BasisState(state=qml.numpy.array(state, dtype=int), wires=list(range(self.n_qubits)))

    def _apply_seed(self) -> None:
        # XY matchings with shared fixed angles s1, s2 (not trainable)
        # Implement e^{-i/2 s (XX+YY)} via IsingXY(phi=-2*s)
        phi1 = -2.0 * self.seed_s1
        phi2 = -2.0 * self.seed_s2
        for (w1, w2) in self.seed_matchings["alpha_odd"]:
            qml.IsingXY(phi=phi1, wires=[w1, w2])
        for (w1, w2) in self.seed_matchings["beta_odd"]:
            qml.IsingXY(phi=phi1, wires=[w1, w2])
        for (w1, w2) in self.seed_matchings["alpha_even"]:
            qml.IsingXY(phi=phi2, wires=[w1, w2])
        for (w1, w2) in self.seed_matchings["beta_even"]:
            qml.IsingXY(phi=phi2, wires=[w1, w2])

    def _apply_sea_local(self, params: qml.numpy.ndarray, offset: int) -> int:
        # Subsystem A: RY,RZ per spatial orbital (tied across spins)
        for p_local, p in enumerate(self.A_orbs):
            theta_y = params[offset + 2 * p_local]
            theta_z = params[offset + 2 * p_local + 1]
            qml.RY(phi=theta_y, wires=self.alpha(p))
            qml.RZ(phi=theta_z, wires=self.alpha(p))
            qml.RY(phi=theta_y, wires=self.beta(p))
            qml.RZ(phi=theta_z, wires=self.beta(p))
        offset += 2 * self.NA
        # Subsystem B: either RY only or RY,RZ
        if self.sea_full_local_B:
            for p_local, p in enumerate(self.B_orbs):
                theta_y = params[offset + 2 * p_local]
                theta_z = params[offset + 2 * p_local + 1]
                qml.RY(phi=theta_y, wires=self.alpha(p))
                qml.RZ(phi=theta_z, wires=self.alpha(p))
                qml.RY(phi=theta_y, wires=self.beta(p))
                qml.RZ(phi=theta_z, wires=self.beta(p))
            offset += 2 * self.NB
        else:
            for p_local, p in enumerate(self.B_orbs):
                theta_y = params[offset + p_local]
                qml.RY(phi=theta_y, wires=self.alpha(p))
                qml.RY(phi=theta_y, wires=self.beta(p))
            offset += self.NB
        return offset

    def _apply_sea_ent(self, params: qml.numpy.ndarray, offset: int) -> int:
        # Shared-parameter inter-subsystem XY edges grouped by shells
        for s in range(self.sea_shells):
            phi = params[offset + s]
            phi_xy = -2.0 * phi
            for (p, q) in self.sea_edges_by_shell[s]:
                qml.IsingXY(phi=phi_xy, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingXY(phi=phi_xy, wires=[self.beta(p), self.beta(q)])
        offset += self.sea_shells
        return offset

    def _apply_U_loc(self, thetas: qml.numpy.ndarray) -> None:
        # Local RZ on both spins per spatial orbital
        for p in range(self.n_spatial):
            th = thetas[p]
            qml.RZ(phi=th, wires=self.alpha(p))
            qml.RZ(phi=th, wires=self.beta(p))

    def _apply_U_J(self, chis: List[float], scale: float = 1.0) -> None:
        # Jastrow: exp(-i (chi/4) (Z_a+Z_b)(Z_c+Z_d)) implemented via four ZZ terms
        for d in range(1, self.jastrow_shells + 1):
            if d not in self.jastrow_pairs_by_d:
                continue
            for (p, q) in self.jastrow_pairs_by_d[d]:
                phi = (chis[d - 1] * scale) / 2.0  # because IsingZZ(phi) = exp(-i phi/2 Z.Z)
                qml.IsingZZ(phi=phi, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self.alpha(p), self.beta(q)])
                qml.IsingZZ(phi=phi, wires=[self.beta(p), self.alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self.beta(p), self.beta(q)])

    def _apply_U_EXP(self, phi_exp: float) -> None:
        phi_xy = -2.0 * phi_exp
        for (p, q) in self.exp_edges_spatial:
            qml.IsingXY(phi=phi_xy, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingXY(phi=phi_xy, wires=[self.beta(p), self.beta(q)])

    def _apply_U_EX(self, thetas: qml.numpy.ndarray) -> None:
        for idx, (p, q) in enumerate(self.ex_edges_spatial):
            phi_xy = -2.0 * thetas[idx]
            qml.IsingXY(phi=phi_xy, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingXY(phi=phi_xy, wires=[self.beta(p), self.beta(q)])

    def _apply_U_gem(self, varthetas: qml.numpy.ndarray, sign: float = 1.0, half: bool = False) -> None:
        scl = 0.5 if half else 1.0
        for idx, (p, q) in enumerate(self.gem_edges_spatial):
            phi = sign * scl * varthetas[idx]
            qml.DoubleExcitation(phi=phi, wires=[self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)])

    def _apply_U_SPB(self, lam_low: float, lam_high: float) -> None:
        # Same-spin single excitations, tied across spins; Δ-binned rings
        for (i, a) in self.spb_pairs_low:
            qml.SingleExcitation(phi=lam_low, wires=[self.alpha(i), self.alpha(a)])
            qml.SingleExcitation(phi=lam_low, wires=[self.beta(i), self.beta(a)])
        for (i, a) in self.spb_pairs_high:
            qml.SingleExcitation(phi=lam_high, wires=[self.alpha(i), self.alpha(a)])
            qml.SingleExcitation(phi=lam_high, wires=[self.beta(i), self.beta(a)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SEA-tuned SEED-EXP-GEM-RΔ-ME ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of length n_params.
                The 'params' argument is directly updated by the optimization library.
                Do not reassign or modify 'params' itself.
        """
        # Prepare HF reference state
        self._prepare_hf()

        # Seeded expander (fixed angles)
        self._apply_seed()

        # SEA block
        off = 0
        off = self._apply_sea_local(params=params, offset=off)
        off = self._apply_sea_ent(params=params, offset=off)

        # Repeated echoed H/F blocks per layer
        per = self._per_layer_len
        for layer in range(self.layers):
            base = off + layer * per
            # Slices within layer
            loc_len = self._per_layer_slices["loc_len"]
            jastrow_len = self._per_layer_slices["jastrow_len"]
            exp_len = self._per_layer_slices["exp_len"]
            ex_len = self._per_layer_slices["ex_len"]
            gem_len = self._per_layer_slices["gem_len"]
            spb_len = self._per_layer_slices["spb_len"]
            mgj_chi_len = self._per_layer_slices["mgj_chi_len"]

            # Extract param views
            p_loc = params[base : base + loc_len]
            idx = base + loc_len
            p_chi_BG = params[idx : idx + jastrow_len]
            idx += jastrow_len
            phi_exp = params[idx]
            idx += exp_len
            p_ex = params[idx : idx + ex_len]
            idx += ex_len
            p_gem = params[idx : idx + gem_len]
            idx += gem_len
            lam_low = params[idx]
            lam_high = params[idx + 1]
            idx += spb_len
            p_chi_MGJ = params[idx : idx + mgj_chi_len] if mgj_chi_len > 0 else None

            # H(+Θ/2): choose subset as local + half-Jastrow
            self._apply_U_loc(p_loc)
            self._apply_U_J(chis=[p_chi_BG[d] for d in range(jastrow_len)], scale=0.5)

            # F(+Θ): EXP, EX, MGJ micro-echo with Jastrow half inside
            self._apply_U_EXP(phi_exp)
            if len(self.ex_edges_spatial) > 0:
                self._apply_U_EX(p_ex)

            # MGJ micro-echo per gem edge
            if len(self.gem_edges_spatial) > 0:
                # choose chi source for MGJ
                if p_chi_MGJ is None:
                    chi_src = [p_chi_BG[d] for d in range(jastrow_len)]
                else:
                    chi_src = [p_chi_MGJ[d] for d in range(mgj_chi_len)]
                # +θ/2
                self._apply_U_gem(p_gem, sign=+1.0, half=True)
                # +χ/2
                self._apply_U_J(chis=chi_src, scale=0.5)
                # -θ
                self._apply_U_gem(p_gem, sign=-1.0, half=False)
                # +χ/2
                self._apply_U_J(chis=chi_src, scale=0.5)
                # +θ/2
                self._apply_U_gem(p_gem, sign=+1.0, half=True)

            # SPB Δ-ring
            self._apply_U_SPB(lam_low=lam_low, lam_high=lam_high)

            # H(-Θ/2): half-Jastrow again (echo completion)
            self._apply_U_J(chis=[p_chi_BG[d] for d in range(jastrow_len)], scale=0.5)

        # End of circuit
        return None
