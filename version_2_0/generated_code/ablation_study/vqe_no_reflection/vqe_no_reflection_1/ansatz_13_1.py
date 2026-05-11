from typing import cast, List, Tuple, Optional, Dict, Sequence

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class OVBrickMECoverJgraph(BaseVQEAnsatz):
    """OV-BrickME+Cover-Jgraph Ansatz

    Coverage-guarded constant occupied-virtual (OV) brickwork echo with J-split on the OV graph.

    Notes
    - Wires are assumed in interleaved spin order per spatial orbital: (p_alpha=2*p, p_beta=2*p+1).
    - A restricted-HF reference is prepared from the Hamiltonian's electron count.
    - All OV graph sets (matchings, guards, hubs, etc.) are constructed once in __init__ and frozen.

    Hyperparameters
    - n_layers: number of echoed blocks.
    - use_irrep: placeholder for irrep partitioning (robust fallback used here); not used but kept for API completeness.
    - coverage_threshold: target coverage fraction for guard trigger (kept for completeness).
    - seed: RNG seed (if randomized tie-breaks are introduced in the future; unused here).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        use_irrep: bool = False,
        coverage_threshold: float = 0.8,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes (ALLOWED methods only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orb: int = int(self.hamiltonian.get_spin_orbitals())
        # Use the qubit count to define the active spatial orbitals to ensure wire consistency with the device
        self.n_spatial: int = int(self.n_qubits // 2)
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        self.n_layers: int = int(n_layers)
        self.use_irrep: bool = bool(use_irrep)
        self.coverage_threshold: float = float(coverage_threshold)
        self.seed: Optional[int] = seed

        # RHF occupation counts
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Partition into occupied (O) and virtual (V) spatial orbitals
        self.O: List[int] = list(range(self.n_occ_spatial))
        self.V: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Build OV graph sets (all frozen)
        (
            self.M_A,
            self.M_B,
            self.S_skip_e,
            self.S_skip_o,
            self.F_e,
            self.F_o,
            self.P_aux_e,
            self.P_aux_o,
            self.C_e,
            self.C_o,
            self.hub_O,
            self.hub_V,
            self.S_cross,
            self.S_pair_long,
        ) = self._build_ov_sets()

        # J bins
        self.E_near: List[Tuple[int, int]] = [*self.M_A, *self.M_B]
        self.E_cross: List[Tuple[int, int]] = [
            *self.S_skip_e,
            *self.S_skip_o,
            *self.F_e,
            *self.F_o,
            *self.P_aux_e,
            *self.P_aux_o,
            *self.S_cross,
        ]

        # Four-Z J_pair pairs (nearest-neighbour in spatial index)
        self.D_pp: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.n_spatial - 1))]

        # Micro-echo scales (frozen, no new params): λ_r = s_frac_r * λ_near, λ_s = s_frac_s * λ_cross
        self.s_frac_r, self.s_frac_s = self._compute_micro_scales()

        # Per-block parameter layout
        self._len_gamma: int = len(self.M_A) + len(self.M_B)
        # Scalars per block: 17 (see idea) + variable-length φ (M) + |gamma|
        self._scalars_per_block: int = 17
        self._phis_per_block: int = self.n_spatial
        self._params_per_block: int = self._phis_per_block + self._len_gamma + self._scalars_per_block

        self.n_params: int = self.n_layers * self._params_per_block

    # -------------------- internal helpers: OV set construction --------------------

    def _all_ov_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if not self.O or not self.V:
            return edges
        for o in self.O:
            for v in self.V:
                edges.append((o, v))
        return edges

    @staticmethod
    def _edge_distance(e: Tuple[int, int]) -> int:
        p, q = e
        return abs(p - q)

    @staticmethod
    def _disjoint_greedy(
        candidates: Sequence[Tuple[int, int]], used_left: Optional[set] = None, used_right: Optional[set] = None
    ) -> List[Tuple[int, int]]:
        # Degree cap 1 on each vertex (spatial orbital)
        sel: List[Tuple[int, int]] = []
        UL: set = set() if used_left is None else set(used_left)
        UR: set = set() if used_right is None else set(used_right)
        for p, q in candidates:
            if p in UL or q in UR:
                continue
            sel.append((p, q))
            UL.add(p)
            UR.add(q)
        return sel

    def _build_ov_sets(
        self,
    ) -> Tuple[
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        Optional[int],
        Optional[int],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
    ]:
        # Brickwork matchings M_A, M_B (greedy aligned + shifted)
        M_A: List[Tuple[int, int]] = []
        M_B: List[Tuple[int, int]] = []
        if self.O and self.V:
            n_pairs = min(len(self.O), len(self.V))
            for i in range(n_pairs):
                M_A.append((self.O[i], self.V[i % len(self.V)]))
            for i in range(n_pairs):
                M_B.append((self.O[i], self.V[(i + 1) % len(self.V)]))

        # Skip-brick (connect skipping one V index), split by parity into e/o
        S_skip_all: List[Tuple[int, int]] = []
        if self.O and self.V:
            for i, o in enumerate(self.O):
                v = self.V[(i + 2) % len(self.V)] if self.V else None
                if v is not None:
                    e = (o, v)
                    if e not in M_A and e not in M_B:
                        S_skip_all.append(e)
        S_skip_e = [e for idx, e in enumerate(S_skip_all) if idx % 2 == 0]
        S_skip_o = [e for idx, e in enumerate(S_skip_all) if idx % 2 == 1]

        # Far matchings: top-quartile by distance, disjoint from previous sets
        prev = set(M_A + M_B + S_skip_e + S_skip_o)
        candidates_far = [e for e in self._all_ov_edges() if e not in prev]
        candidates_far.sort(key=lambda e: self._edge_distance(e), reverse=True)
        F_e = self._disjoint_greedy(candidates_far)
        prev_far = set(prev).union(F_e)
        candidates_far2 = [e for e in candidates_far if e not in prev_far]
        F_o = self._disjoint_greedy(candidates_far2)

        # Auxiliary ring path: residual OV edges by increasing distance, two disjoint matchings
        prev2 = set(prev_far).union(F_o)
        residual = [e for e in self._all_ov_edges() if e not in prev2]
        residual.sort(key=lambda e: self._edge_distance(e))
        P_aux_e = self._disjoint_greedy(residual)
        prev3 = set(prev2).union(P_aux_e)
        residual2 = [e for e in residual if e not in prev3]
        P_aux_o = self._disjoint_greedy(residual2)

        # Hubs (choose extremes for separation if available)
        hub_O = self.O[0] if self.O else None
        hub_V = self.V[-1] if self.V else None

        # Lean cross-OV set S_cross: top-K high-distance residual edges not incident to hubs
        prev4 = set(prev3).union(P_aux_o)
        rest = [e for e in self._all_ov_edges() if e not in prev4]
        if hub_O is not None and hub_V is not None:
            rest = [e for e in rest if (e[0] != hub_O and e[1] != hub_V)]
        rest.sort(key=lambda e: self._edge_distance(e), reverse=True)
        K = max(0, int(0.25 * self.n_spatial))
        S_cross = rest[:K]

        # Coverage guard C_e, C_o to touch any uncovered orbital
        covered_vertices: set = set()
        for (p, q) in M_A + M_B + S_skip_e + S_skip_o + F_e + F_o + P_aux_e + P_aux_o + S_cross:
            covered_vertices.add(p)
            covered_vertices.add(q)
        uncovered_O = [o for o in self.O if o not in covered_vertices]
        uncovered_V = [v for v in self.V if v not in covered_vertices]
        guard_pairs: List[Tuple[int, int]] = []
        # Greedy pairing uncovered with any opposite-side vertex (wrap if needed)
        if uncovered_O and self.V:
            for i, o in enumerate(uncovered_O):
                v = self.V[i % len(self.V)]
                e = (o, v)
                if e not in guard_pairs:
                    guard_pairs.append(e)
        if uncovered_V and self.O:
            for i, v in enumerate(uncovered_V):
                o = self.O[i % len(self.O)]
                e = (o, v)
                if e not in guard_pairs:
                    guard_pairs.append(e)
        C_e = [e for idx, e in enumerate(guard_pairs) if idx % 2 == 0]
        C_o = [e for idx, e in enumerate(guard_pairs) if idx % 2 == 1]

        # Long-range pair-doubles set: distant from brick (|p-q|>=3), disjoint degree-1
        brick_vertices = set()
        for p, q in M_A + M_B:
            brick_vertices.add(p)
            brick_vertices.add(q)
        cand_long = [e for e in self._all_ov_edges() if self._edge_distance(e) >= 3 and e not in prev4]
        # Greedy with degree cap 1
        S_pair_long = self._disjoint_greedy(cand_long)

        return (
            M_A,
            M_B,
            S_skip_e,
            S_skip_o,
            F_e,
            F_o,
            P_aux_e,
            P_aux_o,
            C_e,
            C_o,
            hub_O,
            hub_V,
            S_cross,
            S_pair_long,
        )

    def _compute_micro_scales(self) -> Tuple[float, float]:
        def sfrac(weights: List[float]) -> float:
            import math

            if not weights:
                return 0.2
            l1 = sum(abs(w) for w in weights)
            l2 = math.sqrt(sum((abs(w) ** 2) for w in weights))
            eps = 1e-8
            val = 0.2 * (l2 / (l1 + eps)) if l1 > 0 else 0.2
            return float(max(0.15, min(0.30, val)))

        w_near = [1.0 / (1 + self._edge_distance(e)) for e in self.E_near] if hasattr(self, "E_near") else []
        w_cross = [1.0 / (1 + self._edge_distance(e)) for e in self.E_cross] if hasattr(self, "E_cross") else []
        return sfrac(w_near), sfrac(w_cross)

    # -------------------- wire helpers --------------------

    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    # -------------------- primitive subroutines --------------------

    def _apply_D_z(self, phi_vec: Sequence[float]) -> None:
        for p in range(self.n_spatial):
            phi_p = phi_vec[p] if p < len(phi_vec) else 0.0
            a = self._alpha_wire(p)
            b = self._beta_wire(p)
            qml.RZ(phi=phi_p, wires=a)
            qml.RZ(phi=phi_p, wires=b)

    def _apply_XY_edges(self, edges: Sequence[Tuple[int, int]], angle: float) -> None:
        # Implements exp(-i angle * Gpq) with IsingXY(phi=-2*angle) on alpha and beta pairs
        if angle == 0.0:
            return
        phi = -2.0 * angle
        for p, q in edges:
            qml.IsingXY(phi=phi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.IsingXY(phi=phi, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_J_bin(self, edges: Sequence[Tuple[int, int]], lam: float) -> None:
        # J bin: product over edges of exp(-i lam (Zpα+Zpβ)(Zqα+Zqβ)/4)
        if lam == 0.0:
            return
        phi = lam / 2.0  # since IsingZZ(phi) = exp(-i phi/2 Z.Z) and we need lam/4
        for p, q in edges:
            pa, pb = self._alpha_wire(p), self._beta_wire(p)
            qa, qb = self._alpha_wire(q), self._beta_wire(q)
            qml.IsingZZ(phi=phi, wires=[pa, qa])
            qml.IsingZZ(phi=phi, wires=[pa, qb])
            qml.IsingZZ(phi=phi, wires=[pb, qa])
            qml.IsingZZ(phi=phi, wires=[pb, qb])

    def _apply_J_pair(self, chi: float) -> None:
        # Four-Z pair interactions on neighbouring spatial orbitals: exp(-i chi Zpα Zpβ Zqα Zqβ)
        if chi == 0.0:
            return
        theta = chi
        for p, q in self.D_pp:
            wa, wb, wc, wd = (
                self._alpha_wire(p),
                self._beta_wire(p),
                self._alpha_wire(q),
                self._beta_wire(q),
            )
            # Compute parity on wd, apply RZ(2*theta), uncompute
            qml.CNOT(wires=[wa, wd])
            qml.CNOT(wires=[wb, wd])
            qml.CNOT(wires=[wc, wd])
            qml.RZ(phi=2.0 * theta, wires=wd)
            qml.CNOT(wires=[wc, wd])
            qml.CNOT(wires=[wb, wd])
            qml.CNOT(wires=[wa, wd])

    def _apply_pair_doubles(self, edges: Sequence[Tuple[int, int]], angle: float) -> None:
        if angle == 0.0:
            return
        for o, v in edges:
            w = [self._alpha_wire(o), self._beta_wire(o), self._alpha_wire(v), self._beta_wire(v)]
            qml.DoubleExcitation(angle, wires=w)

    def _apply_ch_ov(self, edges_near: Sequence[Tuple[int, int]], edges_cross: Sequence[Tuple[int, int]], k_near: float, k_cross: float) -> None:
        # Correlated hopping approximated via additional XY interactions on bins
        if k_near != 0.0:
            self._apply_XY_edges(edges_near, k_near)
        if k_cross != 0.0:
            self._apply_XY_edges(edges_cross, k_cross)

    # Micro-echoed geminal on brick
    def _apply_gem_brick_ME(self, gamma_list: Sequence[float], lam_r: float) -> None:
        # U_gem^brick(γ/2)
        self._apply_gem_brick([0.5 * x for x in gamma_list])
        # J_near(λ_r/2)
        self._apply_J_bin(self.E_near, lam=0.5 * lam_r)
        # U_gem^brick(-γ)
        self._apply_gem_brick([-x for x in gamma_list])
        # J_near(λ_r/2)
        self._apply_J_bin(self.E_near, lam=0.5 * lam_r)
        # U_gem^brick(γ/2)
        self._apply_gem_brick([0.5 * x for x in gamma_list])

    def _apply_gem_brick(self, gamma_list: Sequence[float]) -> None:
        # Apply on M_A then M_B with per-edge gamma
        # First |M_A| gammas correspond to M_A, next |M_B| to M_B
        idx = 0
        for e in self.M_A:
            g = gamma_list[idx] if idx < len(gamma_list) else 0.0
            if g != 0.0:
                self._apply_XY_edges([e], g)
            idx += 1
        for e in self.M_B:
            g = gamma_list[idx] if idx < len(gamma_list) else 0.0
            if g != 0.0:
                self._apply_XY_edges([e], g)
            idx += 1

    def _apply_star_ME(self, alpha_O: float, alpha_V: float, lam_s: float, scale: float = 1.0) -> None:
        # Star micro-echo on hubs with J_cross bins
        def star(aO: float, aV: float) -> None:
            if self.hub_O is not None and self.V:
                self._apply_XY_edges([(self.hub_O, v) for v in self.V], aO)
            if self.hub_V is not None and self.O:
                self._apply_XY_edges([(o, self.hub_V) for o in self.O], aV)

        aO = scale * alpha_O
        aV = scale * alpha_V
        star(0.5 * aO, 0.5 * aV)
        self._apply_J_bin(self.E_cross, lam=0.5 * lam_s)
        star(-aO, -aV)
        self._apply_J_bin(self.E_cross, lam=0.5 * lam_s)
        star(0.5 * aO, 0.5 * aV)

    # -------------------- parameter slicing --------------------

    def _block_param_slices(self, block: int) -> Dict[str, slice]:
        base = block * self._params_per_block
        s: Dict[str, slice] = {}
        # φ (size M)
        s["phi"] = slice(base, base + self._phis_per_block)
        i = base + self._phis_per_block
        # λ_near, λ_cross, χ
        s["lambda_near"] = slice(i, i + 1)
        i += 1
        s["lambda_cross"] = slice(i, i + 1)
        i += 1
        s["chi"] = slice(i, i + 1)
        i += 1
        # γ list (|M_A| + |M_B|)
        s["gamma_list"] = slice(i, i + self._len_gamma)
        i += self._len_gamma
        # γ2_e, γ2_o
        s["gamma2_e"] = slice(i, i + 1)
        i += 1
        s["gamma2_o"] = slice(i, i + 1)
        i += 1
        # γF, β_ring
        s["gammaF"] = slice(i, i + 1)
        i += 1
        s["beta_ring"] = slice(i, i + 1)
        i += 1
        # ζ_e, ζ_o
        s["zeta_e"] = slice(i, i + 1)
        i += 1
        s["zeta_o"] = slice(i, i + 1)
        i += 1
        # α_O, α_V
        s["alpha_O"] = slice(i, i + 1)
        i += 1
        s["alpha_V"] = slice(i, i + 1)
        i += 1
        # δ, θ, θ_long, κ_near, κ_cross
        s["delta"] = slice(i, i + 1)
        i += 1
        s["theta"] = slice(i, i + 1)
        i += 1
        s["theta_long"] = slice(i, i + 1)
        i += 1
        s["kappa_near"] = slice(i, i + 1)
        i += 1
        s["kappa_cross"] = slice(i, i + 1)
        # i += 1
        return s

    # -------------------- circuit --------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-BrickME+Cover-Jgraph ansatz circuit.

        Args:
            params (qml.numpy.ndarray): 1D array of shape (n_params,) with per-block parameters.
        """
        # 0) RHF reference state preparation (interleaved alpha/beta)
        occ_bits = [0] * self.n_qubits
        for p in range(self.n_occ_spatial):
            occ_bits[self._alpha_wire(p)] = 1
            occ_bits[self._beta_wire(p)] = 1
        qml.BasisState(np.array(occ_bits, dtype=int), wires=range(self.n_qubits))

        # Blocks
        for l in range(self.n_layers):
            sl = self._block_param_slices(l)
            phi_vec = params[sl["phi"]]
            lam_near = params[sl["lambda_near"]][0]
            lam_cross = params[sl["lambda_cross"]][0]
            chi = params[sl["chi"]][0]
            gamma_list = params[sl["gamma_list"]]
            gamma2_e = params[sl["gamma2_e"]][0]
            gamma2_o = params[sl["gamma2_o"]][0]
            gammaF = params[sl["gammaF"]][0]
            beta_ring = params[sl["beta_ring"]][0]
            zeta_e = params[sl["zeta_e"]][0]
            zeta_o = params[sl["zeta_o"]][0]
            alpha_O = params[sl["alpha_O"]][0]
            alpha_V = params[sl["alpha_V"]][0]
            delta = params[sl["delta"]][0]
            theta = params[sl["theta"]][0]
            theta_long = params[sl["theta_long"]][0]
            kappa_near = params[sl["kappa_near"]][0]
            kappa_cross = params[sl["kappa_cross"]][0]

            # Micro-echo scales for this block (frozen fractions)
            lam_r = self.s_frac_r * lam_near
            lam_s = self.s_frac_s * lam_cross

            # D_z(φ)
            self._apply_D_z(phi_vec)

            # J_near(λ_near/4) · J_cross(λ_cross/4)
            self._apply_J_bin(self.E_near, lam=lam_near / 4.0)
            self._apply_J_bin(self.E_cross, lam=lam_cross / 4.0)

            # First half-bracket (½ factors via halved angles)
            self._apply_pair_doubles(self.E_near, angle=0.5 * theta)
            self._apply_gem_brick_ME(gamma_list=[0.5 * x for x in gamma_list], lam_r=lam_r)
            self._apply_XY_edges(self.P_aux_e + self.P_aux_o, angle=0.5 * beta_ring)
            self._apply_ch_ov(self.E_near, self.E_cross, k_near=0.5 * kappa_near, k_cross=0.5 * kappa_cross)
            self._apply_XY_edges(self.S_skip_e, angle=0.5 * gamma2_e)
            self._apply_XY_edges(self.S_skip_o, angle=0.5 * gamma2_o)
            self._apply_XY_edges(self.F_e + self.F_o, angle=0.5 * gammaF)
            self._apply_XY_edges(self.C_e, angle=0.5 * zeta_e)
            self._apply_XY_edges(self.C_o, angle=0.5 * zeta_o)
            self._apply_star_ME(alpha_O=alpha_O, alpha_V=alpha_V, lam_s=lam_s, scale=0.5)
            self._apply_XY_edges(self.S_cross, angle=0.5 * delta)
            self._apply_pair_doubles(self.S_pair_long, angle=0.5 * theta_long)

            # Middle J layers: J_near(λ_near/2) · J_cross(λ_cross/2)
            self._apply_J_bin(self.E_near, lam=lam_near / 2.0)
            self._apply_J_bin(self.E_cross, lam=lam_cross / 2.0)

            # Second half-bracket (reverse order, same halved angles)
            self._apply_pair_doubles(self.S_pair_long, angle=0.5 * theta_long)
            self._apply_XY_edges(self.S_cross, angle=0.5 * delta)
            self._apply_star_ME(alpha_O=alpha_O, alpha_V=alpha_V, lam_s=lam_s, scale=0.5)
            self._apply_XY_edges(self.C_e, angle=0.5 * zeta_e)
            self._apply_XY_edges(self.C_o, angle=0.5 * zeta_o)
            self._apply_XY_edges(self.F_e + self.F_o, angle=0.5 * gammaF)
            self._apply_XY_edges(self.S_skip_e, angle=0.5 * gamma2_e)
            self._apply_XY_edges(self.S_skip_o, angle=0.5 * gamma2_o)
            self._apply_ch_ov(self.E_near, self.E_cross, k_near=0.5 * kappa_near, k_cross=0.5 * kappa_cross)
            self._apply_XY_edges(self.P_aux_e + self.P_aux_o, angle=0.5 * beta_ring)
            self._apply_gem_brick_ME(gamma_list=[0.5 * x for x in gamma_list], lam_r=lam_r)
            self._apply_pair_doubles(self.E_near, angle=0.5 * theta)

            # Tail J: J_near(λ_near/4) · J_cross(λ_cross/4)
            self._apply_J_bin(self.E_near, lam=lam_near / 4.0)
            self._apply_J_bin(self.E_cross, lam=lam_cross / 4.0)

            # J_pair(χ)
            self._apply_J_pair(chi)
