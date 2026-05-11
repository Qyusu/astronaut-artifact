from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GRing_OVS2StarME_XR_OnlyOV_SJtail(BaseVQEAnsatz):
    """GRing-OVS2StarME-XR-OnlyOV-SJtail ansatz.

    Global OV-interleaved ring with per-edge XY geminals, OV skip-2 exchanges, OV-only star micro-echo,
    OV-only cross booster, split spin-summed J and tail four-Z couplings. Designed for robust Tier-1 gradients.

    Notes
    - Uses only allowed MolecularHamiltonian getters.
    - Independent of qubit number; topology built from electrons and spin-orbital counts.
    - Prepares HF reference via BasisState.

    Hyperparameters are automatically derived with sensible defaults.

    Args:
        device: Quantum device wrapper.
        hamiltonian: Molecular Hamiltonian wrapper (only get_* methods are accessed).
        L (int, optional): Number of echo blocks. Default 2.
        s_frac (float, optional): Star micro-echo fraction for J in the echo (lambda_s = s_frac * lambda). Default 0.25.
        use_third_J_distance (bool, optional): Include J at ring distance 3 when available. Default False.
        include_next_pair_bin (bool, optional): Include next-OV distance in pair-doubles. Default False.
        include_next_OV_in_ch (bool, optional): Include next-OV bin in correlated hopping. Default True.
        cross_K_frac (float, optional): Fraction of M to choose K=⌊cross_K_frac*M⌋ cross OV edges. Default 0.5.
        cross_degree_cap (int, optional): Degree cap per spatial orbital in S_cross. Default 2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        s_frac: float = 0.25,
        use_third_J_distance: bool = False,
        include_next_pair_bin: bool = False,
        include_next_OV_in_ch: bool = True,
        cross_K_frac: float = 0.5,
        cross_degree_cap: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Fundamental counts
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # use active spin-orbitals/electrons when available
        try:
            n_spin = self.hamiltonian.get_active_spin_orbitals()
            if not isinstance(n_spin, int) or n_spin <= 0:
                n_spin = self.hamiltonian.get_spin_orbitals()
        except Exception:
            n_spin = self.hamiltonian.get_spin_orbitals()
        try:
            n_e = self.hamiltonian.get_active_electrons()
            if not isinstance(n_e, int) or n_e <= 0:
                n_e = self.hamiltonian.get_electrons()
        except Exception:
            n_e = self.hamiltonian.get_electrons()

        # Ensure consistency
        self.n_spin_orbitals: int = max(0, min(self.n_qubits, n_spin))
        self.n_electrons: int = max(0, min(self.n_spin_orbitals, n_e))

        # Spatial orbital count
        self.M: int = self.n_spin_orbitals // 2

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.s_frac: float = float(s_frac)
        self.use_third_J_distance: bool = bool(use_third_J_distance)
        self.include_next_pair_bin: bool = bool(include_next_pair_bin)
        self.include_next_OV_in_ch: bool = bool(include_next_OV_in_ch)
        self.cross_K_frac: float = max(0.0, float(cross_K_frac))
        self.cross_degree_cap: int = max(1, int(cross_degree_cap))

        # Prepare HF reference bitstring (Jordan–Wigner ordering, fill lowest spin-orbitals)
        self.hf_state = [1 if i < self.n_electrons else 0 for i in range(self.n_spin_orbitals)]

        # Build OV partition (closed-shell heuristic): occupied spatial pairs, then virtuals
        self.n_occ_pairs: int = min(self.M, self.n_electrons // 2)
        self.O_spatial: List[int] = list(range(self.n_occ_pairs))
        self.V_spatial: List[int] = list(range(self.n_occ_pairs, self.M))

        # Build OV-alternating ring order by interleaving O and V; append leftovers if unbalanced
        self.ring_order: List[int] = self._build_ov_interleaved_ring(self.O_spatial, self.V_spatial)
        self.ring_pos: Dict[int, int] = {p: idx for idx, p in enumerate(self.ring_order)}

        # Ring OV edges (cycle edges that are OV)
        self.ring_edges_ov, self.ring_edges_ov_even, self.ring_edges_ov_odd = self._build_ring_edges_ov()

        # Skip-OV edges: connect index i to i+3 (mod M), keep OV only; split into even/odd
        self.skip_edges_even, self.skip_edges_odd = self._build_skip_ov_edges()

        # Distance bins for J (spin-summed ZZ) by ring distance
        self.J_distances: List[int] = [1, 2]
        if self.use_third_J_distance and self.M >= 6:
            self.J_distances.append(3)
        self.J_pairs_by_distance: Dict[int, List[Tuple[int, int]]] = self._pairs_by_ring_distance(self.J_distances)

        # Distance bins for J_pair (four-Z on pairs) - by default only distance 1
        self.Jpair_distances: List[int] = [1]
        self.Jpair_pairs_by_distance: Dict[int, List[Tuple[int, int]]] = self._pairs_by_ring_distance(
            self.Jpair_distances
        )

        # Pair-double hops bins (OV only)
        self.pair2_bins: List[List[Tuple[int, int]]] = []
        self.pair2_bins.append(self._unique_edge_list(self.ring_edges_ov))
        if self.include_next_pair_bin:
            # add next-OV bin via skip edges union
            next_ov_edges = self._unique_edge_list(self.skip_edges_even + self.skip_edges_odd)
            if len(next_ov_edges) > 0:
                self.pair2_bins.append(next_ov_edges)

        # Correlated hopping bins (OV only): adjacent_OV then next_OV (optional)
        self.ch_bins: List[List[Tuple[int, int]]] = []
        self.ch_bins.append(self._unique_edge_list(self.ring_edges_ov))
        if self.include_next_OV_in_ch:
            next_ov_edges = self._unique_edge_list(self.skip_edges_even + self.skip_edges_odd)
            if len(next_ov_edges) > 0:
                self.ch_bins.append(next_ov_edges)

        # Star ME hubs: choose far-separated O and V hubs
        self.hub_O, self.hub_V = self._choose_star_hubs()
        self.star_edges_O_to_V: List[Tuple[int, int]] = [(self.hub_O, v) for v in self.V_spatial]
        self.star_edges_V_to_O: List[Tuple[int, int]] = [(self.hub_V, o) for o in self.O_spatial]
        self.star_edges_all: List[Tuple[int, int]] = self._unique_edge_list(
            self.star_edges_O_to_V + self.star_edges_V_to_O
        )

        # Cross OV edges S_cross (exclude ring/skip/star), greedy by largest ring distance, degree capped
        exclude_edges = set(self._unique_edge_list(self.ring_edges_ov + self.skip_edges_even + self.skip_edges_odd + self.star_edges_all))
        self.cross_edges: List[Tuple[int, int]] = self._build_cross_edges(
            K=max(0, int(self.cross_K_frac * self.M)), exclude=exclude_edges
        )
        # Layer cross edges into disjoint matchings
        self.cross_layers: List[List[Tuple[int, int]]] = self._edge_layers(self.cross_edges)

        # Parameter counting per block
        phi_count = self.M
        lambda_count = len(self.J_distances)
        chi_count = len(self.Jpair_distances)
        gamma_ring_count = len(self.ring_edges_ov)
        gamma2_count = 2
        alpha_count = 2
        delta_count = 1
        theta_count = len(self.pair2_bins)
        kappa_count = len(self.ch_bins)

        self._counts_per_block = {
            "phi": phi_count,
            "lambda": lambda_count,
            "chi": chi_count,
            "gamma_ring": gamma_ring_count,
            "gamma2": gamma2_count,
            "alpha": alpha_count,
            "delta": delta_count,
            "theta": theta_count,
            "kappa": kappa_count,
        }
        self._params_per_block = (
            phi_count
            + lambda_count
            + chi_count
            + gamma_ring_count
            + gamma2_count
            + alpha_count
            + delta_count
            + theta_count
            + kappa_count
        )

        # Total number of trainable parameters
        self.n_params: int = self.L * self._params_per_block

    # ----------------------------- Utility builders -----------------------------

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _build_ov_interleaved_ring(self, O: List[int], V: List[int]) -> List[int]:
        ring: List[int] = []
        m = min(len(O), len(V))
        for i in range(m):
            ring.append(O[i])
            ring.append(V[i])
        # append leftovers (if unbalanced)
        if len(O) > m:
            ring.extend(O[m:])
        if len(V) > m:
            ring.extend(V[m:])
        # ensure ring has length M (fallback to sequential if needed)
        if len(ring) != self.M:
            ring = list(range(self.M))
        return ring

    def _is_ov(self, p: int, q: int) -> bool:
        p_in_O = p in self.O_spatial
        q_in_O = q in self.O_spatial
        return p_in_O != q_in_O

    def _build_ring_edges_ov(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
        edges: List[Tuple[int, int]] = []
        edges_even: List[Tuple[int, int]] = []
        edges_odd: List[Tuple[int, int]] = []
        if self.M <= 1:
            return edges, edges_even, edges_odd
        for i in range(self.M):
            p = self.ring_order[i]
            q = self.ring_order[(i + 1) % self.M]
            if self._is_ov(p, q):
                e = (min(p, q), max(p, q))
                edges.append(e)
                if i % 2 == 0:
                    edges_even.append(e)
                else:
                    edges_odd.append(e)
        # deduplicate in case of unbalanced ring
        edges = self._unique_edge_list(edges)
        edges_even = [e for e in edges_even if e in set(edges)]
        edges_odd = [e for e in edges_odd if e in set(edges)]
        return edges, edges_even, edges_odd

    def _build_skip_ov_edges(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even_list: List[Tuple[int, int]] = []
        odd_list: List[Tuple[int, int]] = []
        if self.M == 0:
            return even_list, odd_list
        for i in range(self.M):
            p = self.ring_order[i]
            q = self.ring_order[(i + 3) % self.M]
            if self._is_ov(p, q):
                e = (min(p, q), max(p, q))
                if i % 2 == 0:
                    even_list.append(e)
                else:
                    odd_list.append(e)
        even_list = self._unique_edge_list(even_list)
        odd_list = self._unique_edge_list(odd_list)
        return even_list, odd_list

    def _ring_distance(self, p: int, q: int) -> int:
        if p == q or self.M == 0:
            return 0
        ip = self.ring_pos[p]
        iq = self.ring_pos[q]
        d = abs(ip - iq)
        return min(d, self.M - d)

    def _pairs_by_ring_distance(self, distances: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        pairs: Dict[int, List[Tuple[int, int]]] = {d: [] for d in distances}
        for i in range(self.M):
            for j in range(i + 1, self.M):
                p = self.ring_order[i]
                q = self.ring_order[j]
                d = self._ring_distance(p, q)
                if d in pairs:
                    pairs[d].append((p, q))
        return pairs

    def _unique_edge_list(self, edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        s = set()
        out: List[Tuple[int, int]] = []
        for (p, q) in edges:
            e = (min(p, q), max(p, q))
            if e not in s:
                s.add(e)
                out.append(e)
        return out

    def _choose_star_hubs(self) -> Tuple[int, int]:
        # Choose an O hub and a V hub maximally separated on the ring
        if len(self.O_spatial) == 0 or len(self.V_spatial) == 0:
            return (0 if self.M > 0 else 0, 0 if self.M > 0 else 0)
        # Take first O along ring
        O_positions = [idx for idx, p in enumerate(self.ring_order) if p in self.O_spatial]
        V_positions = [idx for idx, p in enumerate(self.ring_order) if p in self.V_spatial]
        hO_pos = O_positions[0]
        # choose V pos that maximizes ring distance from hO_pos
        best_V_pos = V_positions[0]
        best_dist = -1
        for vp in V_positions:
            d = min(abs(vp - hO_pos), self.M - abs(vp - hO_pos))
            if d > best_dist:
                best_dist = d
                best_V_pos = vp
        return self.ring_order[hO_pos], self.ring_order[best_V_pos]

    def _build_cross_edges(self, K: int, exclude: set) -> List[Tuple[int, int]]:
        candidates: List[Tuple[int, int]] = []
        for o in self.O_spatial:
            for v in self.V_spatial:
                e = (min(o, v), max(o, v))
                if e in exclude:
                    continue
                candidates.append(e)
        # sort by descending ring distance
        candidates = list(set(candidates))
        candidates.sort(key=lambda e: self._ring_distance(e[0], e[1]), reverse=True)
        deg: Dict[int, int] = {p: 0 for p in range(self.M)}
        out: List[Tuple[int, int]] = []
        for e in candidates:
            p, q = e
            if deg[p] >= self.cross_degree_cap or deg[q] >= self.cross_degree_cap:
                continue
            out.append(e)
            deg[p] += 1
            deg[q] += 1
            if len(out) >= K:
                break
        return out

    def _edge_layers(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        remaining = edges[:]
        layers: List[List[Tuple[int, int]]] = []
        while remaining:
            used = set()
            layer: List[Tuple[int, int]] = []
            new_remaining: List[Tuple[int, int]] = []
            for (p, q) in remaining:
                if (p not in used) and (q not in used):
                    layer.append((p, q))
                    used.add(p)
                    used.add(q)
                else:
                    new_remaining.append((p, q))
            layers.append(layer)
            remaining = new_remaining
        return layers

    # ----------------------------- Gate application helpers -----------------------------

    def _apply_Dz(self, phi: List[float]) -> None:
        # D_z: per spatial orbital, apply RZ on both alpha and beta
        for p in range(self.M):
            a = self._alpha(p)
            b = self._beta(p)
            if a < self.n_spin_orbitals:
                qml.RZ(phi=phi[p], wires=a)
            if b < self.n_spin_orbitals:
                qml.RZ(phi=phi[p], wires=b)

    def _apply_J(self, lambdas: List[float], scale: float = 1.0) -> None:
        # J: spin-summed ZZ by ring distance bins: for each (p,q) in bin d
        # apply ZZ on (pα,qα),(pα,qβ),(pβ,qα),(pβ,qβ) with phi = (scale*λ_d)/2
        for idx_d, d in enumerate(self.J_distances):
            lam = lambdas[idx_d]
            phi = scale * lam / 2.0
            for (p, q) in self.J_pairs_by_distance.get(d, []):
                pa, pb = self._alpha(p), self._beta(p)
                qa, qb = self._alpha(q), self._beta(q)
                if pa < self.n_spin_orbitals and qa < self.n_spin_orbitals:
                    qml.IsingZZ(phi=phi, wires=[pa, qa])
                if pa < self.n_spin_orbitals and qb < self.n_spin_orbitals:
                    qml.IsingZZ(phi=phi, wires=[pa, qb])
                if pb < self.n_spin_orbitals and qa < self.n_spin_orbitals:
                    qml.IsingZZ(phi=phi, wires=[pb, qa])
                if pb < self.n_spin_orbitals and qb < self.n_spin_orbitals:
                    qml.IsingZZ(phi=phi, wires=[pb, qb])

    def _apply_Jpair(self, chis: List[float]) -> None:
        # Tail four-Z on pair-pair distances
        for idx_d, d in enumerate(self.Jpair_distances):
            chi = chis[idx_d]
            theta = 2.0 * chi  # PauliRot: exp(-i theta/2 P) -> theta=2*chi
            for (p, q) in self.Jpair_pairs_by_distance.get(d, []):
                pa, pb = self._alpha(p), self._beta(p)
                qa, qb = self._alpha(q), self._beta(q)
                wires = [pa, pb, qa, qb]
                if max(wires) < self.n_spin_orbitals:
                    qml.PauliRot(theta=theta, pauli_word="ZZZZ", wires=wires)

    def _apply_gem_edges(self, edges: List[Tuple[int, int]], gamma: float) -> None:
        # Geminal XY on each OV edge for alpha and beta channels
        phi = -2.0 * gamma  # IsingXY: exp(i phi/4 (XX+YY))
        for (p, q) in edges:
            pa, pb = self._alpha(p), self._beta(p)
            qa, qb = self._alpha(q), self._beta(q)
            if pa < self.n_spin_orbitals and qa < self.n_spin_orbitals:
                qml.IsingXY(phi=phi, wires=[pa, qa])
            if pb < self.n_spin_orbitals and qb < self.n_spin_orbitals:
                qml.IsingXY(phi=phi, wires=[pb, qb])

    def _apply_pair2_bins(self, thetas: List[float], scale: float = 1.0) -> None:
        # Seniority-zero double excitations on OV bins
        for b_idx, edges in enumerate(self.pair2_bins):
            theta = scale * thetas[b_idx]
            for (p, q) in edges:
                wires1 = [self._alpha(p), self._beta(p)]
                wires2 = [self._alpha(q), self._beta(q)]
                if max(wires1 + wires2) < self.n_spin_orbitals:
                    qml.FermionicDoubleExcitation(weight=theta, wires1=wires1, wires2=wires2)

    def _apply_ch_bins(self, kappas: List[float], scale: float = 1.0) -> None:
        # Correlated hopping: sum of (XX+YY)⊗ZZ on alpha with Z on beta, and beta with Z on alpha
        for b_idx, edges in enumerate(self.ch_bins):
            kappa = scale * kappas[b_idx]
            theta = kappa  # since PauliRot(theta) -> exp(-i theta/2 P)
            for (p, q) in edges:
                pa, pb = self._alpha(p), self._beta(p)
                qa, qb = self._alpha(q), self._beta(q)
                if max([pa, pb, qa, qb]) >= self.n_spin_orbitals:
                    continue
                # alpha-channel XY with beta Z controls
                qml.PauliRot(theta=theta, pauli_word="XXZZ", wires=[pa, qa, pb, qb])
                qml.PauliRot(theta=theta, pauli_word="YYZZ", wires=[pa, qa, pb, qb])
                # beta-channel XY with alpha Z controls
                qml.PauliRot(theta=theta, pauli_word="ZZXX", wires=[pa, qa, pb, qb])
                qml.PauliRot(theta=theta, pauli_word="ZZYY", wires=[pa, qa, pb, qb])

    def _apply_star(self, alpha_O: float, alpha_V: float) -> None:
        # U_star^OV: hub_O->all V with alpha_O; hub_V->all O with alpha_V
        if self.M == 0:
            return
        if len(self.V_spatial) > 0:
            self._apply_gem_edges([(self.hub_O, v) for v in self.V_spatial], gamma=alpha_O)
        if len(self.O_spatial) > 0:
            self._apply_gem_edges([(self.hub_V, o) for o in self.O_spatial], gamma=alpha_V)

    def _apply_starME(self, alpha_O: float, alpha_V: float, lambdas: List[float], outer_scale: float = 1.0) -> None:
        # Star micro-echo: U_star(α/2) · J(λ_s/2) · U_star(-α) · J(λ_s/2) · U_star(α/2)
        # with λ_s = s_frac * λ. Apply an outer scale (for the surrounding 1/2 echo factor).
        a_half = 0.5 * alpha_O * outer_scale
        v_half = 0.5 * alpha_V * outer_scale
        self._apply_star(alpha_O=a_half, alpha_V=v_half)
        self._apply_J(lambdas=[self.s_frac * lam for lam in lambdas], scale=0.5)
        self._apply_star(alpha_O=-alpha_O * outer_scale, alpha_V=-alpha_V * outer_scale)
        self._apply_J(lambdas=[self.s_frac * lam for lam in lambdas], scale=0.5)
        self._apply_star(alpha_O=a_half, alpha_V=v_half)

    def _apply_cross_layers(self, delta: float) -> None:
        # Cross OV booster over edge layers (disjoint matchings)
        # Avoid tracing-time truth evaluation on autodiff scalars
        if isinstance(delta, (float, int)) and delta == 0.0:
            return
        phi = -2.0 * delta
        for layer in self.cross_layers:
            for (p, q) in layer:
                pa, pb = self._alpha(p), self._beta(p)
                qa, qb = self._alpha(q), self._beta(q)
                if pa < self.n_spin_orbitals and qa < self.n_spin_orbitals:
                    qml.IsingXY(phi=phi, wires=[pa, qa])
                if pb < self.n_spin_orbitals and qb < self.n_spin_orbitals:
                    qml.IsingXY(phi=phi, wires=[pb, qb])

    # ----------------------------- Parameter slicing -----------------------------

    def _slice_block_params(self, params: qml.numpy.ndarray, block: int) -> Dict[str, object]:
        base = block * self._params_per_block
        idx = base
        # order must match counting in __init__
        phi = [params[idx + i] for i in range(self._counts_per_block["phi"])]
        idx += self._counts_per_block["phi"]
        lam = [params[idx + i] for i in range(self._counts_per_block["lambda"])]
        idx += self._counts_per_block["lambda"]
        chi = [params[idx + i] for i in range(self._counts_per_block["chi"])]
        idx += self._counts_per_block["chi"]
        gamma_ring = [params[idx + i] for i in range(self._counts_per_block["gamma_ring"])]
        idx += self._counts_per_block["gamma_ring"]
        gamma2_e = params[idx + 0] if self._counts_per_block["gamma2"] >= 1 else 0.0
        gamma2_o = params[idx + 1] if self._counts_per_block["gamma2"] >= 2 else 0.0
        idx += self._counts_per_block["gamma2"]
        alpha_O = params[idx + 0] if self._counts_per_block["alpha"] >= 1 else 0.0
        alpha_V = params[idx + 1] if self._counts_per_block["alpha"] >= 2 else 0.0
        idx += self._counts_per_block["alpha"]
        delta = params[idx] if self._counts_per_block["delta"] == 1 else 0.0
        idx += self._counts_per_block["delta"]
        thetas = [params[idx + i] for i in range(self._counts_per_block["theta"])]
        idx += self._counts_per_block["theta"]
        kappas = [params[idx + i] for i in range(self._counts_per_block["kappa"])]
        # idx += self._counts_per_block["kappa"]  # not used further
        return {
            "phi": phi,
            "lambda": lam,
            "chi": chi,
            "gamma_ring": gamma_ring,
            "gamma2": (gamma2_e, gamma2_o),
            "alpha": (alpha_O, alpha_V),
            "delta": delta,
            "theta": thetas,
            "kappa": kappas,
        }

    # ----------------------------- Circuit -----------------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the GRing-OVS2StarME-XR-OnlyOV-SJtail ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of shape (n_params,).
                The parameter ordering is per-block and determined in __init__.
        """
        # Prepare RHF reference
        if self.n_spin_orbitals > 0:
            qml.BasisState(state=self.hf_state, wires=list(range(self.n_spin_orbitals)))

        # Apply L echo blocks
        for l in range(self.L):
            pblock = self._slice_block_params(params=params, block=l)

            # D_z(φ)
            self._apply_Dz(phi=pblock["phi"])  # per spatial orbital

            # J(λ/4)
            self._apply_J(lambdas=pblock["lambda"], scale=0.25)

            # First half echo bracket
            # 1) 1/2 U_pair2^OV(θ)
            self._apply_pair2_bins(thetas=pblock["theta"], scale=0.5)
            # 2) 1/2 U_gem^ring_OV(γ) (even then odd matchings)
            # use per-edge gamma with half-angle
            # map ring edge order to pblock["gamma_ring"] order
            if len(self.ring_edges_ov) > 0:
                # build mapping from edge to its gamma index
                edge_to_gamma: Dict[Tuple[int, int], float] = {
                    self.ring_edges_ov[i]: pblock["gamma_ring"][i] for i in range(len(self.ring_edges_ov))
                }
                # even matching
                for (p, q) in self.ring_edges_ov_even:
                    g = 0.5 * edge_to_gamma[(p, q)]
                    self._apply_gem_edges(edges=[(p, q)], gamma=g)
                # odd matching
                for (p, q) in self.ring_edges_ov_odd:
                    g = 0.5 * edge_to_gamma[(p, q)]
                    self._apply_gem_edges(edges=[(p, q)], gamma=g)
            # 3) 1/2 U_ch^OV(κ)
            self._apply_ch_bins(kappas=pblock["kappa"], scale=0.5)
            # 4) 1/2 U_gem^skipOV(γ2) with two shared angles for even/odd sets
            g2e, g2o = pblock["gamma2"]
            if len(self.skip_edges_even) > 0:
                self._apply_gem_edges(edges=self.skip_edges_even, gamma=0.5 * g2e)
            if len(self.skip_edges_odd) > 0:
                self._apply_gem_edges(edges=self.skip_edges_odd, gamma=0.5 * g2o)
            # 5) 1/2 U_starME^OV(α; λ_s) (scale the whole micro-echo by 1/2)
            aO, aV = pblock["alpha"]
            self._apply_starME(alpha_O=aO, alpha_V=aV, lambdas=pblock["lambda"], outer_scale=0.5)
            # 6) 1/2 U_cross^OV(δ)
            self._apply_cross_layers(delta=0.5 * pblock["delta"])

            # J(λ/2)
            self._apply_J(lambdas=pblock["lambda"], scale=0.5)

            # Second half echo bracket (reverse order)
            # 6) 1/2 U_cross^OV(δ)
            self._apply_cross_layers(delta=0.5 * pblock["delta"])
            # 5) 1/2 U_starME^OV(α; λ_s)
            self._apply_starME(alpha_O=aO, alpha_V=aV, lambdas=pblock["lambda"], outer_scale=0.5)
            # 4) 1/2 U_gem^skipOV(γ2)
            if len(self.skip_edges_even) > 0:
                self._apply_gem_edges(edges=self.skip_edges_even, gamma=0.5 * g2e)
            if len(self.skip_edges_odd) > 0:
                self._apply_gem_edges(edges=self.skip_edges_odd, gamma=0.5 * g2o)
            # 3) 1/2 U_ch^OV(κ)
            self._apply_ch_bins(kappas=pblock["kappa"], scale=0.5)
            # 2) 1/2 U_gem^ring_OV(γ) (odd then even to symmetrize)
            if len(self.ring_edges_ov) > 0:
                edge_to_gamma = {self.ring_edges_ov[i]: pblock["gamma_ring"][i] for i in range(len(self.ring_edges_ov))}
                for (p, q) in self.ring_edges_ov_odd:
                    g = 0.5 * edge_to_gamma[(p, q)]
                    self._apply_gem_edges(edges=[(p, q)], gamma=g)
                for (p, q) in self.ring_edges_ov_even:
                    g = 0.5 * edge_to_gamma[(p, q)]
                    self._apply_gem_edges(edges=[(p, q)], gamma=g)
            # 1) 1/2 U_pair2^OV(θ)
            self._apply_pair2_bins(thetas=pblock["theta"], scale=0.5)

            # J(λ/4)
            self._apply_J(lambdas=pblock["lambda"], scale=0.25)

            # J_pair(χ)
            self._apply_Jpair(chis=pblock["chi"])