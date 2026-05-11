from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class StarGaussianBackboneRefined(BaseVQEAnsatz):
    """Star-Gaussian Backbone + Fully-Untied L1 + Alternating-Stir Diagonals +
    Asymmetric Sandwich Micro-Layers (binned) + Brickwork d=1–3 + Dual Mini-Layer Pair-Hopping (refined).

    Fixed-topology, size-adaptive ansatz implementing:
      V = U_bridges · [∏_{ℓ=2}^{L_sand} U_sand^{(ℓ)}] · U_PD^{alt-stir} · U_pair2 · U_pair1
          · U_J^{alt-stir} · U_BW(d=1..3) · U_L1_full · U_G^{★} · U_ref

    All gates preserve particle number and S_z.

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian (only get_* methods are used)

        d_max (int, optional): per-orbital degree cap for E_CAS. Default: 3
        include_d2 (bool, optional): include d=2 brickwork. Default: True
        include_d3 (bool, optional): include d=3 brickwork. Default: True
        K_star (Optional[int], optional): number of star neighbors. If None, set to min(m-1, 6). Default: None
        bins (Optional[int], optional): number of bins B for sandwiches/PD. If None, B = clip(round(sqrt(m)/2), [2,6]). Default: None
        L_sand (Optional[int], optional): total sandwich layers count (≥2). If None, set by gap heuristic to 2 or 3. Default: None
        K_ref (Optional[int], optional): number of reference single-excitation seeds. If None, K_ref=min(ceil(m/6), 10). Default: None
        K_pair1 (Optional[int], optional): number of pair-hopping terms in layer 1. If None, K_pair1=min(3, ceil(m/4)). Default: None
        K_pair2 (Optional[int], optional): number of pair-hopping terms in layer 2. If None, K_pair2=min(2, ceil(m/5)). Default: None
        include_bridges (bool, optional): include long-range bridge Givens layer. Default: False
        eps_scale (float, optional): scale for stirred conjugations ε, ε'. Default: 1.0
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        d_max: int = 3,
        include_d2: bool = True,
        include_d3: bool = True,
        K_star: Optional[int] = None,
        bins: Optional[int] = None,
        L_sand: Optional[int] = None,
        K_ref: Optional[int] = None,
        K_pair1: Optional[int] = None,
        K_pair2: Optional[int] = None,
        include_bridges: bool = False,
        eps_scale: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes using allowed getters only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()
        try:
            m_active = self.hamiltonian.get_active_spin_orbitals()
            if not isinstance(m_active, int) or m_active <= 0:
                m_active = self.n_qubits
        except Exception:
            m_active = self.n_qubits

        # Basic hyperparameters
        self.d_max: int = max(1, min(int(d_max), max(1, self.n_qubits - 1)))
        self.include_d2: bool = bool(include_d2)
        self.include_d3: bool = bool(include_d3)
        self.include_bridges: bool = bool(include_bridges)
        self.eps_scale: float = float(eps_scale)

        # Derived defaults per idea
        # Occupation ratio as a proxy for gap and frontier character
        occ_ratio = self.n_electrons / float(max(1, self.n_qubits))
        delta_eff = max(0.15, abs(0.5 - occ_ratio) + 0.2)

        self.K_star: int = (
            min(max(0, m_active - 1), 6) if K_star is None else max(0, min(int(K_star), max(0, self.n_qubits - 1)))
        )
        self.B: int = (
            max(2, min(6, int(round(math.sqrt(max(1, m_active)) / 2.0)))) if bins is None else max(2, min(6, int(bins)))
        )
        # L_sand in {2,3} typical; choose 3 when delta small
        if L_sand is None:
            self.L_sand: int = 3 if delta_eff < 0.5 else 2
        else:
            self.L_sand = max(2, int(L_sand))
        self.L_extra: int = max(0, self.L_sand - 1)  # layers beyond L1

        self.K_ref: int = (
            min(math.ceil(m_active / 6.0), 10) if K_ref is None else max(0, int(K_ref))
        )
        self.K_pair1: int = (
            min(3, math.ceil(m_active / 4.0)) if K_pair1 is None else max(0, int(K_pair1))
        )
        self.K_pair2: int = (
            min(2, math.ceil(m_active / 5.0)) if K_pair2 is None else max(0, int(K_pair2))
        )

        # Prepare HF reference bit flips
        self.hf_occ_wires: List[int] = list(range(max(0, min(self.n_electrons, self.n_qubits))))

        # Build topology: star edges, CAS edges, bins, matchings, brickwork, bridges, pairs
        self._build_topology()

        # Reference seeding pairs near Fermi and small seeds
        self.ref_excitations: List[Tuple[int, int]] = self._pick_ref_excitations(self.K_ref)
        xi_mag = max(0.01, min(0.06, 0.03 * (1.0 + 0.5 * (0.5 - occ_ratio))))
        self.xi_seeds: List[float] = [xi_mag for _ in self.ref_excitations]

        # Star Gaussian seeds (added as constant offsets to trainable shared params)
        chi_star_seed = max(0.02, min(0.06, 0.03 * (1.0 + (0.5 - occ_ratio))))
        self.chi_star_seed: float = chi_star_seed
        self.chi_star_ext_seed: float = 0.5 * chi_star_seed

        # L1 directed seeds on edges crossing HF boundary
        self.theta1_seeds: List[float] = [0.0 for _ in self.E_CAS]
        cross_idxs = [k for k, (p, q) in enumerate(self.E_CAS) if (p < self.n_electrons <= q)]
        cross_idxs = sorted(cross_idxs, key=lambda k: self.E_CAS[k][1] - self.E_CAS[k][0])
        for k in cross_idxs[: min(4, len(cross_idxs))]:
            self.theta1_seeds[k] = 0.015

        # Stir amplitudes ε, ε' (alternating-stir)
        base_eps = max(0.005, min(0.05, 0.02))
        self.eps_stir: float = self.eps_scale * base_eps
        self.epsp_stir: float = self.eps_scale * (0.8 * base_eps)

        # Parameter indexing
        self._build_param_indexing()

    # --------------------------- Topology helpers ---------------------------
    def _choose_star_center(self) -> int:
        if self.n_qubits <= 0:
            return 0
        if self.n_electrons > 0:
            return min(self.n_qubits - 1, max(0, self.n_electrons - 1))
        return self.n_qubits // 2

    def _star_neighbors(self, c: int, K: int) -> List[int]:
        nbrs: List[int] = []
        if K <= 0 or self.n_qubits <= 1:
            return nbrs
        step = 1
        while len(nbrs) < K and (c - step >= 0 or c + step < self.n_qubits):
            if c - step >= 0:
                nbrs.append(c - step)
                if len(nbrs) >= K:
                    break
            if c + step < self.n_qubits:
                nbrs.append(c + step)
            step += 1
        return nbrs[:K]

    def _build_matchings(self, edges: List[Tuple[int, int]]) -> List[List[int]]:
        # Greedy edge coloring into matchings of disjoint edges (indices into edges)
        remaining = list(range(len(edges)))
        matchings: List[List[int]] = []
        while remaining:
            used: set = set()
            this_match: List[int] = []
            next_remaining: List[int] = []
            for idx in remaining:
                u, v = edges[idx]
                if (u not in used) and (v not in used):
                    this_match.append(idx)
                    used.add(u)
                    used.add(v)
                else:
                    next_remaining.append(idx)
            matchings.append(this_match)
            remaining = next_remaining
            if not this_match:
                break
        return matchings

    def _pairs_by_region(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Pair adjacent wires into (2k,2k+1)
        pairs = [(2 * k, 2 * k + 1) for k in range(self.n_qubits // 2) if 2 * k + 1 < self.n_qubits]
        occ_pairs = [pr for pr in pairs if pr[1] < self.n_electrons]
        virt_pairs = [pr for pr in pairs if pr[0] >= self.n_electrons]
        return occ_pairs, virt_pairs

    def _build_topology(self) -> None:
        n = self.n_qubits
        # Star backbone
        self.c_star: int = self._choose_star_center()
        star_nbrs = self._star_neighbors(self.c_star, self.K_star)
        self.star_edges: List[Tuple[int, int]] = [(min(self.c_star, q), max(self.c_star, q)) for q in star_nbrs]
        # star extension: chain among neighbors (by sorted index)
        nbrs_sorted = sorted(star_nbrs)
        self.star_ext_edges: List[Tuple[int, int]] = [
            (nbrs_sorted[i], nbrs_sorted[i + 1]) for i in range(max(0, len(nbrs_sorted) - 1))
        ]

        # E_CAS with degree cap d_max per source p -> next neighbors
        edges: List[Tuple[int, int]] = []
        for p in range(n):
            cnt = 0
            for dq in range(1, n - p):
                q = p + dq
                edges.append((p, q))
                cnt += 1
                if cnt >= self.d_max:
                    break
        self.E_CAS: List[Tuple[int, int]] = edges

        # Bin assignment B by rank of 1/(distance)
        weights = [1.0 / float((q - p)) for (p, q) in self.E_CAS] if self.E_CAS else []
        order = sorted(range(len(weights)), key=lambda i: weights[i])
        self.edge_bin: List[int] = [0 for _ in self.E_CAS]
        if len(weights) > 0:
            for rank, idx in enumerate(order):
                b = min(self.B - 1, int(rank * self.B / len(weights)))
                self.edge_bin[idx] = b
        else:
            self.B = max(2, self.B)

        # Matchings for alternating-stir (on E_CAS indices)
        self.matchings: List[List[int]] = self._build_matchings(self.E_CAS)
        self.matching_signs: List[int] = [1 if (m % 2 == 0) else -1 for m in range(len(self.matchings))]

        # Brickwork sets
        self.bw1_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, n - 1, 2)]
        self.bw1_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, n - 1, 2)]
        self.bw2: List[Tuple[int, int]] = [(i, i + 2) for i in range(0, n - 2)] if self.include_d2 else []
        self.bw3: List[Tuple[int, int]] = [(i, i + 3) for i in range(0, n - 3)] if self.include_d3 else []

        # Bridges (long-range)
        self.bridges_edges: List[Tuple[int, int]] = []
        if self.include_bridges:
            half = n // 2
            for i in range(half):
                j = i + half
                if j < n:
                    self.bridges_edges.append((i, j))

        # Pair-hopping sets S1 and S2
        occ_pairs, virt_pairs = self._pairs_by_region()
        max_pairs = min(len(occ_pairs), len(virt_pairs))
        k1 = min(self.K_pair1, max_pairs)
        k2 = min(self.K_pair2, max(0, max_pairs - k1))
        self.pairs_S1: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
            (occ_pairs[i], virt_pairs[i]) for i in range(k1)
        ]
        self.pairs_S2: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
            (occ_pairs[i + k1], virt_pairs[i + k1]) for i in range(k2)
        ]

    # ---------------------- Parameter indexing ----------------------
    def _build_param_indexing(self) -> None:
        idx = 0
        # Star shared parameters
        self.idx_star_main: Optional[int] = None
        self.idx_star_ext: Optional[int] = None
        if len(self.star_edges) > 0:
            self.idx_star_main = idx
            idx += 1
        if len(self.star_ext_edges) > 0:
            self.idx_star_ext = idx
            idx += 1

        # L1 full: theta1 and lambda1 (untied per edge)
        E = len(self.E_CAS)
        self.idx_theta1: List[int] = list(range(idx, idx + E))
        idx += E
        self.idx_lambda1: List[int] = list(range(idx, idx + E))
        idx += E

        # Brickwork shared angles
        self.idx_bw: Dict[str, Optional[int]] = {"d1": None, "d2": None, "d3": None}
        self.idx_bw["d1"] = idx
        idx += 1
        if self.include_d2 and len(self.bw2) > 0:
            self.idx_bw["d2"] = idx
            idx += 1
        if self.include_d3 and len(self.bw3) > 0:
            self.idx_bw["d3"] = idx
            idx += 1

        # Pair-hopping layers
        self.idx_kappa1: List[int] = list(range(idx, idx + len(self.pairs_S1)))
        idx += len(self.pairs_S1)
        self.idx_kappa2: List[int] = list(range(idx, idx + len(self.pairs_S2)))
        idx += len(self.pairs_S2)

        # PD bin couplings
        self.idx_eta: List[int] = list(range(idx, idx + self.B))
        idx += self.B

        # Sandwich layers (binned): for ell in 2..L_sand
        self.idx_sand: List[Dict[str, List[int]]] = []
        for _ in range(self.L_extra):
            idx_map = {
                "thetaA": list(range(idx, idx + self.B)),
                "lambda": list(range(idx + self.B, idx + 2 * self.B)),
                "thetaB": list(range(idx + 2 * self.B, idx + 3 * self.B)),
            }
            idx += 3 * self.B
            self.idx_sand.append(idx_map)

        # Bridges
        self.idx_bridges: Optional[int] = None
        if self.include_bridges and len(self.bridges_edges) > 0:
            self.idx_bridges = idx
            idx += 1

        self.n_params = idx

    # ---------------------- Gate helpers ----------------------
    @staticmethod
    def _apply_FSE(angle: float, p: int, q: int) -> None:
        a, b = (p, q) if p <= q else (q, p)
        qml.FermionicSingleExcitation(weight=angle, wires=list(range(a, b + 1)))

    # ---------------------- Circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # HF reference
        for w in self.hf_occ_wires:
            qml.PauliX(wires=w)

        # U_ref: small fixed seeds near Fermi
        for (i, a), xi in zip(self.ref_excitations, self.xi_seeds):
            self._apply_FSE(angle=xi, p=i, q=a)

        # U_G^{★}: star backbone with shared trainable angles + small seeds
        if self.idx_star_main is not None:
            chi_main = params[self.idx_star_main] + self.chi_star_seed
            for (p, q) in self.star_edges:
                self._apply_FSE(angle=chi_main, p=p, q=q)
        if self.idx_star_ext is not None:
            chi_ext = params[self.idx_star_ext] + self.chi_star_ext_seed
            for (p, q) in self.star_ext_edges:
                self._apply_FSE(angle=chi_ext, p=p, q=q)

        # U_L1_full: untied single-exchange per CAS edge and ZZ-Jastrow per edge
        for k, (p, q) in enumerate(self.E_CAS):
            theta = params[self.idx_theta1[k]] + self.theta1_seeds[k]
            self._apply_FSE(angle=theta, p=p, q=q)
        for k, (p, q) in enumerate(self.E_CAS):
            lam = params[self.idx_lambda1[k]]
            qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[p, q])

        # U_BW(d=1..3)
        th1 = params[self.idx_bw["d1"]] if self.idx_bw["d1"] is not None else None
        if th1 is not None:
            for (p, q) in self.bw1_even:
                self._apply_FSE(angle=th1, p=p, q=q)
            for (p, q) in self.bw1_odd:
                self._apply_FSE(angle=th1, p=p, q=q)
        if self.idx_bw["d2"] is not None:
            th2 = params[self.idx_bw["d2"]]
            for (p, q) in self.bw2:
                self._apply_FSE(angle=th2, p=p, q=q)
        if self.idx_bw["d3"] is not None:
            th3 = params[self.idx_bw["d3"]]
            for (p, q) in self.bw3:
                self._apply_FSE(angle=th3, p=p, q=q)

        # U_J^{alt-stir}: alternating-sign stirred Jastrow using lambda1 per edge
        if abs(self.eps_stir) > 0.0:
            for m_idx, match in enumerate(self.matchings):
                sigma = self.matching_signs[m_idx]
                for e_idx in match:
                    p, q = self.E_CAS[e_idx]
                    self._apply_FSE(angle=sigma * self.eps_stir, p=p, q=q)
                    lam = params[self.idx_lambda1[e_idx]]
                    qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[p, q])
                    self._apply_FSE(angle=-sigma * self.eps_stir, p=p, q=q)

        # U_pair1
        for j, ((i0, i1), (a0, a1)) in enumerate(self.pairs_S1):
            kappa = params[self.idx_kappa1[j]]
            qml.FermionicDoubleExcitation(weight=kappa, wires1=[i0, i1], wires2=[a0, a1])

        # U_pair2
        for j, ((i0, i1), (a0, a1)) in enumerate(self.pairs_S2):
            kappa = params[self.idx_kappa2[j]]
            qml.FermionicDoubleExcitation(weight=kappa, wires1=[i0, i1], wires2=[a0, a1])

        # U_PD^{alt-stir}: bin-parameterized ZZ with alternating stir
        if abs(self.epsp_stir) > 0.0:
            for m_idx, match in enumerate(self.matchings):
                sigma = self.matching_signs[m_idx]
                for e_idx in match:
                    p, q = self.E_CAS[e_idx]
                    b = self.edge_bin[e_idx]
                    eta_b = params[self.idx_eta[b]]
                    self._apply_FSE(angle=sigma * self.epsp_stir, p=p, q=q)
                    qml.PauliRot(theta=eta_b, pauli_word="ZZ", wires=[p, q])
                    self._apply_FSE(angle=-sigma * self.epsp_stir, p=p, q=q)

        # Sandwich micro-layers (binned), ℓ = 2..L_sand
        for ell in range(self.L_extra):
            idx_map = self.idx_sand[ell]
            for b in range(self.B):
                thA = params[idx_map["thetaA"][b]]
                lam = params[idx_map["lambda"][b]]
                thB = params[idx_map["thetaB"][b]]
                for e_idx, (p, q) in enumerate(self.E_CAS):
                    if self.edge_bin[e_idx] != b:
                        continue
                    self._apply_FSE(angle=thA, p=p, q=q)
                    qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[p, q])
                    self._apply_FSE(angle=thB, p=p, q=q)

        # Optional bridges
        if self.idx_bridges is not None:
            phi = params[self.idx_bridges]
            for (p, q) in self.bridges_edges:
                self._apply_FSE(angle=phi, p=p, q=q)

    # ---------------------- Small utilities ----------------------
    def _pick_ref_excitations(self, count: int) -> List[Tuple[int, int]]:
        if count <= 0 or self.n_electrons <= 0 or self.n_electrons >= self.n_qubits:
            return []
        occ_candidates = list(range(max(0, self.n_electrons - min(3, self.n_electrons)), self.n_electrons))
        virt_candidates = list(range(self.n_electrons, min(self.n_qubits, self.n_electrons + 3)))
        pairs: List[Tuple[int, int]] = []
        for i in occ_candidates:
            for a in virt_candidates:
                if i < a:
                    pairs.append((i, a))
        return pairs[:count]
