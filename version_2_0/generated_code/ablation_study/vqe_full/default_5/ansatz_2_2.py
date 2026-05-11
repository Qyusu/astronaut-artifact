from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SNLRXJPCPDAnsatz(BaseVQEAnsatz):
    """Swap-Network Compiled LRXJ with Projected Corrections and Pair-Doubles (SN-LRXJ-PCPD).

    Features
    - Hybrid tiled qubit mapping (default) with optional initial reordering via FermionicSWAPs.
    - Swap-network (FSN) schedule for same-spin XY couplings using shared parameters (low-rank + bins + grouped corrections).
    - Density-density ZZ couplings with shared parameters and grouped longer-range corrections.
    - Pair-doubles (double excitations) on selected contiguous pairs (shared count G, one angle per PD).
    - On-site cross-spin ZZ penalty per spatial orbital.
    - Hartree-Fock state preparation (optional, default True).

    Parameterization per layer (independent of qubit count):
      P_layer = 2R + D + G + 1 + M_xy + M_zz
    where R ~ O(log n), D ~ O(log n), G ~ O(log n), and M_xy, M_zz are small constants.

    Args:
        device: backend device
        hamiltonian: MolecularHamiltonian
        layers (int, optional): number of layers L. Defaults to 2.
        mapping (str, optional): qubit layout; one of {"contig", "interleaved", "hybrid"}. Defaults to "hybrid".
        tile_width (int, optional): tile size for hybrid mapping. Defaults to 4.
        use_initial_reordering (bool, optional): apply one-time reordering to the target mapping. Defaults to True.
        fsn_use_swaps (bool, optional): include FermionicSWAPs to realize full FSN adjacency. Defaults to True.
        include_xy (bool, optional): enable XY sector. Defaults to True.
        include_zz (bool, optional): enable ZZ sector. Defaults to True.
        include_pd (bool, optional): enable pair-doubles sector. Defaults to True.
        include_onsite (bool, optional): include on-site ZZ penalty. Defaults to True.
        m_xy (int, optional): number of grouped XY correction modes M_xy. Defaults to 2.
        m_zz (int, optional): number of grouped ZZ correction modes M_zz. Defaults to 1.
        prepare_hf (bool, optional): prepare HF reference. Defaults to True.

    Notes:
        - This ansatz adapts to any Hamiltonian size using only allowed MolecularHamiltonian getters.
        - Parameters passed to circuit(params) are not reassigned; they are accessed by index.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        mapping: str = "hybrid",
        tile_width: int = 4,
        use_initial_reordering: bool = True,
        fsn_use_swaps: bool = True,
        include_xy: bool = True,
        include_zz: bool = True,
        include_pd: bool = True,
        include_onsite: bool = True,
        m_xy: int = 2,
        m_zz: int = 1,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed methods only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_so = 0
        try:
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            pass
        if n_so <= 0:
            try:
                n_so = int(self.hamiltonian.get_spin_orbitals())
            except Exception:
                n_so = self.n_qubits
        self.n_spin_orbitals: int = max(0, min(self.n_qubits, n_so))
        self.n_spatial: int = self.n_spin_orbitals // 2

        ne = 0
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            pass
        if ne <= 0:
            ne = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(ne, self.n_spin_orbitals))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.mapping: str = mapping.lower()
        if self.mapping not in {"contig", "interleaved", "hybrid"}:
            self.mapping = "hybrid"
        self.tile_width: int = max(1, int(tile_width))
        self.use_initial_reordering: bool = bool(use_initial_reordering)
        self.fsn_use_swaps: bool = bool(fsn_use_swaps)
        self.include_xy: bool = bool(include_xy)
        self.include_zz: bool = bool(include_zz)
        self.include_pd: bool = bool(include_pd)
        self.include_onsite: bool = bool(include_onsite)
        self.m_xy: int = max(0, int(m_xy))
        self.m_zz: int = max(0, int(m_zz))
        self.prepare_hf: bool = bool(prepare_hf)

        # Size-adaptive shared parameter counts (high-accuracy defaults per design)
        def ceil_log2(x: int) -> int:
            import math
            return 0 if x <= 1 else int(math.ceil(math.log2(x)))

        n = max(1, self.n_spatial)
        R = min(n, 2 * ceil_log2(n))  # low-rank factors per sector
        D = min(5, ceil_log2(n))       # distance bins for XY offsets
        G = min(8, ceil_log2(n))       # number of pair-doubles
        self.R: int = R
        self.D: int = max(1, D)
        self.G: int = max(0, G)

        # Predefine pair-doubles edges (contiguous tiling, even/odd interleaved to spread coverage)
        self.pd_edges: List[Tuple[int, int]] = self._select_pd_edges(self.G)

        # Grouped correction edge sets by distance for XY/ZZ
        self.xy_group_edges: List[List[Tuple[int, int]]] = []
        for m in range(self.m_xy):
            d = m + 1  # distances 1,2,...
            edges = [(p, p + d) for p in range(max(0, self.n_spatial - d))]
            self.xy_group_edges.append(edges)
        self.zz_base_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.n_spatial - 1))]
        self.zz_group_edges: List[List[Tuple[int, int]]] = []
        for m in range(self.m_zz):
            d = m + 2  # ZZ groups start at distance 2 by default
            edges = [(p, p + d) for p in range(max(0, self.n_spatial - d))]
            self.zz_group_edges.append(edges)

        # Total trainable parameters
        p_layer = 0
        if self.include_xy:
            p_layer += 2 * self.R  # betas (XY) + alphas (ZZ) counted separately below; keep structure explicit
            p_layer += self.D      # XY bin offsets
            p_layer += self.m_xy   # grouped XY corrections
        else:
            # keep indexing structure consistent even if sector disabled
            p_layer += 0
        if self.include_zz:
            p_layer += self.R      # ZZ low-rank alphas
            p_layer += self.m_zz   # grouped ZZ corrections
        if self.include_pd:
            p_layer += len(self.pd_edges)  # G
        if self.include_onsite:
            p_layer += 1  # eta

        # Note: above counts: betas (R), alphas (R), deltas (D), G, 1, M_xy, M_zz
        # To match formula P_layer = 2R + D + G + 1 + M_xy + M_zz when both XY and ZZ enabled
        if self.include_xy and self.include_zz:
            # Adjust to ensure 2R when both active
            p_layer = (2 * self.R) + (self.D if self.include_xy else 0) + (len(self.pd_edges) if self.include_pd else 0) \
                      + (1 if self.include_onsite else 0) + (self.m_xy if self.include_xy else 0) + (self.m_zz if self.include_zz else 0)

        self.p_layer: int = p_layer
        self.n_params = self.layers * self.p_layer

    # ------------------------ helpers: mapping and selection ------------------------
    def _select_pd_edges(self, G: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_spatial <= 1 or G <= 0:
            return edges
        # even pattern
        for p in range(0, self.n_spatial - 1, 2):
            edges.append((p, p + 1))
        # odd pattern if needed
        if len(edges) < G:
            for p in range(1, self.n_spatial - 1, 2):
                edges.append((p, p + 1))
        return edges[:G]

    def _target_spinorbital_order(self) -> List[Tuple[str, int]]:
        """Build target spin-orbital order tokens [('a',p) or ('b',p)] for initial reordering."""
        n = self.n_spatial
        order: List[Tuple[str, int]] = []
        if self.mapping == "contig":
            order = [("a", p) for p in range(n)] + [("b", p) for p in range(n)]
        elif self.mapping == "interleaved":
            for p in range(n):
                order.append(("a", p))
                order.append(("b", p))
        else:  # hybrid tiled
            t = max(1, min(self.tile_width, n))
            for start in range(0, n, t):
                block = list(range(start, min(start + t, n)))
                for p in block:
                    order.append(("a", p))
                for p in block:
                    order.append(("b", p))
        return order

    # ------------------------ helpers: effective weights ------------------------
    def _dist(self, u: int, v: int) -> int:
        return abs(u - v)

    def _bin_index(self, u: int, v: int) -> int:
        d = max(1, self._dist(u, v))
        # logarithmic bins up to D
        import math
        b = int(math.floor(math.log2(d))) if d > 0 else 0
        return min(self.D - 1, max(0, b))

    def _W_xy(self, k: int, u: int, v: int) -> float:
        # Smooth distance-based low-rank feature
        n = max(1, self.n_spatial)
        d = self._dist(u, v)
        return qml.numpy.cos(qml.numpy.pi * (k + 1) * d / (n + 1.0)) / qml.numpy.sqrt(1.0 + d)

    def _W_zz(self, k: int, p: int, q: int) -> float:
        n = max(1, self.n_spatial)
        d = self._dist(p, q)
        return qml.numpy.cos(qml.numpy.pi * (k + 1) * d / (n + 1.0)) / (1.0 + d)

    def _C_xy_m(self, m: int, u: int, v: int) -> float:
        # Distance-binned correction; nonzero only for designated group edges
        d = self._dist(u, v)
        target_d = m + 1
        if d != target_d:
            return 0.0
        return 1.0 / (1.0 + d)

    def _C_zz_m(self, m: int, p: int, q: int) -> float:
        d = self._dist(p, q)
        target_d = m + 2  # groups start at distance 2
        if d != target_d:
            return 0.0
        return 1.0 / (1.0 + d)

    # ------------------------ helpers: wire bookkeeping ------------------------
    def _init_loc_maps(self) -> Tuple[Dict[Tuple[str, int], int], List[Tuple[str, int]]]:
        """Initialize location maps for spin orbitals.
        Returns (loc, order_by_wire):
          - loc[(spin, p)] -> current wire index
          - order_by_wire[wire] -> token (spin, p)
        Start from contiguous alpha|beta physical ordering.
        """
        loc: Dict[Tuple[str, int], int] = {}
        order_by_wire: List[Tuple[str, int]] = []
        # physical wires 0..(2n-1)
        for p in range(self.n_spatial):
            loc[("a", p)] = p
            order_by_wire.append(("a", p))
        for p in range(self.n_spatial):
            loc[("b", p)] = self.n_spatial + p
            order_by_wire.append(("b", p))
        return loc, order_by_wire

    def _apply_reordering(self, target: List[Tuple[str, int]], loc: Dict[Tuple[str, int], int], order_by_wire: List[Tuple[str, int]]) -> None:
        """Apply adjacent FermionicSWAPs to permute current order_by_wire to target ordering."""
        # Simple insertion-sort like adjacent swaps
        n_w = len(order_by_wire)
        for i in range(min(n_w, len(target))):
            desired = target[i]
            # Find current position of desired token
            j = None
            for pos in range(i, n_w):
                if order_by_wire[pos] == desired:
                    j = pos
                    break
            if j is None:
                continue
            # Bubble down to i
            while j > i:
                wL = j - 1
                wR = j
                wire_L = wL
                wire_R = wR
                # apply fSWAP on these adjacent wires
                qml.FermionicSWAP(phi=qml.numpy.pi, wires=[wire_L, wire_R])
                # update bookkeeping: tokens at wires wL and wR are swapped
                tok_L = order_by_wire[wL]
                tok_R = order_by_wire[wR]
                order_by_wire[wL], order_by_wire[wR] = tok_R, tok_L
                loc[tok_L] = wire_R
                loc[tok_R] = wire_L
                j -= 1

    # ------------------------ HF preparation ------------------------
    def _prepare_hf(self) -> None:
        if not self.prepare_hf:
            return
        n_so = self.n_spin_orbitals
        if n_so <= 0:
            return
        occ = [0] * n_so
        # Closed-shell preference: fill alpha then beta evenly across spatial orbitals
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons // 2
        for p in range(min(n_alpha, self.n_spatial)):
            occ[p] = 1  # alpha in contiguous A|B layout initially
        for p in range(min(n_beta, self.n_spatial)):
            occ[self.n_spatial + p] = 1  # beta block
        qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=range(n_so))

    # ------------------------ effective angles ------------------------
    def _theta_eff(self, u: int, v: int, betas: List, deltas: List, lam_xy: List) -> qml.numpy.ndarray:
        # Sum_k beta_k W_xy + delta_bin + sum_m lambda_xy[m] C_xy_m
        val = 0.0
        for k in range(self.R):
            val = val + betas[k] * self._W_xy(k, u, v)
        b = self._bin_index(u, v)
        val = val + deltas[b]
        for m in range(self.m_xy):
            if self.m_xy > 0:
                val = val + lam_xy[m] * self._C_xy_m(m, u, v)
        return val

    def _gamma_eff(self, p: int, q: int, alphas: List, lam_zz: List) -> qml.numpy.ndarray:
        # Sum_k alpha_k W_zz + sum_m lambda_zz[m] C_zz_m
        val = 0.0
        for k in range(self.R):
            val = val + alphas[k] * self._W_zz(k, p, q)
        for m in range(self.m_zz):
            if self.m_zz > 0:
                val = val + lam_zz[m] * self._C_zz_m(m, p, q)
        return val

    # ------------------------ core gates ------------------------
    def _apply_xy_pair(self, u: int, v: int, loc: Dict[Tuple[str, int], int], theta: qml.numpy.ndarray) -> None:
        if u == v:
            return
        # Implement fractional iSWAP via equivalent XY interaction using IsingXX/IsingYY rotations
        # Target: ISWAP**(2*theta/pi) ≡ XY(2*theta) up to a global phase (device-friendly on lightning.qubit)
        phi_xy = 2.0 * theta
        # alpha channel
        qa_u = loc[("a", u)]
        qa_v = loc[("a", v)]
        qml.IsingXX(phi_xy, wires=[qa_u, qa_v])
        qml.IsingYY(phi_xy, wires=[qa_u, qa_v])
        # beta channel
        qb_u = loc[("b", u)]
        qb_v = loc[("b", v)]
        qml.IsingXX(phi_xy, wires=[qb_u, qb_v])
        qml.IsingYY(phi_xy, wires=[qb_u, qb_v])

    def _apply_swap_pair(self, u: int, v: int, loc: Dict[Tuple[str, int], int]) -> None:
        if u == v:
            return
        # alpha
        qa_u = loc[("a", u)]
        qa_v = loc[("a", v)]
        qml.FermionicSWAP(phi=qml.numpy.pi, wires=[qa_u, qa_v])
        # update map
        loc[("a", u)], loc[("a", v)] = qa_v, qa_u
        # beta
        qb_u = loc[("b", u)]
        qb_v = loc[("b", v)]
        qml.FermionicSWAP(phi=qml.numpy.pi, wires=[qb_u, qb_v])
        loc[("b", u)], loc[("b", v)] = qb_v, qb_u

    def _apply_zz_pair(self, p: int, q: int, loc: Dict[Tuple[str, int], int], gamma: qml.numpy.ndarray) -> None:
        if p == q:
            return
        phi = -2.0 * gamma
        qa_p, qb_p = loc[("a", p)], loc[("b", p)]
        qa_q, qb_q = loc[("a", q)], loc[("b", q)]
        qml.IsingZZ(phi=phi, wires=[qa_p, qa_q])
        qml.IsingZZ(phi=phi, wires=[qa_p, qb_q])
        qml.IsingZZ(phi=phi, wires=[qb_p, qa_q])
        qml.IsingZZ(phi=phi, wires=[qb_p, qb_q])

    def _apply_pd(self, p: int, q: int, loc: Dict[Tuple[str, int], int], kappa: qml.numpy.ndarray) -> None:
        if p == q:
            return
        phi = -2.0 * kappa
        qa_p, qb_p = loc[("a", p)], loc[("b", p)]
        qa_q, qb_q = loc[("a", q)], loc[("b", q)]
        qml.DoubleExcitation(phi=phi, wires=[qa_p, qb_p, qa_q, qb_q])

    def _apply_onsite(self, eta: qml.numpy.ndarray, loc: Dict[Tuple[str, int], int]) -> None:
        phi = -2.0 * eta
        for p in range(self.n_spatial):
            qa, qb = loc[("a", p)], loc[("b", p)]
            qml.IsingZZ(phi=phi, wires=[qa, qb])

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Prepare HF reference state
        self._prepare_hf()

        if self.n_spatial <= 0:
            return

        # Initialize wire location maps (contiguous A|B physical layout)
        loc, order_by_wire = self._init_loc_maps()

        # Optional one-time mapping reordering to target mapping
        if self.use_initial_reordering:
            target_order = self._target_spinorbital_order()
            self._apply_reordering(target=target_order, loc=loc, order_by_wire=order_by_wire)

        # Layered ansatz
        idx = 0
        for _ in range(self.layers):
            # Parse layer parameters in fixed order
            # XY sector low-rank (betas) and ZZ sector low-rank (alphas)
            betas: List[qml.numpy.ndarray] = []
            alphas: List[qml.numpy.ndarray] = []
            if self.include_xy:
                betas = [params[idx + i] for i in range(self.R)]
                idx += self.R
            if self.include_zz:
                alphas = [params[idx + i] for i in range(self.R)]
                idx += self.R
            # XY bin offsets
            deltas: List[qml.numpy.ndarray] = []
            if self.include_xy:
                deltas = [params[idx + i] for i in range(self.D)]
                idx += self.D
            # Pair-doubles angles
            kappa_list: List[qml.numpy.ndarray] = []
            if self.include_pd:
                for _g in range(len(self.pd_edges)):
                    kappa_list.append(params[idx])
                    idx += 1
            # On-site ZZ
            eta = None
            if self.include_onsite:
                eta = params[idx]
                idx += 1
            # Grouped corrections
            lam_xy: List[qml.numpy.ndarray] = []
            lam_zz: List[qml.numpy.ndarray] = []
            if self.include_xy:
                lam_xy = [params[idx + i] for i in range(self.m_xy)]
                idx += self.m_xy
            if self.include_zz:
                lam_zz = [params[idx + i] for i in range(self.m_zz)]
                idx += self.m_zz

            # FSN schedule for XY (same-spin), parameters shared via theta_eff
            if self.include_xy and self.n_spatial > 1:
                # Logical chains (spatial indices) for alpha and beta
                chain = list(range(self.n_spatial))
                steps = self.n_spatial - 1
                for s in range(steps):
                    start = s % 2
                    # pairs over logical neighbors (disjoint)
                    pair_positions = [(i, i + 1) for i in range(start, self.n_spatial - 1, 2)]
                    # Apply XY on pairs
                    for (i, j) in pair_positions:
                        u, v = chain[i], chain[j]
                        theta = self._theta_eff(u=u, v=v, betas=betas, deltas=deltas, lam_xy=lam_xy)
                        self._apply_xy_pair(u=u, v=v, loc=loc, theta=theta)
                    # Swap to rotate the network, if enabled
                    if self.fsn_use_swaps:
                        for (i, j) in pair_positions:
                            u, v = chain[i], chain[j]
                            # physical swap of modes
                            self._apply_swap_pair(u=u, v=v, loc=loc)
                            # logical swap in chain order
                            chain[i], chain[j] = chain[j], chain[i]

            # ZZ sector: base nearest-neighbor and grouped distances
            if self.include_zz:
                # union of edges: base + groups
                edges_set: List[Tuple[int, int]] = []
                edges_set.extend(self.zz_base_edges)
                for edges in self.zz_group_edges:
                    edges_set.extend(edges)
                # Deduplicate (list is small)
                seen = set()
                unique_edges: List[Tuple[int, int]] = []
                for (p, q) in edges_set:
                    e = (p, q) if p < q else (q, p)
                    if e not in seen:
                        seen.add(e)
                        unique_edges.append(e)
                for (p, q) in unique_edges:
                    gamma = self._gamma_eff(p=p, q=q, alphas=alphas, lam_zz=lam_zz)
                    self._apply_zz_pair(p=p, q=q, loc=loc, gamma=gamma)

            # Pair-doubles
            if self.include_pd and len(self.pd_edges) > 0:
                for g, (p, q) in enumerate(self.pd_edges):
                    self._apply_pd(p=p, q=q, loc=loc, kappa=kappa_list[g])

            # On-site ZZ penalty
            if self.include_onsite and eta is not None:
                self._apply_onsite(eta=eta, loc=loc)

        # Done. No measurements here.
