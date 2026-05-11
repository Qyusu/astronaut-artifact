from typing import cast, List, Tuple, Optional, Dict

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PaGEXJ(BaseVQEAnsatz):
    """Paired-Geminal Exchange + Sparse Jastrow (PaGEX-J) ansatz.

    Design highlights
    - Geminal pair-exchange blocks (seniority-zero): shared XX+YY rotations across both spin channels
      for selected occupied-virtual spatial-orbital pairs, with on-site ZZ phase per pair.
    - Sparse Jastrow phases (ZZ) on a selected set of edges with magnitude-binned parameter sharing.
    - Optional intra-spin backflow (XX+YY) on a sparse brickwork.
    - Optional on-site single-qubit Z phases (RZ) per spin sector (shared), enabled by default.

    Hyperparameters are chosen to be qubit-agnostic and automatically determined from the Hamiltonian sizes.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian object
        layers (int, optional): number of repeating layers L. Defaults to 2.
        s_max (Optional[int], optional): max number of spatial orbitals in the active window around the Fermi level.
            Defaults to None, which sets s_max = min(12, ceil(0.3 * M)), where M is the number of (active) spatial orbitals.
        k_pair (int, optional): for each selected occupied spatial orbital i, number of closest virtuals a to pair-exchange with.
            Defaults to 2.
        k_jastrow (int, optional): number of ZZ neighbors per selected wire. Defaults to 3.
        jastrow_bins (int, optional): number of magnitude bins for Jastrow parameter sharing. Defaults to 3.
        share_jastrow_bins (bool, optional): share a single parameter per bin per layer (scaled by normalized weights).
            Defaults to True.
        include_backflow (bool, optional): include intra-spin backflow Givens (XX+YY) edges. Defaults to True.
        k_backflow (int, optional): number of backflow neighbors per wire within each spin sector. Defaults to 1.
        include_gamma (bool, optional): include shared on-site Z phases per spin sector. Defaults to True.
        share_gamma_per_spin (bool, optional): if True, use one gamma for alpha and one for beta per layer. Defaults to True.

    Note:
        - The ansatz prepares a closed-shell HF reference by default (with a simple greedy filling if odd-electron).
        - Parameter initialization is handled by the optimization workflow; this class only defines the circuit structure.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        s_max: Optional[int] = None,
        k_pair: int = 2,
        k_jastrow: int = 3,
        jastrow_bins: int = 3,
        share_jastrow_bins: bool = True,
        include_backflow: bool = True,
        k_backflow: int = 1,
        include_gamma: bool = True,
        share_gamma_per_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes from Hamiltonian (use active space if provided, otherwise full)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_so_active: int = self.hamiltonian.get_active_spin_orbitals()
        if n_so_active and n_so_active > 0:
            n_spin_orbitals = n_so_active
        else:
            n_spin_orbitals = self.hamiltonian.get_spin_orbitals()
            if not n_spin_orbitals or n_spin_orbitals <= 0:
                # fall back to device size if Hamiltonian reports nothing
                n_spin_orbitals = self.n_qubits
        n_spatial = max(1, n_spin_orbitals // 2)

        n_elec_active: int = self.hamiltonian.get_active_electrons()
        if not n_elec_active or n_elec_active <= 0:
            n_elec = self.hamiltonian.get_electrons()
        else:
            n_elec = n_elec_active
        n_elec = max(0, int(n_elec))

        # Default spatial window size around Fermi level
        if s_max is None:
            s_max = min(12, math.ceil(0.3 * n_spatial)) if n_spatial > 0 else 1
            s_max = max(2, s_max)
        self.layers: int = max(1, int(layers))
        self.k_pair: int = max(0, int(k_pair))
        self.k_jastrow: int = max(0, int(k_jastrow))
        self.jastrow_bins: int = max(1, int(jastrow_bins))
        self.share_jastrow_bins: bool = bool(share_jastrow_bins)
        self.include_backflow: bool = bool(include_backflow)
        self.k_backflow: int = max(0, int(k_backflow))
        self.include_gamma: bool = bool(include_gamma)
        self.share_gamma_per_spin: bool = bool(share_gamma_per_spin)

        # Select a spatial window centered at the HOMO/LUMO boundary
        n_occ_spatial = n_elec // 2
        occ_avail = min(n_occ_spatial, n_spatial)
        vir_avail = max(0, n_spatial - occ_avail)
        # split window roughly half occupied, half virtual
        occ_pick = min(occ_avail, math.ceil(s_max / 2))
        vir_pick = min(vir_avail, max(0, s_max - occ_pick))
        # if not enough virtuals, take more occupied (and vice versa)
        if occ_pick + vir_pick < s_max:
            extra = s_max - (occ_pick + vir_pick)
            if vir_avail - vir_pick >= extra:
                vir_pick += extra
            else:
                occ_pick += min(extra, occ_avail - occ_pick)
        occ_start = max(0, occ_avail - occ_pick)
        occ_sel = list(range(occ_start, occ_avail))
        vir_sel = list(range(occ_avail, occ_avail + vir_pick))
        # final selected spatial orbitals
        self.sel_spatial: List[int] = sorted(set(occ_sel + vir_sel))
        if len(self.sel_spatial) == 0:
            # fallback: at least include one spatial orbital if empty
            self.sel_spatial = [min(0, n_spatial - 1)] if n_spatial > 0 else [0]
        # map to selected wires (alpha=2s, beta=2s+1)
        self.sel_wires: List[int] = []
        for s in self.sel_spatial:
            up, dn = 2 * s, 2 * s + 1
            if up < self.n_qubits:
                self.sel_wires.append(up)
            if dn < self.n_qubits:
                self.sel_wires.append(dn)
        self.sel_wires = sorted(set(self.sel_wires))

        # Build HF bitstring (greedy closed-shell filling, then one extra alpha if odd)
        self.hf_state: np.ndarray = np.zeros(self.n_qubits, dtype=int)
        # fill spatial orbitals from s=0 upward
        to_place = n_elec
        for s in range(n_spatial):
            if to_place >= 2:
                up, dn = 2 * s, 2 * s + 1
                if up < self.n_qubits:
                    self.hf_state[up] = 1
                if dn < self.n_qubits:
                    self.hf_state[dn] = 1
                to_place -= 2
            elif to_place == 1:
                up = 2 * s
                if up < self.n_qubits:
                    self.hf_state[up] = 1
                to_place -= 1
            if to_place <= 0:
                break

        # Helper mappings
        def wires_of_spatial(sidx: int) -> Tuple[int, int]:
            return 2 * sidx, 2 * sidx + 1

        # 1) Pair-selection graph (occupied -> virtual) within selected window
        occ_in_sel = [s for s in self.sel_spatial if s < n_occ_spatial]
        vir_in_sel = [s for s in self.sel_spatial if s >= n_occ_spatial]
        pair_edges_spatial: List[Tuple[int, int]] = []
        for i in occ_in_sel:
            # choose closest virtuals by |i-a|
            ordered_virtuals = sorted(vir_in_sel, key=lambda a: abs(i - a))
            take = ordered_virtuals[: self.k_pair] if self.k_pair > 0 else []
            for a in take:
                pair_edges_spatial.append((i, a))
        # deduplicate
        pair_edges_spatial = list(dict.fromkeys(pair_edges_spatial))

        # Partition pair edges into disjoint matchings (avoid wire conflicts)
        def pair_edge_wires(edge: Tuple[int, int]) -> Tuple[int, int, int, int]:
            i, a = edge
            iu, idn = wires_of_spatial(i)
            au, adn = wires_of_spatial(a)
            return iu, idn, au, adn

        def build_matchings(edges: List, wires_getter) -> List[List]:
            matchings: List[List] = []
            for e in edges:
                ewires = set(wires_getter(e))
                placed = False
                for m in matchings:
                    mwires = set()
                    for me in m:
                        mwires.update(wires_getter(me))
                    if ewires.isdisjoint(mwires):
                        m.append(e)
                        placed = True
                        break
                if not placed:
                    matchings.append([e])
            return matchings

        self.pair_edges_spatial: List[Tuple[int, int]] = pair_edges_spatial
        self.pair_matchings: List[List[Tuple[int, int]]] = build_matchings(pair_edges_spatial, pair_edge_wires)

        # 2) Sparse Jastrow edges on selected wires
        # Score by proximity in spatial index; exclude on-site (same spatial)
        def spatial_of_wire(w: int) -> int:
            return w // 2

        def jastrow_score(p: int, q: int) -> float:
            sp, sq = spatial_of_wire(p), spatial_of_wire(q)
            d = abs(sp - sq)
            # closer orbitals get larger weight
            return 1.0 / (1.0 + float(d))

        # top-k_jastrow neighbors per node
        jastrow_edges_set: set = set()
        for p in self.sel_wires:
            candidates = [q for q in self.sel_wires if q != p and spatial_of_wire(q) != spatial_of_wire(p)]
            if len(candidates) == 0:
                continue
            candidates = sorted(candidates, key=lambda q: (-jastrow_score(p, q), abs(p - q)))
            take = candidates[: self.k_jastrow] if self.k_jastrow > 0 else []
            for q in take:
                a, b = (p, q) if p < q else (q, p)
                jastrow_edges_set.add((a, b))
        self.jastrow_edges: List[Tuple[int, int]] = sorted(list(jastrow_edges_set))

        # normalized weights and binning
        if len(self.jastrow_edges) > 0:
            raw_scores = np.array([jastrow_score(p, q) for (p, q) in self.jastrow_edges], dtype=float)
            smin, smax = float(raw_scores.min()), float(raw_scores.max())
            eps = 1e-12
            wnorm = (raw_scores - smin) / (max(eps, smax - smin))
            # center around moderate scale to improve trainability
            wnorm = 0.5 * (wnorm + 1e-1)
            self.jastrow_weights: List[float] = [float(x) for x in wnorm]
            # assign bins by quantiles
            if self.jastrow_bins > 1:
                quantiles = [np.quantile(wnorm, q) for q in np.linspace(0.0, 1.0, self.jastrow_bins + 1)]
                bins_idx: List[int] = []
                for w in wnorm:
                    # find bin
                    bidx = 0
                    while bidx < self.jastrow_bins and w > quantiles[bidx + 1] + 1e-12:
                        bidx += 1
                    bins_idx.append(min(bidx, self.jastrow_bins - 1))
                self.jastrow_bins_idx: List[int] = bins_idx
            else:
                self.jastrow_bins_idx = [0 for _ in self.jastrow_edges]
        else:
            self.jastrow_weights = []
            self.jastrow_bins_idx = []

        # Schedule Jastrow edges into disjoint matchings
        def zz_edge_wires(e: Tuple[int, int]) -> Tuple[int, int]:
            return e[0], e[1]

        self.jastrow_matchings: List[List[Tuple[int, int]]] = build_matchings(self.jastrow_edges, zz_edge_wires)

        # 3) Backflow edges (intra-spin), optional
        backflow_edges_set: set = set()
        if self.include_backflow and self.k_backflow > 0:
            alpha_wires = sorted([w for w in self.sel_wires if w % 2 == 0])
            beta_wires = sorted([w for w in self.sel_wires if w % 2 == 1])

            def add_backflow_for_sector(ws: List[int]) -> None:
                for p in ws:
                    candidates = [q for q in ws if q != p]
                    if len(candidates) == 0:
                        continue
                    # nearest by spatial distance, then by wire distance
                    candidates = sorted(candidates, key=lambda q: (abs(spatial_of_wire(p) - spatial_of_wire(q)), abs(p - q)))
                    take = candidates[: self.k_backflow]
                    for q in take:
                        a, b = (p, q) if p < q else (q, p)
                        backflow_edges_set.add((a, b))

            add_backflow_for_sector(alpha_wires)
            add_backflow_for_sector(beta_wires)

        self.backflow_edges: List[Tuple[int, int]] = sorted(list(backflow_edges_set))
        self.backflow_matchings: List[List[Tuple[int, int]]] = build_matchings(self.backflow_edges, zz_edge_wires)

        # Parameter accounting per layer
        n_pair_params_per_layer = 2 * len(self.pair_edges_spatial)  # theta and phi per pair
        if self.share_jastrow_bins:
            n_jastrow_params_per_layer = self.jastrow_bins if len(self.jastrow_edges) > 0 else 0
        else:
            n_jastrow_params_per_layer = len(self.jastrow_edges)
        n_backflow_params_per_layer = len(self.backflow_edges)
        if self.include_gamma:
            if self.share_gamma_per_spin:
                n_gamma_params_per_layer = 2  # one for alpha, one for beta
            else:
                n_gamma_params_per_layer = len(self.sel_wires)
        else:
            n_gamma_params_per_layer = 0

        self._counts: Dict[str, int] = dict(
            n_pair=len(self.pair_edges_spatial),
            n_jastrow=len(self.jastrow_edges),
            n_backflow=len(self.backflow_edges),
            n_gamma_targets=len(self.sel_wires),
        )
        self._per_layer = dict(
            pair=n_pair_params_per_layer,
            jastrow=n_jastrow_params_per_layer,
            backflow=n_backflow_params_per_layer,
            gamma=n_gamma_params_per_layer,
        )

        self.n_params = self.layers * (
            n_pair_params_per_layer
            + n_jastrow_params_per_layer
            + n_backflow_params_per_layer
            + n_gamma_params_per_layer
        )
        # Ensure at least one parameter to be compatible with external frameworks
        if self.n_params == 0:
            self.n_params = 1

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PaGEX-J ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter array of shape (n_params,).
        """
        # 0) Prepare HF reference state
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        # Short-hands
        pair_edges = self.pair_edges_spatial
        pair_matchings = self.pair_matchings
        j_edges = self.jastrow_edges
        j_weights = self.jastrow_weights
        j_bins_idx = self.jastrow_bins_idx
        j_matchings = self.jastrow_matchings
        bf_edges = self.backflow_edges
        bf_matchings = self.backflow_matchings

        # Parameter traversal
        offset = 0
        for _ in range(self.layers):
            # 1) Geminal pair exchange per matching (XX+YY on both spins) and on-site ZZ phases
            if len(pair_edges) > 0:
                # parameters are stored pair-wise: [theta_{ia}, phi_{ia}] for all pairs
                thetas: List[float] = []
                phis: List[float] = []
                for _edge in pair_edges:
                    thetas.append(params[offset])
                    phis.append(params[offset + 1])
                    offset += 2
                # apply by matchings for shallow depth
                for matching in pair_matchings:
                    for (i, a) in matching:
                        # fetch param by index in full pair_edges list
                        eidx = pair_edges.index((i, a))
                        theta = thetas[eidx]
                        phi = phis[eidx]
                        iu, idn = 2 * i, 2 * i + 1
                        au, adn = 2 * a, 2 * a + 1
                        # XX+YY rotations for both spin sectors (use IsingXY with phi = -2*theta)
                        qml.IsingXY(phi=-2.0 * theta, wires=(iu, au))
                        qml.IsingXY(phi=-2.0 * theta, wires=(idn, adn))
                        # On-site ZZ phases on the two spatial orbitals in the pair
                        if iu < self.n_qubits and idn < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=(iu, idn))
                        if au < self.n_qubits and adn < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=(au, adn))

            # 2) Sparse Jastrow ZZ, with optional bin sharing and normalized weights
            if len(j_edges) > 0:
                if self.share_jastrow_bins:
                    lambdas = [params[offset + b] for b in range(self.jastrow_bins)]
                    offset += self.jastrow_bins
                else:
                    lambdas = []  # per-edge values pulled inline
                # schedule by matchings
                for matching in j_matchings:
                    for (p, q) in matching:
                        if self.share_jastrow_bins:
                            eidx = j_edges.index((p, q))
                            b = j_bins_idx[eidx]
                            lam = lambdas[b] * j_weights[eidx]
                        else:
                            eidx = j_edges.index((p, q))
                            lam = params[offset + eidx]
                        qml.IsingZZ(phi=lam, wires=(p, q))
                if not self.share_jastrow_bins:
                    offset += len(j_edges)

            # 3) Optional intra-spin backflow (XX+YY) on sparse edges
            if len(bf_edges) > 0:
                betas = [params[offset + k] for k in range(len(bf_edges))]
                offset += len(bf_edges)
                for matching in bf_matchings:
                    for (u, v) in matching:
                        eidx = bf_edges.index((u, v))
                        beta = betas[eidx]
                        qml.IsingXY(phi=-2.0 * beta, wires=(u, v))

            # 4) Optional on-site Z phases (shared per spin)
            if self.include_gamma:
                if self.share_gamma_per_spin:
                    gamma_alpha = params[offset]
                    gamma_beta = params[offset + 1]
                    offset += 2
                    # apply to selected spatial orbitals only
                    for s in self.sel_spatial:
                        up, dn = 2 * s, 2 * s + 1
                        if up < self.n_qubits:
                            qml.RZ(phi=gamma_alpha, wires=up)
                        if dn < self.n_qubits:
                            qml.RZ(phi=gamma_beta, wires=dn)
                else:
                    # individual gamma per selected wire
                    for w in self.sel_wires:
                        gamma_w = params[offset]
                        offset += 1
                        qml.RZ(phi=gamma_w, wires=w)
