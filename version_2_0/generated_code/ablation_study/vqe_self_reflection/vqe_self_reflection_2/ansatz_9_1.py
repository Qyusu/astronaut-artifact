from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math


class PSJHK3CDAEXiSEPPTPRC(BaseVQEAnsatz):
    """Per-occupied Star-J preamble + HF-kick, DAEX-dressed 3-cycle, independent Square-Exchange Plaquettes,
    Pair-Tree + Pair-Ring Coupler (PSJ(HK)-3C-DAEX-iSEP-PT+PRC) — final refinement.

    This implementation builds a fixed, locality-biased operator pool once at init and
    applies it layerwise with O(N) parameters per layer. It assumes interleaved spin-wire ordering
    (2k -> alpha, 2k+1 -> beta) across spatial orbitals k.

    Hyperparameters have robust defaults; provide classical diagnostics if available to refine
    selection (omitted here by design; placeholders maintain O(N) scaling and locality).

    Args:
        device: quantum device
        hamiltonian: molecular Hamiltonian (only get_* methods are used)
        L (int | None): number of layers; if None, auto-select in [3,8]
        k_per_occ (int): number of virtual targets per occupied (Top-k), default 2
        use_plaquettes (bool): include independent square-exchange plaquettes
        include_pair_tree (bool): include pair-tree Givens couplers
        include_ring (bool): include pair-ring shared-angle coupler
        include_mixer (bool): include sparse mixer on a subset of singles edges
        include_content_phases (bool): include per-orbital number phases per layer
        include_tree_givens (bool): include additional spatial-orbital Givens chain per layer
        include_pfswap (bool): include two pFSWAP networks per layer (alpha and beta chains)
        seed (int | None): optional seed to deterministically choose edge subsets when ties occur
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        k_per_occ: int = 2,
        use_plaquettes: bool = True,
        include_pair_tree: bool = True,
        include_ring: bool = True,
        include_mixer: bool = True,
        include_content_phases: bool = True,
        include_tree_givens: bool = True,
        include_pfswap: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # basic sizes (only allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        nelec: int = self.hamiltonian.get_electrons()
        self.M: int = max(0, self.n_qubits // 2)  # number of spatial orbitals
        self.occ: int = min(self.M, max(0, nelec // 2))
        self.vir: int = max(0, self.M - self.occ)

        # reproducibility for simple deterministic choices
        self._seed = int(seed) if seed is not None else None

        # diagnostics-based layer count (no 1-RDM; use simple proxy)
        # N_corr proxy: half of min(occ, vir), at least 1 if both nonzero
        N_corr = 0
        if self.occ > 0 and self.vir > 0:
            N_corr = max(1, min(self.occ, self.vir) // 2)
        alpha_L = 0.6
        L_auto = int(math.ceil(1 + alpha_L * N_corr))
        L_auto = max(3, min(8, L_auto))
        self.L: int = int(L_auto if L is None else L)

        # Top-k per occupied (cap by available virtuals)
        self.k_per_occ: int = int(max(1, min(k_per_occ, self.vir)) if self.vir > 0 else 1)

        # feature toggles
        self.use_plaquettes = bool(use_plaquettes)
        self.include_pair_tree = bool(include_pair_tree)
        self.include_ring = bool(include_ring)
        self.include_mixer = bool(include_mixer)
        self.include_content_phases = bool(include_content_phases)
        self.include_tree_givens = bool(include_tree_givens)
        self.include_pfswap = bool(include_pfswap)

        # build selection sets once
        self._build_support_sets()

        # parameter accounting
        self.n_params = self._count_parameters()

    # ------------------------ helpers: set construction ------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _edge_list_topk(self) -> List[Tuple[int, int]]:
        # Deterministic locality-biased edges: each occupied i -> k closest virtuals by index distance
        edges: List[Tuple[int, int]] = []
        if self.occ == 0 or self.vir == 0:
            return edges
        virtuals = list(range(self.occ, self.M))
        for i in range(self.occ):
            # sort virtuals by |a - i'| with i' anchored at occ frontier
            # use a simple near-frontier heuristic
            pairs = [(abs(a - max(self.occ, i)), a) for a in virtuals]
            pairs.sort(key=lambda t: (t[0], t[1]))
            for _, a in pairs[: self.k_per_occ]:
                edges.append((i, a))
        # unique and stable
        seen: set = set()
        uniq: List[Tuple[int, int]] = []
        for e in edges:
            if e not in seen:
                uniq.append(e)
                seen.add(e)
        return uniq

    def _color_into_matchings(self, edges: List[Tuple[int, int]], n_colors: int = 3) -> List[List[Tuple[int, int]]]:
        # Greedy edge coloring into n disjoint matchings (no shared endpoints within a matching)
        matchings: List[List[Tuple[int, int]]] = [[] for _ in range(n_colors)]
        # simple round-robin with conflict checks
        for e_idx, (i, a) in enumerate(edges):
            placed = False
            for c in range(n_colors):
                if all((i != ii and a != aa) for (ii, aa) in matchings[c]):
                    matchings[c].append((i, a))
                    placed = True
                    break
            if not placed:
                # fallback: place in the color with least conflicts (still O(N))
                lengths = [len(m) for m in matchings]
                matchings[lengths.index(min(lengths))].append((i, a))
        return matchings

    def _spectator_map(self) -> Dict[int, int]:
        # DAEX spectator: nearest occupied by index (cyclic)
        spec: Dict[int, int] = {}
        if self.occ == 0:
            return spec
        for i in range(self.occ):
            j = (i + 1) % self.occ
            spec[i] = j
        return spec

    def _build_plaquettes(self, edges: List[Tuple[int, int]]) -> List[Tuple[int, int, int, int]]:
        # Independent 4-orbital disjoint plaquettes built from consecutive non-overlapping edges
        P: List[Tuple[int, int, int, int]] = []
        used_i: set = set()
        used_a: set = set()
        for k in range(0, len(edges) - 1, 1):
            i, a = edges[k]
            j, b = edges[k + 1]
            if i == j or a == b:
                continue
            if i in used_i or j in used_i or a in used_a or b in used_a:
                continue
            P.append((i, a, j, b))
            used_i.update([i, j])
            used_a.update([a, b])
        return P

    def _virtual_chain(self, edges: List[Tuple[int, int]]) -> List[int]:
        # unique virtual targets ordered increasingly
        vs = sorted({a for (_, a) in edges})
        return vs

    def _pair_tree_edges(self, pairs: List[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        # simple path over pair nodes
        if len(pairs) <= 1:
            return []
        E: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for k in range(len(pairs) - 1):
            E.append((pairs[k], pairs[k + 1]))
        return E

    def _mixer_subset(self, edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if not edges:
            return []
        # sparsity fraction rho_m proxy: 0.1 + 0.4 * (N_corr / max(1, M/4))
        N_corr = max(1, min(self.occ, self.vir) // 2) if (self.occ > 0 and self.vir > 0) else 0
        denom = max(1.0, self.M / 4.0)
        rho_m = 0.1 + 0.4 * (float(N_corr) / float(denom)) if N_corr > 0 else 0.1
        rho_m = max(0.1, min(0.5, rho_m))
        m_count = max(1, int(round(rho_m * len(edges))))
        return edges[:m_count]

    def _build_support_sets(self) -> None:
        # edges and matchings for singles backbone
        self.edges: List[Tuple[int, int]] = self._edge_list_topk()
        self.matchings: List[List[Tuple[int, int]]] = self._color_into_matchings(self.edges, 3)
        # DAEX spectator per occupied
        self.spectator_of: Dict[int, int] = self._spectator_map()
        # doubles subset (cap by occ for O(N))
        self.doubles_pairs: List[Tuple[int, int]] = self.edges[: max(0, min(len(self.edges), self.occ))]
        # plaquettes
        self.plaquettes: List[Tuple[int, int, int, int]] = self._build_plaquettes(self.edges) if self.use_plaquettes else []
        # pair-tree
        self.pair_tree: List[Tuple[Tuple[int, int], Tuple[int, int]]] = (
            self._pair_tree_edges(self.edges) if self.include_pair_tree else []
        )
        # ring virtual chain
        self.virt_chain: List[int] = self._virtual_chain(self.edges) if self.include_ring else []
        # sparse mixer subset
        self.mixer_edges: List[Tuple[int, int]] = self._mixer_subset(self.edges) if self.include_mixer else []

    def _count_parameters(self) -> int:
        n = 0
        # Preamble: per-occupied star-J + one HF kick if virtuals exist
        n += self.occ  # zeta_i^0 for occupied intra-orbital ZZ
        n += 1 if self.vir > 0 else 0  # delta (HF-kick)

        # per-layer blocks
        for _ in range(self.L):
            # DAEX spectator scalar
            n += 1
            # 3-cycle singles: separate parameter set per matching to keep expressivity
            singles_total = sum(len(m) for m in self.matchings)
            n += singles_total  # matching 0
            n += singles_total  # matching 1
            n += singles_total  # matching 2
            # pair-doubles
            n += len(self.doubles_pairs)
            # plaquettes: 3 per plaquette (eta, zeta_phase, chi)
            n += 3 * len(self.plaquettes)
            # pair-tree edges
            n += len(self.pair_tree)
            # ring shared-angle
            n += 1 if len(self.virt_chain) >= 2 else 0
            # per-occupied star-J inside layer
            n += self.occ
            # mixer subset
            n += len(self.mixer_edges)
            # content phases per spatial orbital
            n += self.M if self.include_content_phases else 0
            # additional tree Givens over spatial chain: two params per edge
            if self.include_tree_givens:
                n += 2 * max(0, self.M - 1)
            # pFSWAP networks (two networks; alpha and beta chains)
            if self.include_pfswap:
                n += 2 * max(0, self.M - 1)  # network 1 (alpha+beta)
                n += 2 * max(0, self.M - 1)  # network 2 (alpha+beta)
        return max(1, n)

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PSJ(HK)-3C-DAEX-iSEP-PT+PRC ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        # Prepare closed-shell HF reference |HF> according to nelec from hamiltonian
        occ_qubits = 2 * self.occ
        if occ_qubits > 0:
            hf = qml.numpy.zeros(self.n_qubits, dtype=int)
            hf[:occ_qubits] = 1
            qml.BasisState(state=hf, wires=range(self.n_qubits))

        # helper to fetch parameter sequentially
        idx = 0

        # Preamble: per-occupied star-J (ZZ within each spatial orbital)
        for i in range(self.occ):
            zeta_i0 = params[idx]
            idx += 1
            if self.M > 0:
                qml.IsingZZ(phi=zeta_i0, wires=[self._alpha(i), self._beta(i)])

        # HF-kick: small excitation HOMO->LUMO (alpha and beta)
        if self.vir > 0:
            delta = params[idx]
            idx += 1
            i_homo = max(0, self.occ - 1)
            a_lumo = self.occ
            # alpha channel
            wires_alpha = list(range(self._alpha(i_homo), self._alpha(a_lumo) + 1))
            qml.FermionicSingleExcitation(weight=delta, wires=wires_alpha)
            # beta channel
            wires_beta = list(range(self._beta(i_homo), self._beta(a_lumo) + 1))
            qml.FermionicSingleExcitation(weight=delta, wires=wires_beta)

        # Per-layer structure
        for _layer in range(self.L):
            # DAEX spectator scalar for the layer
            xi = params[idx]
            idx += 1

            # three-cycle singles (matching 0, 1, 2) with DAEX dressing
            for matching in self.matchings:
                for (i, a) in matching:
                    theta = params[idx]
                    idx += 1
                    s = self.spectator_of.get(i, i)
                    # Pre JZZ(s,i; +xi) for alpha and beta
                    qml.IsingZZ(phi=xi, wires=[self._alpha(s), self._alpha(i)])
                    # alpha XY(i->a)
                    wires_alpha = list(range(min(self._alpha(i), self._alpha(a)), max(self._alpha(i), self._alpha(a)) + 1))
                    qml.FermionicSingleExcitation(weight=theta, wires=wires_alpha)
                    # Post JZZ(s,a; -xi)
                    qml.IsingZZ(phi=-xi, wires=[self._alpha(s), self._alpha(a)])

                    # beta channel
                    qml.IsingZZ(phi=xi, wires=[self._beta(s), self._beta(i)])
                    wires_beta = list(range(min(self._beta(i), self._beta(a)), max(self._beta(i), self._beta(a)) + 1))
                    qml.FermionicSingleExcitation(weight=theta, wires=wires_beta)
                    qml.IsingZZ(phi=-xi, wires=[self._beta(s), self._beta(a)])

            # seniority-zero pair-doubles right after backbone
            for (i, a) in self.doubles_pairs:
                kappa = params[idx]
                idx += 1
                qml.FermionicDoubleExcitation(weight=kappa, wires1=[self._alpha(i), self._beta(i)], wires2=[self._alpha(a), self._beta(a)])

            # independent square-exchange plaquettes
            for (i, a, j, b) in self.plaquettes:
                # eta
                eta = params[idx]
                idx += 1
                # zeta_phase
                zeta_p = params[idx]
                idx += 1
                # chi
                chi = params[idx]
                idx += 1

                # first parallel XY(i,a) and XY(j,b) on both spins
                # alpha
                wa_ia = list(range(min(self._alpha(i), self._alpha(a)), max(self._alpha(i), self._alpha(a)) + 1))
                qml.FermionicSingleExcitation(weight=eta, wires=wa_ia)
                wa_jb = list(range(min(self._alpha(j), self._alpha(b)), max(self._alpha(j), self._alpha(b)) + 1))
                qml.FermionicSingleExcitation(weight=eta, wires=wa_jb)
                # beta
                wb_ia = list(range(min(self._beta(i), self._beta(a)), max(self._beta(i), self._beta(a)) + 1))
                qml.FermionicSingleExcitation(weight=eta, wires=wb_ia)
                wb_jb = list(range(min(self._beta(j), self._beta(b)), max(self._beta(j), self._beta(b)) + 1))
                qml.FermionicSingleExcitation(weight=eta, wires=wb_jb)

                # differential ZZ phase: +(i,j), -(a,b) on each spin
                qml.IsingZZ(phi=-0.25 * zeta_p, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingZZ(phi=-0.25 * zeta_p, wires=[self._beta(i), self._beta(j)])
                qml.IsingZZ(phi=+0.25 * zeta_p, wires=[self._alpha(a), self._alpha(b)])
                qml.IsingZZ(phi=+0.25 * zeta_p, wires=[self._beta(a), self._beta(b)])

                # cross XY(i,b) and XY(j,a)
                # alpha
                wa_ib = list(range(min(self._alpha(i), self._alpha(b)), max(self._alpha(i), self._alpha(b)) + 1))
                qml.FermionicSingleExcitation(weight=chi, wires=wa_ib)
                wa_ja = list(range(min(self._alpha(j), self._alpha(a)), max(self._alpha(j), self._alpha(a)) + 1))
                qml.FermionicSingleExcitation(weight=chi, wires=wa_ja)
                # beta
                wb_ib = list(range(min(self._beta(i), self._beta(b)), max(self._beta(i), self._beta(b)) + 1))
                qml.FermionicSingleExcitation(weight=chi, wires=wb_ib)
                wb_ja = list(range(min(self._beta(j), self._beta(a)), max(self._beta(j), self._beta(a)) + 1))
                qml.FermionicSingleExcitation(weight=chi, wires=wb_ja)

            # pair-tree Givens spanning over pair targets (virtuals)
            for ((i, a), (j, b)) in self.pair_tree:
                omega = params[idx]
                idx += 1
                # rotate virtual spatial orbitals a and b (spin-tied)
                qml.OrbitalRotation(phi=omega, wires=[self._alpha(a), self._beta(a), self._alpha(b), self._beta(b)])

            # pair-ring shared-angle over unique virtual list
            if len(self.virt_chain) >= 2:
                psi = params[idx]
                idx += 1
                for t in range(len(self.virt_chain) - 1):
                    p = self.virt_chain[t]
                    q = self.virt_chain[t + 1]
                    qml.OrbitalRotation(phi=psi, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])

            # per-occupied star-J in-layer
            for i in range(self.occ):
                zeta_star = params[idx]
                idx += 1
                qml.IsingZZ(phi=zeta_star, wires=[self._alpha(i), self._beta(i)])

            # sparse mixer on subset of singles edges
            for (i, a) in self.mixer_edges:
                phi = params[idx]
                idx += 1
                # alpha
                wa = list(range(min(self._alpha(i), self._alpha(a)), max(self._alpha(i), self._alpha(a)) + 1))
                qml.FermionicSingleExcitation(weight=phi, wires=wa)
                # beta
                wb = list(range(min(self._beta(i), self._beta(a)), max(self._beta(i), self._beta(a)) + 1))
                qml.FermionicSingleExcitation(weight=phi, wires=wb)

            # content phases per spatial orbital
            if self.include_content_phases:
                for r in range(self.M):
                    phi_r = params[idx]
                    idx += 1
                    qml.PhaseShift(phi=phi_r, wires=self._alpha(r))
                    qml.PhaseShift(phi=phi_r, wires=self._beta(r))

            # additional spatial Givens chain
            if self.include_tree_givens and self.M >= 2:
                for p in range(self.M - 1):
                    beta_e = params[idx]
                    idx += 1
                    qml.OrbitalRotation(phi=beta_e, wires=[self._alpha(p), self._beta(p), self._alpha(p + 1), self._beta(p + 1)])
                for p in range(self.M - 1):
                    nu_e = params[idx]
                    idx += 1
                    qml.OrbitalRotation(phi=nu_e, wires=[self._alpha(p), self._beta(p), self._alpha(p + 1), self._beta(p + 1)])

            # two pFSWAP networks (alpha and beta chains)
            if self.include_pfswap and self.M >= 2:
                # network 1
                for p in range(self.M - 1):
                    eta_p = params[idx]
                    idx += 1
                    qml.FermionicSWAP(phi=eta_p, wires=[self._alpha(p), self._alpha(p + 1)])
                for p in range(self.M - 1):
                    eta_p = params[idx]
                    idx += 1
                    qml.FermionicSWAP(phi=eta_p, wires=[self._beta(p), self._beta(p + 1)])
                # network 2
                for p in range(self.M - 1):
                    teta_p = params[idx]
                    idx += 1
                    qml.FermionicSWAP(phi=teta_p, wires=[self._alpha(p), self._alpha(p + 1)])
                for p in range(self.M - 1):
                    teta_p = params[idx]
                    idx += 1
                    qml.FermionicSWAP(phi=teta_p, wires=[self._beta(p), self._beta(p + 1)])

        # The ansatz contains no measurements here.
        # Ensure we consumed exactly n_params when params dimension matches design (no runtime assert to keep clean).
        return
