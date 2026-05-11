from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class S2_Paired_CAS_HVA_DoubleEcho(BaseVQEAnsatz):
    """S2-Paired-CAS-HVA-DoubleEcho ansatz with HC-inspired preselection and sparse orbital dressing.

    The circuit prepares an RHF reference state, applies a compact geminal seed, an optional sparse
    spin-adapted orbital Givens dressing, followed by L echoed HVA-style CAS layers with HC-pruned
    exchanges and spin-summed Jastrow phases, and sparse CAS–environment bridges with shared angles.

    Design choices follow the provided idea while keeping the ansatz single-pass and device-agnostic.

    Args:
        device (BaseDevice): Backend device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian interface (restricted API)
        L (int, optional): Depth (number of echoed CAS layers). Default 2, auto-bumped to 4 if CAS ≥ 6.
        mmax_spin (int, optional): Max spin orbitals allowed in CAS. Controls resources. Default 16.
        K_ref (int, optional): Number of geminal seed occupied–virtual pairs. Default 3.
        k_BCAS (int, optional): Max neighbors per CAS node for exchange graph (HC-pruned). Default auto.
        alpha_HC (float, optional): Fraction of top intra-CAS edges retained by HC proxy. Default 0.2.
        k_givens (int, optional): Max number of orbital Givens rotations. Default auto (min(6, ceil(m/4))).
        alpha_br (float, optional): Fraction of top CAS–env bridge edges retained. Default 0.1.
        B_br (int, optional): Number of bridge bins (shared parameters). Default 2.
        theta_max_echo (float, optional): Cap for echoed exchange angles (radians). Default 0.5.
        spin_ordering (str, optional): 'pair' (up,down interleaved) or 'block' (all up then all down). Default 'pair'.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        mmax_spin: int = 16,
        K_ref: int = 3,
        k_BCAS: int | None = None,
        alpha_HC: float = 0.2,
        k_givens: int | None = None,
        alpha_br: float = 0.1,
        B_br: int = 2,
        theta_max_echo: float = 0.5,
        spin_ordering: str = "pair",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API
        n_qubits = self.hamiltonian.get_n_qubits()
        n_spin = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_spin, int) or n_spin <= 0:
            n_spin = self.hamiltonian.get_spin_orbitals()
        if not isinstance(n_spin, int) or n_spin <= 0:
            n_spin = n_qubits
        self.n_qubits = n_qubits
        self.n_spin = n_spin
        self.n_spatial = max(1, self.n_spin // 2)

        nelec = self.hamiltonian.get_active_electrons()
        if not isinstance(nelec, int) or nelec < 0:
            nelec = self.hamiltonian.get_electrons()
        self.n_elec = max(0, nelec)

        # Spin mapping
        self.spin_ordering = spin_ordering if spin_ordering in ("pair", "block") else "pair"

        # Build a compact CAS window around the HOMO/LUMO, bounded by mmax_spin
        occ_spatial = self.n_elec // 2
        cas_cap_spatial = max(2, min(self.n_spatial, mmax_spin // 2))
        # choose even-sized CAS centered around HOMO where possible
        base_size = max(4, min(cas_cap_spatial, max(occ_spatial + 2, 4)))
        cas_size = min(self.n_spatial, base_size)
        if cas_size % 2 == 1:
            cas_size = max(2, cas_size - 1)
        start = max(0, min(self.n_spatial - cas_size, occ_spatial - cas_size // 2))
        end = start + cas_size
        CAS = list(range(start, end))
        self.CAS_spatial: List[int] = CAS
        cas_size = len(CAS)

        # Auto-bump depth for larger CAS
        self.L = 4 if (L <= 2 and cas_size >= 6) else max(1, L)

        # Geminal seed pairs around the HOMO/LUMO within CAS
        homo = occ_spatial - 1
        lumo = occ_spatial
        seed_pairs: List[Tuple[int, int]] = []
        kcap = min(K_ref, max(0, min(occ_spatial - start, end - lumo)))
        for k in range(kcap):
            i = homo - k
            a = lumo + k
            if i < start or a >= end:
                break
            seed_pairs.append((i, a))
        self.seed_pairs = seed_pairs
        self.K_ref = len(self.seed_pairs)

        # Sparse orbital Givens pairs (neighboring CAS orbitals)
        default_k_giv = min(6, math.ceil(cas_size / 4))
        kg = default_k_giv if (k_givens is None or k_givens <= 0) else int(k_givens)
        neighbor_pairs = [(CAS[t], CAS[t + 1]) for t in range(0, max(0, cas_size - 1))]
        self.givens_pairs: List[Tuple[int, int]] = neighbor_pairs[:kg]

        # HC-pruned intra-CAS edges: simple distance-based proxy and neighbor cap
        kB = min(5, max(0, cas_size - 1)) if (k_BCAS is None or k_BCAS <= 0) else min(k_BCAS, max(0, cas_size - 1))
        edges: List[Tuple[Tuple[int, int], float]] = []
        for pi, P in enumerate(CAS):
            # nearest neighbors by index distance
            cand = sorted([Q for Q in CAS if Q != P], key=lambda q: abs(q - P))[:kB]
            for Q in cand:
                a, b = sorted((P, Q))
                score = 1.0 / (1.0 + abs(a - b))
                edges.append(((a, b), score))
        # unique and keep max score
        edge_dict: dict[Tuple[int, int], float] = {}
        for (e, s) in edges:
            if e not in edge_dict or s > edge_dict[e]:
                edge_dict[e] = s
        ranked = sorted(edge_dict.items(), key=lambda kv: kv[1], reverse=True)
        keep = max(1, int(math.ceil(alpha_HC * len(ranked)))) if ranked else 0
        pruned_edges = [e for (e, _) in ranked[:keep]]

        # Build a set of disjoint matchings that cover pruned edges (greedy)
        matchings_cover: List[List[Tuple[int, int]]] = []
        remaining = pruned_edges[:]
        while remaining:
            used: set[int] = set()
            M: List[Tuple[int, int]] = []
            for (a, b) in remaining:
                if a in used or b in used:
                    continue
                M.append((a, b))
                used.add(a)
                used.add(b)
            matchings_cover.append(M)
            # remove used edges
            rem_next: List[Tuple[int, int]] = []
            used2 = set()
            for (a, b) in remaining:
                if (a not in used) and (b not in used):
                    # avoid duplicates in next loop
                    if (a, b) not in used2:
                        rem_next.append((a, b))
                        used2.add((a, b))
            remaining = rem_next

        if not matchings_cover:
            matchings_cover = [[]]

        # Assign per-layer matching by cycling through cover
        self.matchings_per_layer: List[List[Tuple[int, int]]] = [matchings_cover[ell % len(matchings_cover)] for ell in range(self.L)]
        # Jastrow edges: use same pairs as exchanges (disjoint), per layer
        self.jastrow_edges_per_layer: List[List[Tuple[int, int]]] = self.matchings_per_layer

        # CAS–env bridges with simple normalized distance proxy and binning
        env = [p for p in range(self.n_spatial) if p not in set(CAS)]
        bridge_candidates: List[Tuple[Tuple[int, int], float]] = []
        for P in CAS:
            if not env:
                continue
            Q = min(env, key=lambda q: abs(q - P))
            score = 1.0 / (1.0 + abs(P - Q))
            bridge_candidates.append(((P, Q), score))
        bridge_candidates.sort(key=lambda kv: kv[1], reverse=True)
        keep_br = max(0, int(math.ceil(alpha_br * len(bridge_candidates)))) if bridge_candidates else 0
        selected_br = [e for (e, _) in bridge_candidates[:keep_br]]
        # Bin edges in up to B_br bins (round-robin)
        bins: List[List[Tuple[int, int]]] = [[] for _ in range(max(1, B_br))]
        for idx_e, e in enumerate(selected_br):
            bins[idx_e % max(1, B_br)].append(e)
        # keep only non-empty bins for parameter counting
        self.bridge_bins: List[List[Tuple[int, int]]] = [b for b in bins if b]
        self.B_br_eff = len(self.bridge_bins)

        # Store caps and settings
        self.theta_max_echo = float(theta_max_echo)

        # Parameter counting
        # Seeds: 2 per pair (theta_seed, phi_seed)
        n_seed = 2 * self.K_ref
        # Givens: 1 per selected pair
        n_giv = len(self.givens_pairs)
        # Per-layer: theta per matched pair + lambda per matched pair + 2 per nonempty bridge bin
        n_layer_params = 0
        for ell in range(self.L):
            m_pairs = len(self.matchings_per_layer[ell])
            n_layer_params += (m_pairs + m_pairs) + (2 * self.B_br_eff)
        self.n_params = n_seed + n_giv + n_layer_params

    # Wire helpers
    def _up(self, p: int) -> int:
        return 2 * p if self.spin_ordering == "pair" else p

    def _dn(self, p: int) -> int:
        return 2 * p + 1 if self.spin_ordering == "pair" else p + self.n_spatial

    def _prepare_hf(self) -> None:
        # RHF closed-shell population
        n_alpha = (self.n_elec + 1) // 2
        n_beta = self.n_elec // 2
        occ_bits = [0] * self.n_qubits
        for p in range(self.n_spatial):
            if p < n_alpha:
                occ_bits[self._up(p)] = 1
            if p < n_beta:
                occ_bits[self._dn(p)] = 1
        qml.BasisState(state=tuple(occ_bits), wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the S2-Paired-CAS-HVA-DoubleEcho circuit.

        Parameter layout (flat vector):
        - Seed block: for k in 0..K_ref-1: [theta_seed_k, phi_seed_k]
        - Orbital Givens: for g in 0..len(givens_pairs)-1: [alpha_g]
        - For each layer ell = 0..L-1:
            * Exchange thetas for pairs in matchings_per_layer[ell] (order-preserving)
            * Jastrow lambdas for same pairs (order-preserving)
            * For each non-empty bridge bin b: [Theta_br^(ell,b), Lambda_br^(ell,b)]
        """
        self._prepare_hf()

        idx = 0

        # Geminal seed: spin-tied SingleExcitation and intra-orbital ZZ phases
        for (i_sp, a_sp) in self.seed_pairs:
            theta_seed = params[idx]
            idx += 1
            phi_seed = params[idx]
            idx += 1
            qml.SingleExcitation(phi=theta_seed, wires=[self._up(i_sp), self._up(a_sp)])
            qml.SingleExcitation(phi=theta_seed, wires=[self._dn(i_sp), self._dn(a_sp)])
            qml.IsingZZ(phi=phi_seed, wires=[self._up(i_sp), self._dn(i_sp)])
            qml.IsingZZ(phi=phi_seed, wires=[self._up(a_sp), self._dn(a_sp)])

        # Sparse orbital Givens dressing (spin-adapted)
        for (p_sp, q_sp) in self.givens_pairs:
            alpha = params[idx]
            idx += 1
            qml.OrbitalRotation(
                phi=alpha,
                wires=[self._up(p_sp), self._up(q_sp), self._dn(p_sp), self._dn(q_sp)],
            )

        # Echoed CAS layers
        for ell in range(self.L):
            matching = self.matchings_per_layer[ell]
            j_edges = self.jastrow_edges_per_layer[ell]

            # Read and cap exchange angles, and read lambdas
            theta_list: List[float] = []
            for _ in matching:
                th = params[idx]
                idx += 1
                # cap full theta; half applied in part A
                th_c = qml.numpy.clip(th, -self.theta_max_echo, self.theta_max_echo)
                theta_list.append(th_c)
            lambda_list: List[float] = []
            for _ in j_edges:
                lam = params[idx]
                idx += 1
                lambda_list.append(lam)

            # Layer A: half-angle exchange -> Jastrow -> echo back
            for (th, (P, Q)) in zip(theta_list, matching):
                half = 0.5 * th
                qml.SingleExcitation(phi=half, wires=[self._up(P), self._up(Q)])
                qml.SingleExcitation(phi=half, wires=[self._dn(P), self._dn(Q)])
            for (lam, (P, Q)) in zip(lambda_list, j_edges):
                # Implement exp(-i lam nbar_P nbar_Q) using four ZZ with phase -lam/4 each
                qml.IsingZZ(phi=-lam / 4.0, wires=[self._up(P), self._up(Q)])
                qml.IsingZZ(phi=-lam / 4.0, wires=[self._dn(P), self._dn(Q)])
                qml.IsingZZ(phi=-lam / 4.0, wires=[self._up(P), self._dn(Q)])
                qml.IsingZZ(phi=-lam / 4.0, wires=[self._dn(P), self._up(Q)])
            for (th, (P, Q)) in zip(theta_list, matching):
                half = -0.5 * th
                qml.SingleExcitation(phi=half, wires=[self._up(P), self._up(Q)])
                qml.SingleExcitation(phi=half, wires=[self._dn(P), self._dn(Q)])

            # Layer B: pre-half Jastrow -> full exchange -> post-half inverse Jastrow
            for (lam, (P, Q)) in zip(lambda_list, j_edges):
                qml.IsingZZ(phi=-lam / 8.0, wires=[self._up(P), self._up(Q)])
                qml.IsingZZ(phi=-lam / 8.0, wires=[self._dn(P), self._dn(Q)])
                qml.IsingZZ(phi=-lam / 8.0, wires=[self._up(P), self._dn(Q)])
                qml.IsingZZ(phi=-lam / 8.0, wires=[self._dn(P), self._up(Q)])
            for (th, (P, Q)) in zip(theta_list, matching):
                qml.SingleExcitation(phi=th, wires=[self._up(P), self._up(Q)])
                qml.SingleExcitation(phi=th, wires=[self._dn(P), self._dn(Q)])
            for (lam, (P, Q)) in zip(lambda_list, j_edges):
                qml.IsingZZ(phi=lam / 8.0, wires=[self._up(P), self._up(Q)])
                qml.IsingZZ(phi=lam / 8.0, wires=[self._dn(P), self._dn(Q)])
                qml.IsingZZ(phi=lam / 8.0, wires=[self._up(P), self._dn(Q)])
                qml.IsingZZ(phi=lam / 8.0, wires=[self._dn(P), self._up(Q)])

            # CAS–environment bridges per bin with shared angles
            for b in range(self.B_br_eff):
                theta_br = params[idx]
                idx += 1
                lam_br = params[idx]
                idx += 1
                edges_b = self.bridge_bins[b]
                if not edges_b:
                    continue
                for (P, Q) in edges_b:
                    qml.SingleExcitation(phi=theta_br, wires=[self._up(P), self._up(Q)])
                    qml.SingleExcitation(phi=theta_br, wires=[self._dn(P), self._dn(Q)])
                    qml.IsingZZ(phi=-lam_br / 4.0, wires=[self._up(P), self._up(Q)])
                    qml.IsingZZ(phi=-lam_br / 4.0, wires=[self._dn(P), self._dn(Q)])
                    qml.IsingZZ(phi=-lam_br / 4.0, wires=[self._up(P), self._dn(Q)])
                    qml.IsingZZ(phi=-lam_br / 4.0, wires=[self._dn(P), self._up(Q)])

        # End of circuit
