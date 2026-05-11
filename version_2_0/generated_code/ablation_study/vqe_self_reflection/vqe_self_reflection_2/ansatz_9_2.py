from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math


class HKPSJ3CDAEXiSEPPTPRC(BaseVQEAnsatz):
    """HF-kick preamble, then Per-occupied Star-J; DAEX-dressed 3-cycle, independent Square-Exchange Plaquettes,
    Pair-Tree followed by Pair-Ring (HK→PSJ-3C-DAEX-iSEP-PT→PRC) — refined (Round-2).

    Fixed operator pool with O(N) parameters per layer. Interleaved spin-wire helper is used (alpha=2p, beta=2p+1).
    Defaults target high accuracy while keeping hardware efficiency.

    Args:
        device: quantum device
        hamiltonian: molecular Hamiltonian
        L: number of layers; if None, automatically selected from system size proxy, clamped to [4, 7]
        k_per_occ: Top-k virtual targets per occupied for singles backbone (>=1)
        use_plaquettes: include independent square-exchange plaquettes
        include_pair_tree: include pair-tree (Givens over virtuals)
        include_ring: include pair-ring shared-angle coupler
        include_mixer: include sparse mixer on selected singles subset
        per_layer_starJ: include per-occupied star-J inside each layer
        seed: optional seed for deterministic ordering/ties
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
        per_layer_starJ: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes (only via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.nelec: int = self.hamiltonian.get_electrons()
        self.M: int = self.n_qubits // 2  # spatial orbitals
        self.occ: int = min(self.M, max(0, self.nelec // 2))
        self.vir: int = max(0, self.M - self.occ)

        # layer count (auto if None): uses a proxy from correlation size
        N_corr = 0
        if self.occ > 0 and self.vir > 0:
            N_corr = max(1, min(self.occ, self.vir) // 2)
        L_auto = int(math.ceil(1 + 0.6 * N_corr))
        L_auto = max(4, min(7, L_auto))
        self.L: int = int(L_auto if L is None else L)

        # hyperparameters
        self.k_per_occ: int = int(max(1, min(k_per_occ, self.vir)) if self.vir > 0 else 1)
        self.use_plaquettes = bool(use_plaquettes)
        self.include_pair_tree = bool(include_pair_tree)
        self.include_ring = bool(include_ring)
        self.include_mixer = bool(include_mixer)
        self.per_layer_starJ = bool(per_layer_starJ)
        self._seed = int(seed) if seed is not None else None

        # build static selection sets
        self._build_support_sets()

        # total parameter count
        self.n_params = self._count_parameters()

    # ------------------------ helpers: indexing ------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # ------------------------ helpers: pool construction ------------------------
    def _edge_list_topk(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.occ == 0 or self.vir == 0:
            return edges
        virtuals = list(range(self.occ, self.M))
        for i in range(self.occ):
            # proximity heuristic to frontier
            anchor = max(self.occ, i)
            ranked = sorted(virtuals, key=lambda a: (abs(a - anchor), a))
            for a in ranked[: self.k_per_occ]:
                edges.append((i, a))
        # unique preserve order
        seen: set = set()
        uniq: List[Tuple[int, int]] = []
        for e in edges:
            if e not in seen:
                uniq.append(e)
                seen.add(e)
        return uniq

    def _color_into_matchings(self, edges: List[Tuple[int, int]], n_colors: int = 3) -> List[List[Tuple[int, int]]]:
        matchings: List[List[Tuple[int, int]]] = [[] for _ in range(n_colors)]
        for (i, a) in edges:
            placed = False
            for c in range(n_colors):
                if all((i != ii and a != aa) for (ii, aa) in matchings[c]):
                    matchings[c].append((i, a))
                    placed = True
                    break
            if not placed:
                # place to the smallest bin (keeps O(N))
                lengths = [len(m) for m in matchings]
                matchings[lengths.index(min(lengths))].append((i, a))
        return matchings

    def _spectator_map(self) -> Dict[int, int]:
        spec: Dict[int, int] = {}
        for i in range(self.occ):
            spec[i] = (i + 1) % max(1, self.occ)
        return spec

    def _build_plaquettes(self, edges: List[Tuple[int, int]]) -> List[Tuple[int, int, int, int]]:
        P: List[Tuple[int, int, int, int]] = []
        used_i: set = set()
        used_a: set = set()
        for k in range(0, len(edges) - 1):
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

    def _pair_tree_edges(self, pairs: List[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        if len(pairs) <= 1:
            return []
        E: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for k in range(len(pairs) - 1):
            E.append((pairs[k], pairs[k + 1]))
        return E

    def _virtual_chain(self, edges: List[Tuple[int, int]]) -> List[int]:
        return sorted({a for (_, a) in edges})

    def _mixer_subset(self, edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if not edges:
            return []
        # sparsity fraction proxy
        N_corr = max(1, min(self.occ, self.vir) // 2) if (self.occ > 0 and self.vir > 0) else 0
        denom = max(1.0, self.M / 4.0)
        rho_m = 0.1 + 0.4 * (float(N_corr) / float(denom)) if N_corr > 0 else 0.25
        rho_m = max(0.25, min(0.6, rho_m))
        m_count = max(1, int(round(rho_m * len(edges))))
        return edges[:m_count]

    def _build_support_sets(self) -> None:
        self.edges: List[Tuple[int, int]] = self._edge_list_topk()
        self.matchings: List[List[Tuple[int, int]]] = self._color_into_matchings(self.edges, 3)
        self.spectator_of: Dict[int, int] = self._spectator_map()
        # select a linear number of pair-doubles
        self.doubles_pairs: List[Tuple[int, int]] = self.edges[: max(0, min(len(self.edges), self.occ))]
        self.plaquettes: List[Tuple[int, int, int, int]] = self._build_plaquettes(self.edges) if self.use_plaquettes else []
        self.pair_tree: List[Tuple[Tuple[int, int], Tuple[int, int]]] = (
            self._pair_tree_edges(self.edges) if self.include_pair_tree else []
        )
        self.virt_chain: List[int] = self._virtual_chain(self.edges) if self.include_ring else []
        self.mixer_edges: List[Tuple[int, int]] = self._mixer_subset(self.edges) if self.include_mixer else []

    def _count_parameters(self) -> int:
        n = 0
        # preamble: HF-kick then per-occupied star-J
        n += 1 if self.vir > 0 and self.occ > 0 else 0  # delta
        n += self.occ  # zeta_i^0

        # per-layer
        for _ in range(self.L):
            n += 1  # xi (DAEX spectator scalar)
            n += sum(len(m) for m in self.matchings)  # singles across 3 matchings (total edges)
            n += len(self.doubles_pairs)  # pair-doubles
            n += 3 * len(self.plaquettes)  # plaquettes (eta, zeta_phase, chi)
            n += len(self.pair_tree)  # pair-tree edges
            n += 1 if (self.include_ring and len(self.virt_chain) >= 2) else 0  # ring shared-angle
            n += self.occ if self.per_layer_starJ else 0  # in-layer star-J
            n += len(self.mixer_edges) if self.include_mixer else 0  # mixer subset
        return max(1, n)

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK→PSJ-3C-DAEX-iSEP-PT→PRC ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare Hartree-Fock reference |HF> (fill the lowest nelec spin-orbitals)
        if self.nelec > 0:
            hf = qml.numpy.zeros(self.n_qubits, dtype=int)
            hf[: self.nelec] = 1
            qml.BasisState(state=hf, wires=range(self.n_qubits))

        idx = 0

        # Preamble: HF-kick first
        if self.vir > 0 and self.occ > 0:
            delta = params[idx]
            idx += 1
            i_homo = max(0, self.occ - 1)
            a_lumo = self.occ
            # alpha channel
            w_a = list(range(min(self._alpha(i_homo), self._alpha(a_lumo)), max(self._alpha(i_homo), self._alpha(a_lumo)) + 1))
            qml.FermionicSingleExcitation(weight=delta, wires=w_a)
            # beta channel
            w_b = list(range(min(self._beta(i_homo), self._beta(a_lumo)), max(self._beta(i_homo), self._beta(a_lumo)) + 1))
            qml.FermionicSingleExcitation(weight=delta, wires=w_b)

        # Preamble: per-occupied Star-J (ZZ within each spatial orbital)
        for i in range(self.occ):
            zeta_i0 = params[idx]
            idx += 1
            qml.IsingZZ(phi=zeta_i0, wires=[self._alpha(i), self._beta(i)])

        # Layers
        for _layer in range(self.L):
            # DAEX spectator scalar
            xi = params[idx]
            idx += 1

            # 3-cycle singles with DAEX dressing (spin-tied)
            for matching in self.matchings:
                for (i, a) in matching:
                    theta = params[idx]
                    idx += 1
                    s = self.spectator_of.get(i, i)
                    # alpha channel
                    qml.IsingZZ(phi=xi, wires=[self._alpha(s), self._alpha(i)])
                    w_ai = list(range(min(self._alpha(i), self._alpha(a)), max(self._alpha(i), self._alpha(a)) + 1))
                    qml.FermionicSingleExcitation(weight=theta, wires=w_ai)
                    qml.IsingZZ(phi=-xi, wires=[self._alpha(s), self._alpha(a)])
                    # beta channel
                    qml.IsingZZ(phi=xi, wires=[self._beta(s), self._beta(i)])
                    w_bi = list(range(min(self._beta(i), self._beta(a)), max(self._beta(i), self._beta(a)) + 1))
                    qml.FermionicSingleExcitation(weight=theta, wires=w_bi)
                    qml.IsingZZ(phi=-xi, wires=[self._beta(s), self._beta(a)])

            # pair-doubles (seniority-zero)
            for (i, a) in self.doubles_pairs:
                kappa = params[idx]
                idx += 1
                qml.FermionicDoubleExcitation(
                    weight=kappa,
                    wires1=[self._alpha(i), self._beta(i)],
                    wires2=[self._alpha(a), self._beta(a)],
                )

            # independent square-exchange plaquettes
            for (i, a, j, b) in self.plaquettes:
                eta = params[idx]
                idx += 1
                zeta_p = params[idx]
                idx += 1
                chi = params[idx]
                idx += 1
                # parallel XY(i,a) and XY(j,b)
                w_ia_a = list(range(min(self._alpha(i), self._alpha(a)), max(self._alpha(i), self._alpha(a)) + 1))
                qml.FermionicSingleExcitation(weight=eta, wires=w_ia_a)
                w_jb_a = list(range(min(self._alpha(j), self._alpha(b)), max(self._alpha(j), self._alpha(b)) + 1))
                qml.FermionicSingleExcitation(weight=eta, wires=w_jb_a)
                w_ia_b = list(range(min(self._beta(i), self._beta(a)), max(self._beta(i), self._beta(a)) + 1))
                qml.FermionicSingleExcitation(weight=eta, wires=w_ia_b)
                w_jb_b = list(range(min(self._beta(j), self._beta(b)), max(self._beta(j), self._beta(b)) + 1))
                qml.FermionicSingleExcitation(weight=eta, wires=w_jb_b)
                # differential ZZ phases
                qml.IsingZZ(phi=-0.25 * zeta_p, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingZZ(phi=-0.25 * zeta_p, wires=[self._beta(i), self._beta(j)])
                qml.IsingZZ(phi=+0.25 * zeta_p, wires=[self._alpha(a), self._alpha(b)])
                qml.IsingZZ(phi=+0.25 * zeta_p, wires=[self._beta(a), self._beta(b)])
                # cross XY(i,b) and XY(j, a)
                w_ib_a = list(range(min(self._alpha(i), self._alpha(b)), max(self._alpha(i), self._alpha(b)) + 1))
                qml.FermionicSingleExcitation(weight=chi, wires=w_ib_a)
                w_ja_a = list(range(min(self._alpha(j), self._alpha(a)), max(self._alpha(j), self._alpha(a)) + 1))
                qml.FermionicSingleExcitation(weight=chi, wires=w_ja_a)
                w_ib_b = list(range(min(self._beta(i), self._beta(b)), max(self._beta(i), self._beta(b)) + 1))
                qml.FermionicSingleExcitation(weight=chi, wires=w_ib_b)
                w_ja_b = list(range(min(self._beta(j), self._beta(a)), max(self._beta(j), self._beta(a)) + 1))
                qml.FermionicSingleExcitation(weight=chi, wires=w_ja_b)

            # pair-tree: Givens over virtual targets (spin-adapted)
            for ((i, a), (j, b)) in self.pair_tree:
                omega = params[idx]
                idx += 1
                qml.OrbitalRotation(phi=omega, wires=[self._alpha(a), self._beta(a), self._alpha(b), self._beta(b)])

            # pair-ring: shared-angle nearest-neighbor coupler over unique virtuals
            if self.include_ring and len(self.virt_chain) >= 2:
                psi = params[idx]
                idx += 1
                for t in range(len(self.virt_chain) - 1):
                    p = self.virt_chain[t]
                    q = self.virt_chain[t + 1]
                    qml.OrbitalRotation(phi=psi, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])

            # in-layer star-J (optional)
            if self.per_layer_starJ:
                for i in range(self.occ):
                    zeta_star = params[idx]
                    idx += 1
                    qml.IsingZZ(phi=zeta_star, wires=[self._alpha(i), self._beta(i)])

            # sparse mixer subset (spin-tied)
            if self.include_mixer:
                for (i, a) in self.mixer_edges:
                    phi_m = params[idx]
                    idx += 1
                    w_ma = list(range(min(self._alpha(i), self._alpha(a)), max(self._alpha(i), self._alpha(a)) + 1))
                    qml.FermionicSingleExcitation(weight=phi_m, wires=w_ma)
                    w_mb = list(range(min(self._beta(i), self._beta(a)), max(self._beta(i), self._beta(a)) + 1))
                    qml.FermionicSingleExcitation(weight=phi_m, wires=w_mb)

        return
