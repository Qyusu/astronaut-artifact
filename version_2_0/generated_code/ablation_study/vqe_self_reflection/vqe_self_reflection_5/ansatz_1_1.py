from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Sequence, Tuple


class LRXJCPDAnsatz(BaseVQEAnsatz):
    """LR-XJ-Compiled with Pair Micro-Layer and Distance-Bin Offsets (LRXJ-CPD) — Round-2 Refined.

    Static, mapping-aware compiled ansatz with:
      - Low-rank-like single-parameter blocks for XY (singles proxy) and ZZ (density-density) interactions
      - Distance-bin offsets for XY strengths
      - Pair micro-layer grouped XY interactions applied per spatial-orbital pair across both spins
      - On-site ZZ pairing across spins per spatial orbital

    Hyperparameters default to values that balance expressivity and trainability with O(N^2) scaling.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian object
        L (int, optional): Number of layers. Defaults to 2.
        R (int | None, optional): Rank-like coefficient count for XY and ZZ blocks (shared). If None,
            set to min(4, max(1, ceil(log2(max(2, n_orb))))). Defaults to None.
        D (int, optional): Number of distance bins for XY offsets. Defaults to 4.
        G (int | None, optional): Number of pair micro-layer groups. If None, set to
            min(8, ceil(log2(max(2, n_orb)))). Defaults to None.
        mapping (str, optional): Fermion-to-qubit mapping hint ('jw', 'parity', 'bk').
            Used to choose spatial-to-spin indexing; circuit acts on given wires directly.
            Defaults to 'jw'.
        binning (str, optional): Distance binning strategy ('quantile' or 'linear'). Defaults to 'quantile'.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        R: int | None = None,
        D: int = 4,
        G: int | None = None,
        mapping: str = "jw",
        binning: str = "quantile",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        n_elec: int = self.hamiltonian.get_electrons()
        # Spatial orbital count (assumes standard 2 spin-orbitals per spatial orbital)
        self.n_orb: int = max(1, n_spin_orb // 2)
        # Closed-shell occupancy estimate for reference (use floor for alpha/beta pairs)
        self.n_occ_spatial: int = min(self.n_orb, max(0, n_elec // 2))

        # Defaults for R and G if not provided
        if R is None:
            R = min(4, max(1, math.ceil(math.log2(max(2, self.n_orb)))))
        if G is None:
            G = min(8, max(1, math.ceil(math.log2(max(2, self.n_orb)))))

        # Store hyperparameters
        self.L: int = max(1, int(L))
        self.R: int = max(1, int(R))
        self.D: int = max(1, int(D))
        self.G: int = max(1, int(G))
        self.mapping: str = mapping.lower()
        self.binning: str = binning.lower()

        # Parameter count per formula: p_nom = L * (2R + D + G + 1)
        self.n_params: int = self.L * (2 * self.R + self.D + self.G + 1)

        # Precompute structural elements of the ansatz
        # Spatial-to-spin wire mapping (assumes jw-like indexing: [0..m-1]=alpha, [m..2m-1]=beta)
        self._m: int = self.n_orb  # offset between alpha and beta blocks

        # Edge sets
        self._pairs_xy: List[Tuple[int, int]] = self._build_xy_pairs()
        self._pairs_zz: List[Tuple[int, int]] = self._build_zz_pairs()

        # Distance bins for XY pairs
        self._xy_bins: Dict[Tuple[int, int], int] = self._build_xy_bins()

        # Grouping for pair micro-layer (ZZ pairs used as spatial pairs for XY couplings)
        self._groups: List[List[Tuple[int, int]]] = self._build_groups()

        # Rank-like weight tables W^{xy}_k(i,a), W^{zz}_k(p,q)
        self._Wxy: List[Dict[Tuple[int, int], float]] = self._build_rank_weights(self._pairs_xy)
        self._Wzz: List[Dict[Tuple[int, int], float]] = self._build_rank_weights(self._pairs_zz)

    # ---------------------- helper builders ----------------------
    def _build_xy_pairs(self) -> List[Tuple[int, int]]:
        # Singles-like edges: occupied (i) -> virtual (a) in spatial index
        pairs: List[Tuple[int, int]] = []
        nocc = self.n_occ_spatial
        for i in range(nocc):
            for a in range(nocc, self.n_orb):
                if a != i:
                    pairs.append((i, a))
        return pairs

    def _build_zz_pairs(self) -> List[Tuple[int, int]]:
        # All spatial pairs p<q
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_orb):
            for q in range(p + 1, self.n_orb):
                pairs.append((p, q))
        return pairs

    def _build_xy_bins(self) -> Dict[Tuple[int, int], int]:
        # Distance-based binning for XY pairs
        dists: List[int] = [abs(a - i) for (i, a) in self._pairs_xy]
        bins: Dict[Tuple[int, int], int] = {}
        if not dists:
            return bins
        max_d = max(1, max(dists))
        if self.binning == "linear":
            # Even-width bins on [1, max_d]
            # Map distance d in [1..max_d] to bin in [0..D-1]
            for (i, a) in self._pairs_xy:
                d = max(1, abs(a - i))
                b = min(self.D - 1, (d - 1) * self.D // max_d)
                bins[(i, a)] = int(b)
        else:
            # Quantile-like binning using ranks
            # Sort by distance and assign roughly equal counts per bin
            sorted_pairs = sorted(self._pairs_xy, key=lambda pa: abs(pa[1] - pa[0]))
            n = len(sorted_pairs)
            for rank, pair in enumerate(sorted_pairs):
                b = min(self.D - 1, (rank * self.D) // n)
                bins[pair] = int(b)
        return bins

    def _build_groups(self) -> List[List[Tuple[int, int]]]:
        # Greedy modular grouping by (p+q) mod G to reduce conflicts
        groups: List[List[Tuple[int, int]]] = [[] for _ in range(self.G)]
        if not self._pairs_zz:
            return groups
        for (p, q) in self._pairs_zz:
            g = (p + q) % self.G
            groups[g].append((p, q))
        return groups

    def _build_rank_weights(self, pairs: Sequence[Tuple[int, int]]) -> List[Dict[Tuple[int, int], float]]:
        # Physics-motivated distance-decay surrogates: W_k(pair) ~ (1 / (1 + dist))^(k+1)
        tables: List[Dict[Tuple[int, int], float]] = []
        for k in range(self.R):
            wtab: Dict[Tuple[int, int], float] = {}
            for (u, v) in pairs:
                d = abs(v - u)
                base = 1.0 / (1.0 + float(d))
                wtab[(u, v)] = base ** (k + 1)
            tables.append(wtab)
        return tables

    # ---------------------- circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRXJ-CPD ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flattened parameters of shape (n_params,).
                Layout per layer l=0..L-1:
                    beta[0:R], alpha[0:R], delta_bin[0:D], kappa[0:G], eta
        """
        # Prepare HF reference (fill lowest spin-orbitals)
        n_fill = min(self.n_qubits, max(0, self.hamiltonian.get_electrons()))
        if n_fill > 0:
            for w in range(n_fill):
                qml.PauliX(wires=w)

        # Parameter slicing
        idx = 0
        for ell in range(self.L):
            beta = [params[idx + k] for k in range(self.R)]
            idx += self.R
            alpha = [params[idx + k] for k in range(self.R)]
            idx += self.R
            delta_bins = [params[idx + d] for d in range(self.D)]
            idx += self.D
            kappa = [params[idx + g] for g in range(self.G)]
            idx += self.G
            eta = params[idx]
            idx += 1

            # 1) XY singles-like block with effective theta per (i,a), applied on both spins
            for (i, a) in self._pairs_xy:
                theta_eff = 0.0
                for k in range(self.R):
                    theta_eff += beta[k] * self._Wxy[k][(i, a)]
                b = self._xy_bins.get((i, a), 0)
                if self.D > 0:
                    theta_eff += delta_bins[b]
                # alpha channel
                ia = i
                aa = a
                if ia < self.n_qubits and aa < self.n_qubits:
                    qml.IsingXX(phi=-2.0 * theta_eff, wires=[ia, aa])
                    qml.IsingYY(phi=-2.0 * theta_eff, wires=[ia, aa])
                # beta channel
                ib = i + self._m
                ab = a + self._m
                if ib < self.n_qubits and ab < self.n_qubits:
                    qml.IsingXX(phi=-2.0 * theta_eff, wires=[ib, ab])
                    qml.IsingYY(phi=-2.0 * theta_eff, wires=[ib, ab])

            # 2) ZZ density-density block with effective gamma per (p,q):
            #    (Zpα+Zpβ)(Zqα+Zqβ) = ZZ_{pα,qα} + ZZ_{pα,qβ} + ZZ_{pβ,qα} + ZZ_{pβ,qβ}
            for (p, q) in self._pairs_zz:
                gamma_eff = 0.0
                for k in range(self.R):
                    gamma_eff += alpha[k] * self._Wzz[k][(p, q)]
                pa = p
                qa = q
                pb = p + self._m
                qb = q + self._m
                # alpha-alpha
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * gamma_eff, wires=[pa, qa])
                # alpha-beta
                if pa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * gamma_eff, wires=[pa, qb])
                # beta-alpha
                if pb < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * gamma_eff, wires=[pb, qa])
                # beta-beta
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * gamma_eff, wires=[pb, qb])

            # 3) Pair micro-layer groups: XY on spatial pairs for both spins with shared kappa_g
            for g in range(self.G):
                kappa_g = kappa[g]
                for (p, q) in self._groups[g]:
                    # alpha channel
                    pa = p
                    qa = q
                    if pa < self.n_qubits and qa < self.n_qubits:
                        qml.IsingXX(phi=-2.0 * kappa_g, wires=[pa, qa])
                        qml.IsingYY(phi=-2.0 * kappa_g, wires=[pa, qa])
                    # beta channel
                    pb = p + self._m
                    qb = q + self._m
                    if pb < self.n_qubits and qb < self.n_qubits:
                        qml.IsingXX(phi=-2.0 * kappa_g, wires=[pb, qb])
                        qml.IsingYY(phi=-2.0 * kappa_g, wires=[pb, qb])

            # 4) On-site ZZ pairing across spins per spatial orbital with shared eta
            for p in range(self.n_orb):
                pa = p
                pb = p + self._m
                if pa < self.n_qubits and pb < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * eta, wires=[pa, pb])
