from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2SigmaPiUG1JAdaptiveRankKEchoBooster(BaseVQEAnsatz):
    """S2-σπ-UG1-J (Adaptive Rank-k Cross‑Mix) + Long‑Range Echo Booster (Spin‑Pure Pipeline)

    Spin-adapted, hardware-efficient ansatz with:
      - Seed spin-tied Givens on selected occupied/virtual pairs + on-site Jastrow
      - UG1 nearest-neighbour orbital rotations (spin-tied)
      - CAS Jastrow (distance-binned)
      - Adaptive σ/π cross-mix (rank-k commuting matchings)
      - Long-range echo booster (forward singles + Jastrow + echoed back with rho=1 for S^2 safety)

    Defaults are number-of-qubits agnostic and chosen for accuracy while preserving spin symmetry.

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian
        k_ref (int, optional): number of seed occupied-virtual pairs. Default: 2
        use_seed_layer (bool, optional): include the seed layer. Default: True
        use_ug1 (bool, optional): include UG1 spin-tied nearest-neighbour rotations. Default: True
        use_jastrow (bool, optional): include Jastrow layers. Default: True
        use_echo_booster (bool, optional): include long-range echo booster. Default: True
        rho_d23 (float, optional): echo factor for distances 2-3 (1.0 keeps S^2 exact). Default: 1.0
        rho_d4p (float, optional): echo factor for distances >=4. Default: 1.0
        rank_k (int, optional): number of σ/π cross-mix commuting layers. Default: 2
        cross_pairs_per_layer (Optional[int], optional): cap pairs per cross-mix layer; Default: None (set to min(m//2, 6))
        jastrow_weighting (str, optional): 'coulombic' or 'uniform' weights by spatial distance. Default: 'coulombic'
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        k_ref: int = 2,
        use_seed_layer: bool = True,
        use_ug1: bool = True,
        use_jastrow: bool = True,
        use_echo_booster: bool = True,
        rho_d23: float = 1.0,
        rho_d4p: float = 1.0,
        rank_k: int = 2,
        cross_pairs_per_layer: Optional[int] = None,
        jastrow_weighting: str = "coulombic",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        # electrons for HF init (active if available)
        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or int(ne_act) <= 0:
            ne = int(self.hamiltonian.get_electrons())
        else:
            ne = int(ne_act)
        self.n_electrons: int = max(0, min(ne, self.n_spin_orbitals))

        # hyperparameters
        self.k_ref = max(0, int(k_ref))
        self.use_seed_layer = bool(use_seed_layer)
        self.use_ug1 = bool(use_ug1)
        self.use_jastrow = bool(use_jastrow)
        self.use_echo_booster = bool(use_echo_booster)
        self.rho_d23 = float(rho_d23)
        self.rho_d4p = float(rho_d4p)
        self.rank_k = max(0, int(rank_k))
        self.cross_pairs_per_layer = (
            min(self.n_spatial_orbitals // 2, 6)
            if cross_pairs_per_layer is None
            else max(0, int(cross_pairs_per_layer))
        )
        self.jastrow_weighting = jastrow_weighting if jastrow_weighting in ("coulombic", "uniform") else "coulombic"

        # precompute HF reference state (interleaved spin ordering: a0,b0,a1,b1,...)
        self.hf_state: List[int] = self._build_hf_state()

        # wire helpers
        self.alpha = lambda i: 2 * i
        self.beta = lambda i: 2 * i + 1

        # Seed pairs around HOMO-LUMO
        self.seed_pairs: List[Tuple[int, int]] = []
        if self.use_seed_layer and self.n_spatial_orbitals >= 2:
            n_alpha = (self.n_electrons + 1) // 2
            homo = max(0, min(self.n_spatial_orbitals - 1, n_alpha - 1))
            lumo = min(self.n_spatial_orbitals - 1, homo + 1)
            for k in range(self.k_ref):
                i = max(0, homo - k)
                a = min(self.n_spatial_orbitals - 1, lumo + k)
                if i < a and (i, a) not in self.seed_pairs:
                    self.seed_pairs.append((i, a))

        # UG1 nearest-neighbour spatial pairs
        self.ug1_pairs: List[Tuple[int, int]] = []
        if self.use_ug1 and self.n_spatial_orbitals >= 2:
            self.ug1_pairs = [(i, i + 1) for i in range(self.n_spatial_orbitals - 1)]

        # Build Jastrow spin-orbital pairs grouped by spatial distance
        self.jastrow_bins = ("d1", "d23", "d4p")
        self.jastrow_pairs_by_bin: Dict[str, List[Tuple[int, int]]] = {"d1": [], "d23": [], "d4p": []}
        self._build_jastrow_pairs_by_bin()

        # Echo booster: commuting matchings per distance bin for spatial pairs
        self.booster_bins = ("d23", "d4p")
        self.booster_pairs_by_bin: Dict[str, List[Tuple[int, int]]] = {"d23": [], "d4p": []}
        self._build_booster_matchings()

        # σ/π partitions and adaptive cross-mix commuting layers
        self.crossmix_layers_pairs: List[List[Tuple[int, int]]] = []
        if self.rank_k > 0 and self.n_spatial_orbitals >= 2:
            sigma_set, pi_set = self._sigma_pi_partition()
            base_pairs = self._greedy_sigma_pi_pairs(sigma_set, pi_set)
            # create up to rank_k disjoint matchings by alternating residual maximal matchings
            residual = base_pairs[:]
            for _ in range(self.rank_k):
                layer = self._maximal_matching(residual)
                if not layer:
                    break
                layer = layer[: self.cross_pairs_per_layer]
                self.crossmix_layers_pairs.append(layer)
                # remove used vertices from residual
                used = set()
                for (u, v) in layer:
                    used.add(u)
                    used.add(v)
                residual = [(u, v) for (u, v) in residual if u not in used and v not in used]

        # Parameter layout and total count
        # Blocks:
        #   seed: for each (i,a): (theta_seed, phi_seed) -> 2 params per pair
        #   ug1: 1 param per NN pair
        #   jastrow lambdas: 3 bins (d1,d23,d4p)
        #   booster kappa: 2 bins (d23,d4p) (echo factors rho_d* are hyperparams)
        #   crossmix: 1 param per pair in each matching layer
        self.param_slices: Dict[str, Tuple[int, int]] = {}
        cursor = 0

        if self.seed_pairs:
            n = 2 * len(self.seed_pairs)
            self.param_slices["seed"] = (cursor, cursor + n)
            cursor += n

        if self.ug1_pairs:
            n = len(self.ug1_pairs)
            self.param_slices["ug1"] = (cursor, cursor + n)
            cursor += n

        if self.use_jastrow and any(self.jastrow_pairs_by_bin[b] for b in self.jastrow_bins):
            # one lambda per bin (d1,d23,d4p)
            n = 3
            self.param_slices["lambda"] = (cursor, cursor + n)
            cursor += n

        if self.use_echo_booster and (self.booster_pairs_by_bin["d23"] or self.booster_pairs_by_bin["d4p"]):
            # two kappas (d23, d4p)
            n = 2
            self.param_slices["kappa"] = (cursor, cursor + n)
            cursor += n

        if self.crossmix_layers_pairs:
            n = sum(len(layer) for layer in self.crossmix_layers_pairs)
            self.param_slices["crossmix"] = (cursor, cursor + n)
            cursor += n

        self.n_params = max(1, cursor)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-σπ-UG1-J + Adaptive Rank-k Cross-Mix + Echo Booster ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # Prepare RHF-like interleaved-spin reference state
        qml.BasisState(state=qml.numpy.array(self.hf_state, dtype=int), wires=list(range(self.n_qubits)))

        a = self.alpha
        b = self.beta

        # Seed layer: spin-tied Givens + on-site Jastrow
        if "seed" in self.param_slices:
            s0, s1 = self.param_slices["seed"]
            idx = s0
            for (i, aa) in self.seed_pairs:
                theta_seed = params[idx]
                phi_seed = params[idx + 1]
                idx += 2
                qml.OrbitalRotation(phi=theta_seed, wires=[a(i), b(i), a(aa), b(aa)])
                if self.use_jastrow:
                    qml.IsingZZ(phi=phi_seed, wires=[a(i), b(i)])
                    qml.IsingZZ(phi=phi_seed, wires=[a(aa), b(aa)])

        # UG1: nearest-neighbour orbital rotations (spin-tied)
        if "ug1" in self.param_slices:
            u0, u1 = self.param_slices["ug1"]
            for k, (i, j) in enumerate(self.ug1_pairs):
                phi = params[u0 + k]
                qml.OrbitalRotation(phi=phi, wires=[a(i), b(i), a(j), b(j)])

        # Jastrow d=1
        if "lambda" in self.param_slices and self.use_jastrow:
            l0, l1 = self.param_slices["lambda"]
            lam_d1 = params[l0 + 0]
            for (p, q) in self.jastrow_pairs_by_bin["d1"]:
                w = self._pair_weight(abs(self._spatial_of(p) - self._spatial_of(q)))
                qml.IsingZZ(phi=lam_d1 * w, wires=[p, q])

        # Adaptive σ/π cross-mix (commuting matchings)
        if "crossmix" in self.param_slices:
            c0, c1 = self.param_slices["crossmix"]
            idx = c0
            for layer_pairs in self.crossmix_layers_pairs:
                for (i, j) in layer_pairs:
                    phi = params[idx]
                    idx += 1
                    qml.OrbitalRotation(phi=phi, wires=[a(i), b(i), a(j), b(j)])

        # Echo booster + distance-binned Jastrow for d in {2:3, >=4}
        if self.use_echo_booster and "kappa" in self.param_slices and "lambda" in self.param_slices:
            k0, k1 = self.param_slices["kappa"]
            l0, l1 = self.param_slices["lambda"]
            # bins mapping: kappa -> (d23 index 0, d4p index 1); lambda -> (d1=0, d23=1, d4p=2)
            # d23
            if self.booster_pairs_by_bin["d23"]:
                kappa = params[k0 + 0]
                lam = params[l0 + 1]
                for (i, j) in self.booster_pairs_by_bin["d23"]:
                    qml.SingleExcitation(phi=kappa, wires=[a(i), a(j)])
                    qml.SingleExcitation(phi=kappa, wires=[b(i), b(j)])
                for (p, q) in self.jastrow_pairs_by_bin["d23"]:
                    w = self._pair_weight(abs(self._spatial_of(p) - self._spatial_of(q)))
                    qml.IsingZZ(phi=lam * w, wires=[p, q])
                back = -self.rho_d23 * kappa
                for (i, j) in self.booster_pairs_by_bin["d23"]:
                    qml.SingleExcitation(phi=back, wires=[a(i), a(j)])
                    qml.SingleExcitation(phi=back, wires=[b(i), b(j)])
            # d4p
            if self.booster_pairs_by_bin["d4p"]:
                kappa = params[k0 + 1]
                lam = params[l0 + 2]
                for (i, j) in self.booster_pairs_by_bin["d4p"]:
                    qml.SingleExcitation(phi=kappa, wires=[a(i), a(j)])
                    qml.SingleExcitation(phi=kappa, wires=[b(i), b(j)])
                for (p, q) in self.jastrow_pairs_by_bin["d4p"]:
                    w = self._pair_weight(abs(self._spatial_of(p) - self._spatial_of(q)))
                    qml.IsingZZ(phi=lam * w, wires=[p, q])
                back = -self.rho_d4p * kappa
                for (i, j) in self.booster_pairs_by_bin["d4p"]:
                    qml.SingleExcitation(phi=back, wires=[a(i), a(j)])
                    qml.SingleExcitation(phi=back, wires=[b(i), b(j)])

    # ----------------------------
    # Helpers (classical)
    # ----------------------------
    def _build_hf_state(self) -> List[int]:
        """Interleaved-spin RHF bitstring using total/active electrons."""
        n = self.n_spin_orbitals
        m = self.n_spatial_orbitals
        ne = self.n_electrons
        n_alpha = min(m, (ne + 1) // 2)
        n_beta = min(m, ne // 2)
        bits = [0] * n
        for i in range(n_alpha):
            pa = 2 * i
            if pa < n:
                bits[pa] = 1
        for i in range(n_beta):
            pb = 2 * i + 1
            if pb < n:
                bits[pb] = 1
        return bits

    def _spatial_of(self, spin_wire: int) -> int:
        return spin_wire // 2

    def _pair_weight(self, d: int) -> float:
        if self.jastrow_weighting == "coulombic":
            return 1.0 / float(max(1, d) ** 2)
        return 1.0

    def _build_jastrow_pairs_by_bin(self) -> None:
        n = self.n_spin_orbitals
        for P in range(n):
            for Q in range(P + 1, n):
                d = abs(self._spatial_of(P) - self._spatial_of(Q))
                if d == 0:
                    continue
                if d == 1:
                    self.jastrow_pairs_by_bin["d1"].append((P, Q))
                elif d in (2, 3):
                    self.jastrow_pairs_by_bin["d23"].append((P, Q))
                else:
                    self.jastrow_pairs_by_bin["d4p"].append((P, Q))

    def _build_booster_matchings(self) -> None:
        m = self.n_spatial_orbitals
        edges: Dict[str, List[Tuple[int, int]]] = {"d23": [], "d4p": []}
        for i in range(m):
            for j in range(i + 1, m):
                d = j - i
                if d in (2, 3):
                    edges["d23"].append((i, j))
                elif d >= 4:
                    edges["d4p"].append((i, j))
        # prefer shorter distances first for booster
        for key in edges:
            edges[key].sort(key=lambda pr: pr[1] - pr[0])
            self.booster_pairs_by_bin[key] = self._maximal_matching(edges[key])

    def _sigma_pi_partition(self) -> Tuple[List[int], List[int]]:
        """Heuristic σ/π partition: lower half as σ-like (occupied-biased), upper half as π-like (virtual-biased)."""
        m = self.n_spatial_orbitals
        mid = m // 2
        sigma = list(range(0, max(1, mid)))
        pi = list(range(max(1, mid), m))
        # ensure both non-empty if m>=2
        if not sigma and m >= 2:
            sigma = [0]
        if not pi and m >= 2:
            pi = [m - 1]
        return sigma, pi

    def _greedy_sigma_pi_pairs(self, sigma: List[int], pi: List[int]) -> List[Tuple[int, int]]:
        """Score by spatial proximity and create a global order, then return list of candidate cross pairs."""
        cand: List[Tuple[int, int, int]] = []  # (dist, i, j)
        for i in sigma:
            for j in pi:
                d = abs(j - i)
                if d == 0:
                    continue
                cand.append((d, i, j))
        cand.sort(key=lambda x: x[0])
        return [(i, j) for (d, i, j) in cand]

    def _maximal_matching(self, edge_list: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        used = set()
        matching: List[Tuple[int, int]] = []
        for (u, v) in edge_list:
            if u not in used and v not in used:
                matching.append((u, v))
                used.add(u)
                used.add(v)
        return matching
