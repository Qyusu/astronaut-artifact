from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2UG1JRank1CABoosterShadow(BaseVQEAnsatz):
    """S2‑UG1‑J + Rank‑1 UG Correction + Commute‑Aware Booster + Shadow S^2 Safeguards

    A hardware-efficient, spin-adapted ansatz that composes:
      - Seed spin-tied Givens (reference boosters) + on-site Jastrow
      - UG1 (spin-adapted nearest-neighbour orbital rotations)
      - Distance-binned Jastrow with a commute-aware booster micro-layer
      - Rank-1 spin-tied Givens chain in commuting matchings

    Defaults are chosen to be accurate and symmetry-safe (rho=1.0).

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian (active space aware)
        k_ref (int, optional): number of seed occupied-virtual pairs. Default: 2
        use_seed_layer (bool, optional): include the seed layer. Default: True
        use_ug1 (bool, optional): include UG1 orbital rotation chain. Default: True
        use_jastrow (bool, optional): include Jastrow blocks. Default: True
        use_booster (bool, optional): include commute-aware booster micro-layer. Default: True
        rho (float, optional): booster cancellation factor (1.0 => S^2-conserving). Default: 1.0
        rank1_layers (int, optional): number of rank-1 commuting matchings. Default: 2
        rank1_pairs_per_layer (Optional[int], optional): max pairs per rank-1 matching. Default: None (set to min(m//2, 6))
        jastrow_weighting (str, optional): 'coulombic' or 'uniform'. Default: 'coulombic'
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        k_ref: int = 2,
        use_seed_layer: bool = True,
        use_ug1: bool = True,
        use_jastrow: bool = True,
        use_booster: bool = True,
        rho: float = 1.0,
        rank1_layers: int = 2,
        rank1_pairs_per_layer: Optional[int] = None,
        jastrow_weighting: str = "coulombic",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        # electrons for HF init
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
        self.use_booster = bool(use_booster)
        self.rho = float(rho)
        self.rank1_layers = max(0, int(rank1_layers))
        self.rank1_pairs_per_layer = (
            min(self.n_spatial_orbitals // 2, 6)
            if rank1_pairs_per_layer is None
            else max(0, int(rank1_pairs_per_layer))
        )
        self.jastrow_weighting = jastrow_weighting if jastrow_weighting in ("coulombic", "uniform") else "coulombic"

        # Precompute HF state (interleaved spin ordering: [a0,b0,a1,b1,...])
        self.hf_state: List[int] = self._build_hf_state()

        # Precompute wire helpers
        self.alpha = lambda i: 2 * i
        self.beta = lambda i: 2 * i + 1

        # Seed pairs: (HOMO-k, LUMO+k)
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

        # Distance-binned sets
        # Jastrow bins: d=1, d in {2,3}, d>=4
        self.jastrow_bins = ("d1", "d23", "d4p")
        self.jastrow_pairs_by_bin: Dict[str, List[Tuple[int, int]]] = {
            "d1": [],
            "d23": [],
            "d4p": [],
        }
        # Build spin-orbital pairs grouped by spatial distance
        self._build_jastrow_pairs_by_bin()

        # Booster bins and commute-aware disjoint matchings per bin (spatial pairs)
        # Booster applies only for d>=2 bins by default
        self.booster_bins = ("d23", "d4p")
        self.booster_pairs_by_bin: Dict[str, List[Tuple[int, int]]] = {"d23": [], "d4p": []}
        self._build_booster_matchings()

        # Rank-1 Givens commuting chains (even-odd, odd-even) with cap per layer
        self.rank1_layers_pairs: List[List[Tuple[int, int]]] = []
        if self.rank1_layers > 0 and self.n_spatial_orbitals >= 2:
            # Layer 0: (0,1),(2,3),...
            layer0 = [(i, i + 1) for i in range(0, self.n_spatial_orbitals - 1, 2)]
            # Layer 1: (1,2),(3,4),...
            layer1 = [(i, i + 1) for i in range(1, self.n_spatial_orbitals - 1, 2)]
            all_layers = [layer0, layer1]
            for l in range(self.rank1_layers):
                base = all_layers[l % 2]
                capped = base[: self.rank1_pairs_per_layer]
                if capped:
                    self.rank1_layers_pairs.append(capped)

        # Parameter layout (1D params vector):
        # [ seed: 2*len(seed_pairs) | ug1: len(ug1_pairs) | kappa: len(booster_bins) |
        #   lambda: len(jastrow_bins) | rank1: sum(len(layer)) ]
        self.param_slices: Dict[str, Tuple[int, int]] = {}
        cursor = 0

        # seed block: each seed has (theta_seed, phi_seed)
        if self.seed_pairs:
            n_seed = 2 * len(self.seed_pairs)
            self.param_slices["seed"] = (cursor, cursor + n_seed)
            cursor += n_seed

        # ug1 block
        if self.ug1_pairs:
            n_ug1 = len(self.ug1_pairs)
            self.param_slices["ug1"] = (cursor, cursor + n_ug1)
            cursor += n_ug1

        # booster kappa block (per bin)
        if self.use_booster and any(self.booster_pairs_by_bin[b] for b in self.booster_bins):
            n_kappa = len(self.booster_bins)
            self.param_slices["kappa"] = (cursor, cursor + n_kappa)
            cursor += n_kappa

        # jastrow lambda block (per bin)
        if self.use_jastrow and any(self.jastrow_pairs_by_bin[b] for b in self.jastrow_bins):
            n_lambda = len(self.jastrow_bins)
            self.param_slices["lambda"] = (cursor, cursor + n_lambda)
            cursor += n_lambda

        # rank-1 block
        if self.rank1_layers_pairs:
            n_rank1 = sum(len(layer) for layer in self.rank1_layers_pairs)
            self.param_slices["rank1"] = (cursor, cursor + n_rank1)
            cursor += n_rank1

        # total params
        self.n_params = max(1, cursor)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-UG1-J + Rank-1 + Booster ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # --- Prepare HF reference state ---
        qml.BasisState(state=qml.numpy.array(self.hf_state, dtype=int), wires=list(range(self.n_qubits)))

        # Helper lambdas (local for clarity)
        a = self.alpha
        b = self.beta

        # --- Seed layer: spin-tied Givens + on-site Jastrow ---
        if "seed" in self.param_slices:
            s0, s1 = self.param_slices["seed"]
            idx = s0
            for (i, a_orb) in self.seed_pairs:
                theta_seed = params[idx]
                phi_seed = params[idx + 1]
                idx += 2
                # Givens (spin adapted) between spatial i and a_orb
                qml.OrbitalRotation(phi=theta_seed, wires=[a(i), b(i), a(a_orb), b(a_orb)])
                # on-site Jastrow on (i) and (a_orb)
                if self.use_jastrow:
                    qml.IsingZZ(phi=phi_seed, wires=[a(i), b(i)])
                    qml.IsingZZ(phi=phi_seed, wires=[a(a_orb), b(a_orb)])

        # --- UG1: nearest-neighbour orbital rotations (spin-tied) ---
        if "ug1" in self.param_slices:
            u0, u1 = self.param_slices["ug1"]
            for k, (i, j) in enumerate(self.ug1_pairs):
                phi = params[u0 + k]
                qml.OrbitalRotation(phi=phi, wires=[a(i), b(i), a(j), b(j)])

        # --- Jastrow d=1 (nearest, separate bin) ---
        if "lambda" in self.param_slices and self.use_jastrow:
            l0, l1 = self.param_slices["lambda"]
            # bin order: ("d1", "d23", "d4p")
            lam_d1 = params[l0 + 0]
            for (p, q) in self.jastrow_pairs_by_bin["d1"]:
                w = self._pair_weight(abs(self._spatial_of(p) - self._spatial_of(q)))
                qml.IsingZZ(phi=lam_d1 * w, wires=[p, q])

        # --- Commute-aware booster + Jastrow for d in {2:3, >=4} ---
        # Per bin: forward spin-conserving singles, Jastrow, backward with rho factor
        if self.use_booster and "lambda" in self.param_slices and "kappa" in self.param_slices:
            k0, k1 = self.param_slices["kappa"]
            l0, l1 = self.param_slices["lambda"]
            # mapping of bin index for kappa and lambda
            # kappa bins order: ("d23", "d4p")
            # lambda bins order: ("d1", "d23", "d4p") -> indices 1 and 2 here
            for bi, bname in enumerate(self.booster_bins):
                kappa = params[k0 + bi]
                lam = params[l0 + (1 + bi)]
                # Forward: disjoint spatial pairs per bin (commuting)
                for (i, j) in self.booster_pairs_by_bin[bname]:
                    qml.SingleExcitation(phi=kappa, wires=[a(i), a(j)])
                    qml.SingleExcitation(phi=kappa, wires=[b(i), b(j)])
                # Jastrow on all spin-orbital pairs in this bin
                for (p, q) in self._spin_pairs_from_bin(bname):
                    w = self._pair_weight(abs(self._spatial_of(p) - self._spatial_of(q)))
                    qml.IsingZZ(phi=lam * w, wires=[p, q])
                # Backward (partial undo) with factor rho to conserve S^2 at rho=1
                back = -self.rho * kappa
                for (i, j) in self.booster_pairs_by_bin[bname]:
                    qml.SingleExcitation(phi=back, wires=[a(i), a(j)])
                    qml.SingleExcitation(phi=back, wires=[b(i), b(j)])

        # --- Rank-1 spin-tied Givens chain (commuting matchings) ---
        if "rank1" in self.param_slices:
            r0, r1 = self.param_slices["rank1"]
            idx = r0
            for layer_pairs in self.rank1_layers_pairs:
                for (i, j) in layer_pairs:
                    phi = params[idx]
                    idx += 1
                    qml.OrbitalRotation(phi=phi, wires=[a(i), b(i), a(j), b(j)])

    # ----------------------------
    # Helper methods (classical)
    # ----------------------------
    def _build_hf_state(self) -> List[int]:
        """Construct interleaved-spin HF bitstring: fill alpha first, then beta to match total electrons."""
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
        # Iterate spin-orbital pairs P<Q; classify by spatial distance
        n = self.n_spin_orbitals
        for P in range(n):
            for Q in range(P + 1, n):
                d = abs(self._spatial_of(P) - self._spatial_of(Q))
                if d == 0:
                    # on-site handled in seed; skip here
                    continue
                if d == 1:
                    self.jastrow_pairs_by_bin["d1"].append((P, Q))
                elif d in (2, 3):
                    self.jastrow_pairs_by_bin["d23"].append((P, Q))
                else:
                    self.jastrow_pairs_by_bin["d4p"].append((P, Q))

    def _spin_pairs_from_bin(self, bin_name: str) -> List[Tuple[int, int]]:
        return self.jastrow_pairs_by_bin.get(bin_name, [])

    def _build_booster_matchings(self) -> None:
        # Build spatial edge lists per bin, then select a greedy maximal matching (disjoint pairs)
        edges: Dict[str, List[Tuple[int, int]]] = {"d23": [], "d4p": []}
        m = self.n_spatial_orbitals
        for i in range(m):
            for j in range(i + 1, m):
                d = abs(j - i)
                if d in (2, 3):
                    edges["d23"].append((i, j))
                elif d >= 4:
                    edges["d4p"].append((i, j))
        # Simple magnitude-aware order: shorter distance first
        for key in edges:
            edges[key].sort(key=lambda pair: pair[1] - pair[0])
            self.booster_pairs_by_bin[key] = self._maximal_matching(edges[key])

    def _maximal_matching(self, edge_list: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        used = set()
        matching: List[Tuple[int, int]] = []
        for (u, v) in edge_list:
            if u not in used and v not in used:
                matching.append((u, v))
                used.add(u)
                used.add(v)
        return matching
