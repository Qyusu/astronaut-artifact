from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LR_XG_J2_3Z(BaseVQEAnsatz):
    """LR-XG-J2-3Z ansatz

    Layers (per formula, rightmost acts first inside the product):
      - One-shot spin-adapted delocalizer U_deloc^SA(G2) (global basis change)
      - Repeated L times per layer (inner to outer):
          UG^SA (linear-depth Givens ladder)
          U_pairZ (on-site alpha-beta ZZ)
          U_J^{S,grp} (grouped spin-adapted Jastrow by distance/color)
          U_hex^{grp} (grouped Heisenberg-like exchange per spin channel)
          U_PEX^{grp} (grouped singlet pair-exchange)
          U3^{grp} (grouped sparse three-body diagonal correlators)
      - Optional low-rank mid-circuit one-body factors can be enabled.

    The construction adapts automatically to the number of qubits and preserves
    particle number and S_z; spin symmetry is promoted via spin-tied operations.

    Hyperparameters are chosen for strong accuracy by default: L=4, grouped-J2 range=2,
    HEX/PEX short-range, triples enabled for small-to-medium active spaces.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 4,
        deloc_depth: int = 1,
        jastrow_range: int = 2,
        hex_range: int = 1,
        pex_range: int = 1,
        include_u3: Optional[bool] = None,
        triple_range: int = 1,
        low_rank_R: int = 0,
        low_rank_frequency: int = 0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)
        self.n_electrons: int = max(0, int(self.hamiltonian.get_electrons()))

        # Depth / ranges
        self.L: int = max(1, int(L))
        self.deloc_depth: int = max(1, int(deloc_depth))
        self.jastrow_range: int = max(1, int(jastrow_range))
        self.hex_range: int = max(1, int(hex_range))
        self.pex_range: int = max(1, int(pex_range))
        self.triple_range: int = max(1, int(triple_range))
        self.low_rank_R: int = max(0, int(low_rank_R))
        self.low_rank_frequency: int = max(0, int(low_rank_frequency))

        # Enable triples by default for moderate active spaces to boost accuracy
        if include_u3 is None:
            self.include_u3: bool = self.n_spatial <= 16
        else:
            self.include_u3: bool = bool(include_u3)

        # Helper builders
        def brickwork_pairs(n_spatial: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            even = [(i, i + 1) for i in range(0, n_spatial - 1, 2)]
            odd = [(i, i + 1) for i in range(1, n_spatial - 1, 2)]
            return even, odd

        def distance_pairs(n_spatial: int, d: int) -> List[Tuple[int, int]]:
            return [(i, i + d) for i in range(0, n_spatial - d)]

        def group_pairs_by_distance_and_color(n_spatial: int, max_range: int) -> List[List[Tuple[int, int]]]:
            # Two-color groups per distance to avoid conflicts
            groups: List[List[Tuple[int, int]]] = []
            for d in range(1, min(max_range, n_spatial - 1) + 1):
                all_pairs = distance_pairs(n_spatial, d)
                g0 = [(i, j) for (i, j) in all_pairs if i % 2 == 0]
                g1 = [(i, j) for (i, j) in all_pairs if i % 2 == 1]
                if len(g0) > 0:
                    groups.append(g0)
                if len(g1) > 0:
                    groups.append(g1)
            return groups

        def grouped_triples(n_spatial: int) -> List[List[Tuple[int, int, int]]]:
            # Contiguous triples grouped by starting-index parity
            triples = [(i, i + 1, i + 2) for i in range(0, max(0, n_spatial - 2))]
            g0 = [(p, q, r) for (p, q, r) in triples if p % 2 == 0]
            g1 = [(p, q, r) for (p, q, r) in triples if p % 2 == 1]
            groups: List[List[Tuple[int, int, int]]] = []
            if len(g0) > 0:
                groups.append(g0)
            if len(g1) > 0:
                groups.append(g1)
            return groups

        # One-shot global delocalizer layers using distances [1, 2, 4, ...] up to depth
        self.deloc_one_shot_layers: List[List[Tuple[int, int]]] = []
        dl_dists: List[int] = []
        d_val = 1
        for _ in range(self.deloc_depth):
            if d_val <= self.n_spatial - 1:
                dl_dists.append(d_val)
            d_val *= 2
        for d in dl_dists:
            pairs_d = distance_pairs(self.n_spatial, d)
            # two colors per layer for safety
            layer0 = [(i, j) for (i, j) in pairs_d if i % 2 == 0]
            layer1 = [(i, j) for (i, j) in pairs_d if i % 2 == 1]
            if len(layer0) > 0:
                self.deloc_one_shot_layers.append(layer0)
            if len(layer1) > 0:
                self.deloc_one_shot_layers.append(layer1)

        # Per-layer Givens ladder (nearest-neighbor): even then odd
        self.givens_even, self.givens_odd = brickwork_pairs(self.n_spatial)

        # Grouped pair sets for Jastrow/HEX/PEX
        self.groups_J: List[List[Tuple[int, int]]] = group_pairs_by_distance_and_color(
            self.n_spatial, self.jastrow_range
        )
        self.groups_hex: List[List[Tuple[int, int]]] = group_pairs_by_distance_and_color(
            self.n_spatial, self.hex_range
        )
        self.groups_pex: List[List[Tuple[int, int]]] = group_pairs_by_distance_and_color(
            self.n_spatial, self.pex_range
        )

        # Grouped triples
        self.groups_triples: List[List[Tuple[int, int, int]]] = (
            grouped_triples(self.n_spatial) if self.include_u3 else []
        )

        # Optional low-rank mid-circuit factor pairs (deterministic far pairs)
        def mid_factor_pairs(R: int) -> List[Tuple[int, int]]:
            pairs: List[Tuple[int, int]] = []
            max_R = min(R, self.n_spatial // 2)
            for k in range(max_R):
                pairs.append((k, self.n_spatial - 1 - k))
            return pairs

        self.mid_pairs: List[Tuple[int, int]] = mid_factor_pairs(self.low_rank_R) if self.low_rank_R > 0 else []
        # Apply on every 'low_rank_frequency' layers if enabled
        self.mid_apply_layers: List[int] = []
        if self.low_rank_R > 0 and self.low_rank_frequency > 0:
            for l in range(self.L):
                if (l + 1) % self.low_rank_frequency == 0:
                    self.mid_apply_layers.append(l)

        # Count parameters
        n_deloc_params = sum(len(s) for s in self.deloc_one_shot_layers)
        n_givens_per_layer = len(self.givens_even) + len(self.givens_odd)  # equals n_spatial-1
        n_pairZ_per_layer = self.n_spatial
        n_J_groups_per_layer = len(self.groups_J)
        n_hex_groups_per_layer = len(self.groups_hex)
        n_pex_groups_per_layer = len(self.groups_pex)
        n_u3_groups_per_layer = len(self.groups_triples)
        n_mid_params_total = len(self.mid_pairs) * len(self.mid_apply_layers)

        self.n_params_layer = (
            n_givens_per_layer
            + n_pairZ_per_layer
            + n_J_groups_per_layer
            + n_hex_groups_per_layer
            + n_pex_groups_per_layer
            + n_u3_groups_per_layer
        )
        self.n_params = n_deloc_params + self.L * self.n_params_layer + n_mid_params_total

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the LR-XG-J2-3Z circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        def wires_spatial(p: int) -> Tuple[int, int]:
            # Interleaved spin ordering (alpha, beta)
            return 2 * p, 2 * p + 1

        # Hartree–Fock initialization: occupy lowest n_electrons spin orbitals
        for w in range(min(self.n_electrons, self.n_spin_orbitals)):
            qml.PauliX(wires=w)

        idx = 0

        # One-shot delocalizer U_deloc^SA(G2) with spin-tied orbital rotations
        for layer_pairs in self.deloc_one_shot_layers:
            for (p, q) in layer_pairs:
                phi = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qa, qb = wires_spatial(q)
                qml.OrbitalRotation(phi=phi, wires=[pa, pb, qa, qb])

        # L macro-layers
        for l in range(self.L):
            # UG^SA: nearest-neighbor Givens ladder (even, then odd)
            for (p, q) in self.givens_even:
                theta = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qa, qb = wires_spatial(q)
                qml.OrbitalRotation(phi=theta, wires=[pa, pb, qa, qb])
            for (p, q) in self.givens_odd:
                theta = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qa, qb = wires_spatial(q)
                qml.OrbitalRotation(phi=theta, wires=[pa, pb, qa, qb])

            # U_pairZ: on-site alpha-beta ZZ per spatial orbital
            for p in range(self.n_spatial):
                zeta = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qml.IsingZZ(phi=zeta / 2.0, wires=[pa, pb])

            # U_J^{S,grp}: grouped Jastrow (sum of four ZZ per spatial pair)
            for group in self.groups_J:
                eta = params[idx]
                idx += 1
                for (p, q) in group:
                    pa, pb = wires_spatial(p)
                    qa, qb = wires_spatial(q)
                    qml.IsingZZ(phi=eta / 2.0, wires=[pa, qa])
                    qml.IsingZZ(phi=eta / 2.0, wires=[pa, qb])
                    qml.IsingZZ(phi=eta / 2.0, wires=[pb, qa])
                    qml.IsingZZ(phi=eta / 2.0, wires=[pb, qb])

            # U_hex^{grp}: Heisenberg-like per spin channel (XX+YY+ZZ)
            for group in self.groups_hex:
                chi = params[idx]
                idx += 1
                for (p, q) in group:
                    for s in (0, 1):
                        i = 2 * p + s
                        j = 2 * q + s
                        qml.IsingXX(phi=chi, wires=[i, j])
                        qml.IsingYY(phi=chi, wires=[i, j])
                        qml.IsingZZ(phi=chi, wires=[i, j])

            # U_PEX^{grp}: singlet pair exchange
            for group in self.groups_pex:
                kappa = params[idx]
                idx += 1
                for (p, q) in group:
                    pa, pb = wires_spatial(p)
                    qa, qb = wires_spatial(q)
                    qml.DoubleExcitation(phi=kappa, wires=[pa, pb, qa, qb])

            # U3^{grp}: grouped three-body diagonal correlators (ZZZ via MultiRZ)
            for group in self.groups_triples:
                xi = params[idx]
                idx += 1
                for (p, q, r) in group:
                    for sp in (0, 1):
                        for sq in (0, 1):
                            for sr in (0, 1):
                                wp = 2 * p + sp
                                wq = 2 * q + sq
                                wr = 2 * r + sr
                                qml.MultiRZ(theta=xi / 4.0, wires=[wp, wq, wr])

            # Optional mid-circuit low-rank one-body factors (spin-symmetric singles)
            if l in getattr(self, "mid_apply_layers", []):
                for (p, q) in getattr(self, "mid_pairs", []):
                    phi_lr = params[idx]
                    idx += 1
                    pa, pb = wires_spatial(p)
                    qa, qb = wires_spatial(q)
                    qml.SingleExcitation(phi=phi_lr, wires=[pa, qa])
                    qml.SingleExcitation(phi=phi_lr, wires=[pb, qb])

        return None
