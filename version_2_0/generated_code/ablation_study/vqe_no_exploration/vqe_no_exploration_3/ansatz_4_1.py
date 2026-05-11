from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SA_PDJ_HEX_3Z_v3(BaseVQEAnsatz):
    """Spin-Adapted Pairing with Adaptive Expectation-Driven Dual-Basis Jastrow,
    Phase-Polynomial Aggregator and Equivariant Fallback (v3).

    This ansatz builds SU(2)-respecting layers composed of:
      - Spin-tied Givens (qml.OrbitalRotation) networks
      - Shallow spin-tied delocalizers (subset of Givens)
      - On-site pair-Z phases (alpha-beta ZZ on each spatial orbital)
      - Spin-adapted local Jastrow (ZZ across alpha/beta pairs of spatial orbitals)
      - Isotropic Heisenberg exchange per spin channel (XX+YY+ZZ)
      - Singlet pair-exchange (DoubleExcitation on (pα,pβ,qα,qβ))
      - Sparse three-body diagonal correlators (MultiRZ on ZZZ)
      - G2† (sparse OrbitalRotation) + truncated diagonal Jastrow + G2 (inverse),
        parameterized with a budgeted set of diagonal pairs.

    Hyperparameters are set with robust defaults and the construction adapts to the
    number of qubits (2 × number of spatial orbitals) automatically.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        jastrow_range: int = 2,
        hex_range: int = 1,
        pex_range: int = 1,
        include_u3: Optional[bool] = None,
        triple_range: int = 1,
        k_g2_layers: int = 2,
        n_diag_max: Optional[int] = None,
        epsilon_target: float = 1e-4,
        safety_factor: float = 3.0,
        ancilla_budget: int = 0,
        use_equivariant_small_g2: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)

        # Layering / ranges (defaults tuned for accuracy vs depth)
        self.L: int = max(1, int(L))
        self.jastrow_range: int = max(1, int(jastrow_range))
        self.hex_range: int = max(1, int(hex_range))
        self.pex_range: int = max(1, int(pex_range))
        self.triple_range: int = max(1, int(triple_range))
        self.k_g2_layers: int = max(1, int(k_g2_layers))
        self.ancilla_budget: int = max(0, int(ancilla_budget))
        self.use_equivariant_small_g2: bool = bool(use_equivariant_small_g2)

        # Defaults for optional components
        if include_u3 is None:
            # U3 triples beneficial for smaller active spaces; scale off by default for larger systems
            self.include_u3: bool = self.n_spatial <= 12
        else:
            self.include_u3: bool = bool(include_u3)

        # Truncation budget knobs (used to size retained diagonal set heuristically here)
        self.epsilon_target: float = float(epsilon_target)
        self.safety_factor: float = float(safety_factor)

        # Build topology helpers
        def brickwork_pairs(n_spatial: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            even = [(i, i + 1) for i in range(0, n_spatial - 1, 2)]
            odd = [(i, i + 1) for i in range(1, n_spatial - 1, 2)]
            return even, odd

        def range_pairs(n_spatial: int, r: int) -> List[Tuple[int, int]]:
            pairs: List[Tuple[int, int]] = []
            for d in range(1, min(r, n_spatial - 1) + 1):
                for i in range(0, n_spatial - d):
                    pairs.append((i, i + d))
            return pairs

        def consecutive_triples(n_spatial: int) -> List[Tuple[int, int, int]]:
            # Basic contiguous triples (more can be added via triple_range if needed)
            return [(i, i + 1, i + 2) for i in range(0, max(0, n_spatial - 2))]

        self.givens_even, self.givens_odd = brickwork_pairs(self.n_spatial)
        self.deloc_pairs: List[Tuple[int, int]] = list(self.givens_even)  # shallow delocalizer

        # Interaction edge sets
        self.E_J: List[Tuple[int, int]] = range_pairs(self.n_spatial, self.jastrow_range)
        self.E_hex: List[Tuple[int, int]] = range_pairs(self.n_spatial, self.hex_range)
        self.E_PEX: List[Tuple[int, int]] = range_pairs(self.n_spatial, self.pex_range)

        # Triples (sparse): contiguous by default
        self.T3: List[Tuple[int, int, int]] = consecutive_triples(self.n_spatial) if self.include_u3 else []

        # G2 sparse layers: alternate even/odd brickwork sublayers
        self.g2_pair_layers: List[List[Tuple[int, int]]] = []
        sublayers = [self.givens_even, self.givens_odd]
        for k in range(self.k_g2_layers):
            self.g2_pair_layers.append(list(sublayers[k % 2]))

        # Retained diagonal pairs for TruncDiag (heuristic proxy of adaptive selection):
        # prioritize short-range pairs, cap by n_diag_max (default 4M, but not exceeding total candidates)
        max_diag_default = min(4 * self.n_spatial, 200)
        self.n_diag_max: int = int(max_diag_default if n_diag_max is None else min(n_diag_max, max_diag_default))
        candidate_diag = list(self.E_J)
        self.diag_pairs: List[Tuple[int, int]] = candidate_diag[: self.n_diag_max]

        # Count parameters per layer
        n_givens_per_layer = len(self.givens_even) + len(self.givens_odd)
        n_deloc_per_layer = len(self.deloc_pairs)
        n_pairZ_per_layer = self.n_spatial
        n_jastrow_per_layer = len(self.E_J)
        n_hex_per_layer = len(self.E_hex)
        n_pex_per_layer = len(self.E_PEX)
        n_triples_per_layer = len(self.T3)
        n_g2_rot_per_layer = sum(len(pl) for pl in self.g2_pair_layers)
        n_diag_keep_per_layer = len(self.diag_pairs)

        self.n_params_layer = (
            (n_triples_per_layer if self.include_u3 else 0)
            + n_pex_per_layer
            + n_g2_rot_per_layer
            + n_diag_keep_per_layer
            + n_hex_per_layer
            + n_jastrow_per_layer
            + n_pairZ_per_layer
            + n_deloc_per_layer
            + n_givens_per_layer
        )
        self.n_params = self.L * self.n_params_layer

        # Cache electron count for HF state prep
        self.n_electrons: int = max(0, int(self.hamiltonian.get_electrons()))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-PDJ-HEX-3Z-v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
                Note: the optimizer updates this array in-place externally.
        """
        # Helper to map spatial orbital index to spin-orbital wires (interleaved ordering)
        def wires_spatial(p: int) -> Tuple[int, int]:
            return 2 * p, 2 * p + 1  # (alpha, beta)

        # Prepare HF reference state |HF> by filling the lowest n_e electrons
        for w in range(min(self.n_electrons, self.n_spin_orbitals)):
            qml.PauliX(wires=w)

        idx = 0

        # Apply L layers (right-most block acts first in circuit order)
        for _layer in range(self.L):
            # U3: sparse three-body diagonal correlators (ZZZ terms across chosen triples)
            if self.include_u3 and len(self.T3) > 0:
                for (p, q, r) in self.T3:
                    xi = params[idx]
                    idx += 1
                    # Apply 8 spin combinations of ZZZ across alpha/beta choices
                    for sp in (0, 1):
                        for sq in (0, 1):
                            for sr in (0, 1):
                                wp = 2 * p + sp
                                wq = 2 * q + sq
                                wr = 2 * r + sr
                                # MultiRZ implements an exp(-i theta/2 ZZZ) (up to convention); use small scaling
                                qml.MultiRZ(theta=xi / 4.0, wires=[wp, wq, wr])

            # U_PEX: singlet pair exchange across spatial-orbital pairs
            for (p, q) in self.E_PEX:
                kappa = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qa, qb = wires_spatial(q)
                qml.DoubleExcitation(phi=kappa, wires=[pa, pb, qa, qb])

            # TruncDiag_{adaptive}: G2 rotations -> diagonal Jastrow (retained) -> inverse G2
            # Forward G2 rotations (sparse layers)
            g2_angles: List[float] = []
            g2_pairs_flat: List[Tuple[int, int]] = []
            for pair_layer in self.g2_pair_layers:
                for (p, q) in pair_layer:
                    gamma = params[idx]
                    idx += 1
                    g2_angles.append(gamma)
                    g2_pairs_flat.append((p, q))
                    pa, pb = wires_spatial(p)
                    qa, qb = wires_spatial(q)
                    qml.OrbitalRotation(phi=gamma, wires=[pa, pb, qa, qb])

            # Diagonal Jastrow in rotated basis: (N_p-1)(N_q-1) => sum of four ZZ terms
            for (p, q) in self.diag_pairs:
                eta_prime = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qa, qb = wires_spatial(q)
                # Four ZZ terms with equal weights (spin-adapted)
                qml.IsingZZ(phi=eta_prime / 2.0, wires=[pa, qa])
                qml.IsingZZ(phi=eta_prime / 2.0, wires=[pa, qb])
                qml.IsingZZ(phi=eta_prime / 2.0, wires=[pb, qa])
                qml.IsingZZ(phi=eta_prime / 2.0, wires=[pb, qb])

            # Inverse G2 (apply in reverse order with negative angles)
            for (gamma, (p, q)) in zip(reversed(g2_angles), reversed(g2_pairs_flat)):
                pa, pb = wires_spatial(p)
                qa, qb = wires_spatial(q)
                qml.OrbitalRotation(phi=-gamma, wires=[pa, pb, qa, qb])

            # U_hex: SU(2)-symmetric Heisenberg exchange per spin channel (α and β)
            for (p, q) in self.E_hex:
                chi = params[idx]
                idx += 1
                for s in (0, 1):
                    i = 2 * p + s
                    j = 2 * q + s
                    qml.IsingXX(phi=chi, wires=[i, j])
                    qml.IsingYY(phi=chi, wires=[i, j])
                    qml.IsingZZ(phi=chi, wires=[i, j])

            # U_J^S: spin-adapted local Jastrow (four ZZs per spatial pair)
            for (p, q) in self.E_J:
                eta = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qa, qb = wires_spatial(q)
                qml.IsingZZ(phi=eta / 2.0, wires=[pa, qa])
                qml.IsingZZ(phi=eta / 2.0, wires=[pa, qb])
                qml.IsingZZ(phi=eta / 2.0, wires=[pb, qa])
                qml.IsingZZ(phi=eta / 2.0, wires=[pb, qb])

            # U_pairZ: on-site pair phases (α-β ZZ on each spatial orbital)
            for p in range(self.n_spatial):
                zeta = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qml.IsingZZ(phi=zeta / 2.0, wires=[pa, pb])

            # U_deloc^SA: shallow spin-tied delocalizer (subset of orbital rotations)
            for (p, q) in self.deloc_pairs:
                lam = params[idx]
                idx += 1
                pa, pb = wires_spatial(p)
                qa, qb = wires_spatial(q)
                qml.OrbitalRotation(phi=lam, wires=[pa, pb, qa, qb])

            # U_G^SA: spin-tied Givens network (brickwork even + odd)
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

        # All operations defined; measurements handled externally.
        return None
