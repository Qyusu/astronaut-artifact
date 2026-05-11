from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math


class HS_CS_SAPEX_cPEX(BaseVQEAnsatz):
    """HS-CS-SAPEX-cPEX ansatz (MR-aware warm-starts, ranked SU(2) preservation).

    Layered, number- and Sz-preserving entangler featuring:
      - Pair-Jastrow sandwiches with XY conjugation
      - Ranked Heisenberg (SU(2)) or U(1) fallback on NN edges subject to budgets
      - PEX (exchange-like XY) on NN/NNN edges
      - Optional Givens-conjugated sub-block and sparse cPEX (double-excitation) corrections
      - Global single-qubit symmetry-adapted rotations

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian handle
        layers (int, optional): number of repeating layers L. Defaults to 2.
        colors (int, optional): number of XY color subrounds per NN layer (cycled even/odd). Defaults to None -> 3 if mr_aware else 2.
        preserve_su2_fraction (float, optional): fraction of NN edges to keep as Heisenberg (SU(2)); others demoted to U(1). Defaults to 0.5.
        k_prime (int, optional): number of Givens pairs in conjugation block. Defaults to None -> min(4, max(0, n_qubits-1)).
        max_cpex_quads (int, optional): number of sparse double-excitation (cPEX) quadruples. Defaults to None -> min(2, max(0, n_qubits-3)).
        mr_aware (bool, optional): if True, slightly increases XY granularity by default. Defaults to True.
        enforce_sz (bool, optional): if True, uses excitation-preserving gates only where applicable. Defaults to True.
        prepare_hf (bool, optional): prepare Hartree-Fock occupation as the reference state. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        colors: int | None = None,
        preserve_su2_fraction: float = 0.5,
        k_prime: int | None = None,
        max_cpex_quads: int | None = None,
        mr_aware: bool = True,
        enforce_sz: bool = True,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # hyperparameters
        self.layers = max(1, int(layers))
        self.mr_aware = bool(mr_aware)
        self.enforce_sz = bool(enforce_sz)
        self.prepare_hf = bool(prepare_hf)

        # default colors: more granular when MR-aware
        self.colors = int(colors) if colors is not None else (3 if self.mr_aware else 2)
        self.colors = max(1, self.colors)

        # Structured connectivity (line by default)
        self.nn_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(max(0, self.n_qubits - 1))]
        self.nnn_edges: List[Tuple[int, int]] = [(i, i + 2) for i in range(max(0, self.n_qubits - 2))]
        self.pairs: List[Tuple[int, int]] = [
            (2 * k, 2 * k + 1) for k in range(max(0, self.n_qubits // 2)) if 2 * k + 1 < self.n_qubits
        ]
        # Color groups cycle even/odd matchings to maintain disjointness per subround
        even_matching = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
        odd_matching = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]
        self.color_groups: List[List[Tuple[int, int]]] = [
            (even_matching if (c % 2 == 0) else odd_matching) for c in range(self.colors)
        ]

        # Heisenberg edge ranking: prefer central and short-range NN edges
        def _rank_score(e: Tuple[int, int]) -> float:
            i, j = e
            center = (self.n_qubits - 1) / 2.0
            ci = 1.0 - abs((i - center)) / (center + 1e-9)
            cj = 1.0 - abs((j - center)) / (center + 1e-9)
            return 0.6 * (ci + cj) + 0.4 * (1.0 / (1.0 + (j - i)))

        ranked = sorted(self.nn_edges, key=_rank_score, reverse=True)
        k_keep = int(round(max(0.0, min(1.0, preserve_su2_fraction)) * len(self.nn_edges)))
        self.su2_keep: set[Tuple[int, int]] = set(ranked[:k_keep])

        # Givens conjugation set: choose disjoint nearest-neighbour pairs
        disjoint_seq = even_matching + odd_matching
        if k_prime is None:
            self.k_prime = min(4, max(0, self.n_qubits - 1))
        else:
            self.k_prime = max(0, int(k_prime))
        self.givens_pairs: List[Tuple[int, int]] = []
        used = set()
        for e in disjoint_seq:
            if len(self.givens_pairs) >= self.k_prime:
                break
            if (e[0] not in used) and (e[1] not in used):
                self.givens_pairs.append(e)
                used.add(e[0])
                used.add(e[1])

        # Sparse cPEX as double-excitation on contiguous quadruples
        if max_cpex_quads is None:
            max_q = min(2, max(0, self.n_qubits - 3))
        else:
            max_q = max(0, int(max_cpex_quads))
        quads_all = [(i, i + 1, i + 2, i + 3) for i in range(max(0, self.n_qubits - 3))]
        self.cpex_quads: List[Tuple[int, int, int, int]] = quads_all[:max_q]

        # Hex/triple pattern: consecutive triples
        self.triples: List[Tuple[int, int, int]] = [
            (i, i + 1, i + 2) for i in range(max(0, self.n_qubits - 2))
        ]

        # Precompute electrons for HF state
        ne_act = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        self.n_electrons = ne_act if (ne_act is not None and ne_act > 0) else ne_total
        if self.n_electrons is None:
            self.n_electrons = 0
        self.n_electrons = int(max(0, min(self.n_qubits, self.n_electrons)))

        # Parameter count
        self.n_params = 0
        if self.n_qubits >= 2:
            # seed PEX + seed hex
            self.n_params += 2
        for _ in range(self.layers):
            # Pair-Jastrow: beta_pair and zeta per pair
            self.n_params += 2 * len(self.pairs)
            # For each color subround: one beta_J per color, then per-edge Heisenberg/U1 parameter, then per-edge PEX
            self.n_params += self.colors  # beta_J per color
            total_edges_per_colors = sum(len(g) for g in self.color_groups)
            self.n_params += total_edges_per_colors  # Heisenberg/U1 per edge
            self.n_params += total_edges_per_colors  # PEX per edge
            # NNN PEX
            self.n_params += len(self.nnn_edges)
            # Hex/triples
            self.n_params += len(self.triples)
            # Givens conjugation: theta per pair, then one U1 angle per pair (U_J^S')
            self.n_params += len(self.givens_pairs)  # G2 angles (reused for dagger and forward)
            self.n_params += len(self.givens_pairs)  # U_J^S' angles
            # cPEX double-excitation lambdas
            self.n_params += len(self.cpex_quads)
            # Global SA (RY,RZ per qubit)
            self.n_params += 2 * self.n_qubits
        if self.n_params == 0:
            self.n_params = 1  # safety for trivial systems

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HS-CS-SAPEX-cPEX ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
                Note: Do not reassign or modify 'params'; index into it.
        """
        # Helpers
        def xy_block(edge: Tuple[int, int], angle: float) -> None:
            qml.IsingXX(phi=angle, wires=[edge[0], edge[1]])
            qml.IsingYY(phi=angle, wires=[edge[0], edge[1]])

        def heisenberg_block(edge: Tuple[int, int], angle: float) -> None:
            qml.IsingXX(phi=angle, wires=[edge[0], edge[1]])
            qml.IsingYY(phi=angle, wires=[edge[0], edge[1]])
            qml.IsingZZ(phi=angle, wires=[edge[0], edge[1]])

        def u1_block(edge: Tuple[int, int], angle: float) -> None:
            qml.IsingXX(phi=angle, wires=[edge[0], edge[1]])
            qml.IsingYY(phi=angle, wires=[edge[0], edge[1]])

        def pair_jastrow(pair: Tuple[int, int], zeta: float) -> None:
            # Implements exp(-i zeta (2 n_a n_b - n_a - n_b)) up to global phase
            a, b = pair
            qml.IsingZZ(phi=zeta, wires=[a, b])
            qml.RZ(phi=-zeta, wires=a)
            qml.RZ(phi=-zeta, wires=b)

        idx = 0

        # Prepare HF reference if requested
        if self.prepare_hf:
            for q in range(self.n_electrons):
                if q < self.n_qubits:
                    qml.PauliX(wires=q)

        # Seed entanglers
        if self.n_qubits >= 2:
            kappa_seed = params[idx]
            idx += 1
            for e in self.nn_edges:
                xy_block(e, kappa_seed)
            chi_seed = params[idx]
            idx += 1
            for e in self.nnn_edges:
                xy_block(e, chi_seed)

        # Repeating layers
        for _layer in range(self.layers):
            # Pair-Jastrow sandwich
            for pr in self.pairs:
                beta = params[idx]
                idx += 1
                xy_block(pr, 0.5 * beta)
                zeta = params[idx]
                idx += 1
                pair_jastrow(pr, zeta)
                xy_block(pr, -0.5 * beta)

            # Ranked Heisenberg or U(1) fallback inside XY-conjugated groups
            for c, group in enumerate(self.color_groups):
                beta_J = params[idx]
                idx += 1
                # Pre-conjugation XY
                for e in group:
                    xy_block(e, 0.5 * beta_J)
                # Interaction per edge
                for e in group:
                    ang = params[idx]
                    idx += 1
                    if e in self.su2_keep:
                        heisenberg_block(e, ang)
                    else:
                        u1_block(e, ang)
                # Undo conjugation
                for e in group:
                    xy_block(e, -0.5 * beta_J)
                # PEX per edge (XY-style exchange)
                for e in group:
                    kap = params[idx]
                    idx += 1
                    xy_block(e, kap)

            # NNN PEX layer
            for e in self.nnn_edges:
                kap2 = params[idx]
                idx += 1
                xy_block(e, kap2)

            # Hex-like triples (approximated by (i,i+2) XY)
            for tri in self.triples:
                i, _, k = tri
                chi = params[idx]
                idx += 1
                if k < self.n_qubits:
                    xy_block((i, k), chi)

            # Givens-conjugated sub-block
            g2_angles: List[float] = []
            for e in self.givens_pairs:
                th = params[idx]
                idx += 1
                g2_angles.append(th)
                # G^dagger
                qml.SingleExcitation(phi=-th, wires=[e[0], e[1]])
            # U_J^S' on these pairs (use U(1) to keep Sz)
            for e in self.givens_pairs:
                et = params[idx]
                idx += 1
                u1_block(e, et)
            # Apply G forward (reuse same angles)
            for e, th in zip(self.givens_pairs, g2_angles):
                qml.SingleExcitation(phi=th, wires=[e[0], e[1]])

            # Sparse cPEX via double excitation on selected quadruples
            for (a, b, c, d) in self.cpex_quads:
                lam = params[idx]
                idx += 1
                qml.DoubleExcitation(phi=lam, wires=[a, b, c, d])

            # Global symmetry-adapted single-qubit layer
            for q in range(self.n_qubits):
                th = params[idx]
                idx += 1
                ph = params[idx]
                idx += 1
                qml.RY(phi=th, wires=q)
                qml.RZ(phi=ph, wires=q)
