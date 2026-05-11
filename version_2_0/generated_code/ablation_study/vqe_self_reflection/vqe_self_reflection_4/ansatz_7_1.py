from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class DualMatchingAsymmetricSandwichAnsatz(BaseVQEAnsatz):
    """Dual-Matching Asymmetric Sandwich + Tree-Gaussian Input + Sparse Ring-Exchange +
    Rank-1 Global Density Jastrow + Fully-Untied L1 + Trainable Stirs + Brickwork d=1–3 + Dual Pair-Hopping

    A compile- and measurement-aware chemistry-inspired ansatz that is independent of the
    number of qubits. It prepares an HF reference, applies a tree-Gaussian mixing, a fully
    untied 1-body layer, brickwork entanglers, a rank-1 global density Jastrow, dual
    pair-hopping layers, sparse ring-exchange gadgets, and L_sand layers of dual-matching
    asymmetric sandwich blocks (G-J-G).

    Hyperparameters are auto-set to robust defaults based on the number of qubits and active
    electrons. Parameters to be optimized are provided via the `params` argument of `circuit`.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian wrapper (only get_* methods are used)
        L_sand: number of dual-sandwich layers (default auto: 2 if n_qubits<=12 else 3)
        brickwork_depth: number of brickwork layers (1..3, default auto: min(3, max(1, n_qubits//8 + 1)))
        use_rank1: whether to include the rank-1 global density Jastrow layer
        lambda_init: default scale used to choose sensible training ranges (not used to init params)
        tree_phi_base: base angle for the tree-Gaussian (fixed initialization circuit)
        jastrow_v: optional fixed rank-1 vector v_p; if None, set to +1 for occupied and -1 for virtual (normalized)
        k_pair_total: total number of double-excitation (pair-hopping) terms across both pair layers (auto if None)
        k_ring: number of 4-qubit ring-exchange gadgets (auto if None)
        verbosity: diagnostics level (0: silent)

    Example:
        ansatz = DualMatchingAsymmetricSandwichAnsatz(device, hamiltonian)
        params = qml.numpy.zeros(ansatz.n_params)
        @qml.qnode(device.get())
        def qnode(params):
            ansatz.circuit(params)
            return qml.expval(ansatz.hamiltonian.hamiltonian)  # example only; measurement handled elsewhere
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_sand: Optional[int] = None,
        brickwork_depth: Optional[int] = None,
        use_rank1: bool = True,
        lambda_init: float = 0.08,
        tree_phi_base: float = 0.30,
        jastrow_v: Optional[List[float]] = None,
        k_pair_total: Optional[int] = None,
        k_ring: Optional[int] = None,
        verbosity: int = 0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # electrons and occupancy
        ne_act = self.hamiltonian.get_active_electrons()
        ne_tot = self.hamiltonian.get_electrons()
        self.n_elec: int = int(ne_act if (isinstance(ne_act, int) and ne_act > 0) else ne_tot)
        self.n_elec = max(0, min(self.n_qubits, self.n_elec))
        self.n_virt: int = max(0, self.n_qubits - self.n_elec)

        # defaults based on size
        if L_sand is None:
            L_sand = 2 if self.n_qubits <= 12 else 3
        self.L_sand: int = max(1, int(L_sand))

        if brickwork_depth is None:
            brickwork_depth = min(3, max(1, self.n_qubits // 8 + 1))
        self.brickwork_depth: int = max(1, min(3, int(brickwork_depth)))

        self.use_rank1: bool = bool(use_rank1)
        self.lambda_init: float = float(lambda_init)
        self.tree_phi_base: float = float(tree_phi_base)
        self.verbosity: int = int(verbosity)

        # Rank-1 Jastrow vector v: +1 on occupied, -1 on virtual, L2-normalized
        if jastrow_v is not None and len(jastrow_v) == self.n_qubits:
            v = qml.numpy.array(jastrow_v, dtype=float)
        else:
            v = qml.numpy.zeros(self.n_qubits, dtype=float)
            for i in range(self.n_qubits):
                v[i] = +1.0 if i < self.n_elec else -1.0
        norm = float(qml.numpy.linalg.norm(v)) if self.n_qubits > 0 else 1.0
        self.v_rank1 = v / (norm if norm > 0 else 1.0)

        # Edge sets for nearest-neighbor blocks
        self.edges_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, max(0, self.n_qubits - 1), 2)]
        self.edges_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, max(0, self.n_qubits - 1), 2)]

        # Pair-hopping selection (double excitations) using nearest non-overlapping pairs in occ/virt
        occ_pairs = [(i, i + 1) for i in range(0, max(0, self.n_elec - 1), 2)]
        virt_pairs = [(self.n_elec + j, self.n_elec + j + 1) for j in range(0, max(0, self.n_virt - 1), 2)]
        feasible = min(len(occ_pairs), len(virt_pairs))
        if k_pair_total is None:
            k_pair_total = min(max(1, self.n_qubits // 2), feasible) if feasible > 0 else 0
        k_pair_total = max(0, min(int(k_pair_total), feasible))
        # Interleave to prefer spatial locality
        pairs_all: List[Tuple[Tuple[int, int], Tuple[int, int]]] = list(
            zip(occ_pairs[:k_pair_total], virt_pairs[:k_pair_total])
        )
        k1 = (k_pair_total + 1) // 2
        k2 = k_pair_total // 2
        self.pair_list_1 = pairs_all[:k1]
        self.pair_list_2 = pairs_all[k1:]

        # Sparse ring-exchange: 4-consecutive qubit windows, step 2
        ring_candidates: List[Tuple[int, int, int, int]] = []
        for s in range(0, max(0, self.n_qubits - 3), 2):
            ring_candidates.append((s, s + 1, s + 2, s + 3))
        if k_ring is None:
            k_ring = min(4, len(ring_candidates))
        self.ring_quads: List[Tuple[int, int, int, int]] = ring_candidates[: max(0, int(k_ring))]

        # Precompute parameter counts per block
        len_even = len(self.edges_even)
        len_odd = len(self.edges_odd)
        self._count_dualsand_per_layer = len_even + 1 + len_odd  # A-block + J param + B-block
        self._count_dualsand_total = self.L_sand * self._count_dualsand_per_layer
        self._count_ring = len(self.ring_quads)
        self._count_stirs = self.n_qubits
        self._count_pair1 = len(self.pair_list_1)
        self._count_pair2 = len(self.pair_list_2)
        self._count_rank1 = 1 if self.use_rank1 else 0
        self._count_brickwork = self.brickwork_depth * self.n_qubits
        self._count_L1 = 3 * self.n_qubits

        # Total number of trainable parameters in the ansatz
        self.n_params = (
            self._count_dualsand_total
            + self._count_ring
            + self._count_stirs
            + self._count_pair2
            + self._count_pair1
            + self._count_rank1
            + self._count_brickwork
            + self._count_L1
        )

    # -----------------------
    # Fixed initialization blocks
    # -----------------------
    def _apply_hf_reference(self) -> None:
        # Prepare Hartree-Fock occupation |11..100..0>
        for i in range(self.n_elec):
            qml.PauliX(wires=i)

    def _apply_tree_gaussian(self) -> None:
        # Binary-tree of FermionicSWAPs with decaying angles to seed a Gaussian-like mixer
        # Steps: 1, 2, 4, ... up to < n_qubits
        step = 1
        while step < self.n_qubits:
            phi = self.tree_phi_base / float(step)
            for offset in range(0, self.n_qubits - step, 2 * step):
                qml.FermionicSWAP(phi=phi, wires=[offset, offset + step])
            step *= 2

    # -----------------------
    # Main ansatz circuit
    # -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DMAS ansatz.

        Parameter layout (in order of application):
            1) Dual-sandwich layers (A-block, J param, B-block) repeated L_sand
            2) Sparse ring-exchange (per ring quad)
            3) Trainable stirs (per qubit RZ)
            4) Pair-hopping layer 2 (per selected double excitation)
            5) Pair-hopping layer 1 (per selected double excitation)
            6) Rank-1 Jastrow global scalar (1 parameter if enabled)
            7) Brickwork d=1..D (per depth, per qubit RY)
            8) Fully-untied L1 Rotations (per qubit Rot with 3 params)
        """
        idx = 0

        # Reference and on-circuit initialization
        self._apply_hf_reference()
        self._apply_tree_gaussian()

        # 1) Dual-Matching Asymmetric Sandwich layers U^{(l)}_{dualSand}
        for _ in range(self.L_sand):
            # A-block: nearest-neighbor single-excitation on even edges
            for (i, j) in self.edges_even:
                qml.FermionicSingleExcitation(weight=params[idx], wires=list(range(i, j + 1)))
                idx += 1
            # Middle J-block: shared scalar per layer over all ZZ bonds (nearest neighbors, periodic off)
            lam_b = params[idx]
            idx += 1
            for k in range(self.n_qubits - 1):
                qml.PauliRot(theta=2.0 * lam_b, pauli_word="ZZ", wires=[k, k + 1])
            # B-block: nearest-neighbor single-excitation on odd edges
            for (i, j) in self.edges_odd:
                qml.FermionicSingleExcitation(weight=params[idx], wires=list(range(i, j + 1)))
                idx += 1

        # 2) Sparse Ring-Exchange: emulate with 4-body XX...X Pauli gadgets
        for (a, b, c, d) in self.ring_quads:
            qml.PauliRot(theta=params[idx], pauli_word="XXXX", wires=[a, b, c, d])
            idx += 1

        # 3) Trainable Stirs: small-angle RZ on every qubit
        for q in range(self.n_qubits):
            qml.RZ(phi=params[idx], wires=q)
            idx += 1

        # 4) Dual Pair-Hopping layer 2 (Double excitations)
        for (occ_pair, virt_pair) in self.pair_list_2:
            qml.FermionicDoubleExcitation(
                weight=params[idx],
                wires1=list(range(occ_pair[0], occ_pair[1] + 1)),
                wires2=list(range(virt_pair[0], virt_pair[1] + 1)),
            )
            idx += 1

        # 5) Dual Pair-Hopping layer 1 (Double excitations)
        for (occ_pair, virt_pair) in self.pair_list_1:
            qml.FermionicDoubleExcitation(
                weight=params[idx],
                wires1=list(range(occ_pair[0], occ_pair[1] + 1)),
                wires2=list(range(virt_pair[0], virt_pair[1] + 1)),
            )
            idx += 1

        # 6) Rank-1 Global Density Jastrow U_rank1
        if self.use_rank1 and self.n_qubits >= 2:
            lam_g = params[idx]
            idx += 1
            # Implement exp(-i lambda (sum v_p Z_p)^2) up to a global phase via pairwise ZZ rotations
            # Using PauliRot(theta, 'ZZ') which realizes exp(-i theta/2 Z⊗Z)
            v = self.v_rank1
            for p in range(self.n_qubits):
                for q in range(p + 1, self.n_qubits):
                    theta = 4.0 * lam_g * float(v[p]) * float(v[q])
                    qml.PauliRot(theta=theta, pauli_word="ZZ", wires=[p, q])

        # 7) Brickwork entanglers (depth 1..D): per-depth per-qubit RY then alternating CNOT rings
        for d in range(self.brickwork_depth):
            # Single-qubit mixers
            for q in range(self.n_qubits):
                qml.RY(phi=params[idx], wires=q)
                idx += 1
            # Entangling CNOTs in brickwork pattern
            if d % 2 == 0:
                ent_edges = self.edges_even
            else:
                ent_edges = self.edges_odd
            for (i, j) in ent_edges:
                qml.CNOT(wires=[i, j])

        # 8) Fully-untied L1: arbitrary single-qubit Rot on each qubit
        for q in range(self.n_qubits):
            phi = params[idx]
            theta = params[idx + 1]
            omega = params[idx + 2]
            qml.Rot(phi=phi, theta=theta, omega=omega, wires=q)
            idx += 3

        # Sanity: all parameters consumed
        # (Do not assert or raise; just rely on correct n_params calculation.)
        return None
