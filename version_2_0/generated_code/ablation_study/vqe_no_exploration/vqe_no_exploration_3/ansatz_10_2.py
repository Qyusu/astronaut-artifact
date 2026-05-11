from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math


class GC_HEX_CS_J2_cPEX(BaseVQEAnsatz):
    """GC-HEX-CS-J2-cPEX ansatz (mapping/ancilla scheduling, pilot-informed defaults, k' marginal rule heuristic).

    Structure per layer L:
      - Global symmetry-adapted local phases U_G^SA (RZ per qubit)
      - Grouped pair-Z Jastrow U_pairZ^grp with SingleExcitation conjugation (beta_pairZ)
      - For each XY color (even/odd disjoint matchings):
          * XY-like SingleExcitation conjugation by beta_J^(c)
          * Number- and Sz-preserving exchange U_J^S via SingleExcitation on each edge
          * Undo conjugation
          * PEX (exchange-like) via SingleExcitation on each edge
      - Distance-2 (NNN) PEX via SingleExcitation
      - Optional micro G2_k' sandwich (k' disjoint pairs): G2^\u2020, local U_J^S', G2
      - Sparse cPEX via DoubleExcitation over sliding 4-qubit plaquettes
    Seeds (immutable by default):
      - U_PEX^seed on NN edges with kappa_seed (default 0.03)
      - U_hex^seed on NNN edges with chi_seed (default 0.03)

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian handle
        layers (int, optional): number of repeating layers. Defaults to 3.
        colors (Optional[int], optional): number of XY color subrounds (disjoint matchings). Defaults to 2.
        k_prime (Optional[int], optional): number of disjoint pairs for the G2 micro-sandwich per layer. Defaults to heuristic min(6, max(2, ceil(0.1*N))).
        use_kprime_block (bool, optional): whether to include the G2_k' sandwich. Defaults to True.
        ancilla_slices (int, optional): plaquette color count for cPEX scheduling metadata (≤4 useful). Defaults to 4.
        seed_trainable (bool, optional): if True, seeds become trainable and are taken from params; otherwise fixed. Defaults to False.
        kappa_seed (float, optional): fixed NN seed exchange angle (rad) when seed_trainable=False. Defaults to 0.03.
        chi_seed (float, optional): fixed NNN seed exchange angle (rad) when seed_trainable=False. Defaults to 0.03.
        prepare_hf (bool, optional): prepare Hartree-Fock occupation. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        colors: Optional[int] = 2,
        k_prime: Optional[int] = None,
        use_kprime_block: bool = True,
        ancilla_slices: int = 4,
        seed_trainable: bool = False,
        kappa_seed: float = 0.03,
        chi_seed: float = 0.03,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.colors = max(1, int(colors)) if colors is not None else 2
        self.use_kprime_block = bool(use_kprime_block)
        self.ancilla_slices = max(1, int(ancilla_slices))
        self.seed_trainable = bool(seed_trainable)
        self.kappa_seed = float(kappa_seed)
        self.chi_seed = float(chi_seed)
        self.prepare_hf = bool(prepare_hf)

        # Connectivity
        self.nn_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(max(0, self.n_qubits - 1))]
        self.nnn_edges: List[Tuple[int, int]] = [(i, i + 2) for i in range(max(0, self.n_qubits - 2))]
        # Disjoint matchings for colors (even/odd alternating). Extra colors reuse pattern cyclically.
        even_matching = [(i, i + 1) for i in range(0, max(0, self.n_qubits - 1), 2)]
        odd_matching = [(i, i + 1) for i in range(1, max(0, self.n_qubits - 1), 2)]
        self.color_groups: List[List[Tuple[int, int]]] = [
            (even_matching if (c % 2 == 0) else odd_matching) for c in range(self.colors)
        ]
        # Pair groups for pairZ (2k,2k+1)
        self.pairs: List[Tuple[int, int]] = [
            (2 * k, 2 * k + 1) for k in range(max(0, self.n_qubits // 2)) if 2 * k + 1 < self.n_qubits
        ]
        # Plaquettes (4-qubit windows) for cPEX; colored by ancilla_slices for scheduling metadata
        self.plaquettes: List[Tuple[int, int, int, int]] = [
            (i, i + 1, i + 2, i + 3) for i in range(max(0, self.n_qubits - 3))
        ]
        self.plaq_colors: List[int] = [i % self.ancilla_slices for i in range(len(self.plaquettes))]

        # k' micro-sandwich disjoint pairs
        if k_prime is None:
            k_rule = max(2, int(math.ceil(0.1 * self.n_qubits)))
            k_rule = min(6, k_rule)
            k_prime_val = k_rule
        else:
            k_prime_val = max(0, int(k_prime))
        self.k_prime = min(k_prime_val, max(0, self.n_qubits - 1))
        # Select disjoint pairs alternating even/odd
        kprime_pairs: List[Tuple[int, int]] = []
        used = set()
        for e in even_matching + odd_matching:
            if len(kprime_pairs) >= self.k_prime:
                break
            if (e[0] not in used) and (e[1] not in used):
                kprime_pairs.append(e)
                used.add(e[0])
                used.add(e[1])
        self.kprime_pairs: List[Tuple[int, int]] = kprime_pairs

        # Electron count for HF preparation
        ne_act = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        n_e = ne_act if (ne_act is not None and ne_act > 0) else ne_total
        n_e = 0 if n_e is None else int(n_e)
        self.n_electrons = int(max(0, min(self.n_qubits, n_e)))

        # Parameter count
        self.n_params = 0
        # Optional trainable seeds
        if self.seed_trainable and self.n_qubits >= 2:
            self.n_params += 2  # kappa_seed, chi_seed
        # Per-layer params
        for _ in range(self.layers):
            # Global SA: RZ per qubit
            self.n_params += self.n_qubits
            # Pair-Z Jastrow: one beta for the group if at least one pair, plus one zeta per pair
            if len(self.pairs) > 0:
                self.n_params += 1  # beta_pairZ
                self.n_params += len(self.pairs)  # zeta per pair
            # For each color group
            for group in self.color_groups:
                if len(group) > 0:
                    self.n_params += 1  # beta_J for this color
                    self.n_params += len(group)  # eta per edge
                    self.n_params += len(group)  # kappa per edge (PEX)
            # NNN PEX per edge
            self.n_params += len(self.nnn_edges)
            # Optional micro G2_k' sandwich (2 params per selected pair)
            if self.use_kprime_block and len(self.kprime_pairs) > 0:
                self.n_params += 2 * len(self.kprime_pairs)  # theta (G2) and eta' per pair
            # cPEX per plaquette
            self.n_params += len(self.plaquettes)
        if self.n_params == 0:
            self.n_params = 1  # safety

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """GC-HEX-CS-J2-cPEX circuit definition.

        Args:
            params (qml.numpy.ndarray): flat vector of trainable parameters, shape (n_params,).
                Note: 'params' is updated externally; do not reassign it inside this method.
        """

        def pair_jastrow(pair: Tuple[int, int], zeta: float) -> None:
            a, b = pair
            qml.IsingZZ(phi=zeta, wires=[a, b])
            qml.RZ(phi=-zeta, wires=a)
            qml.RZ(phi=-zeta, wires=b)

        idx = 0

        # HF reference preparation
        if self.prepare_hf:
            for q in range(self.n_electrons):
                if q < self.n_qubits:
                    qml.PauliX(wires=q)

        # Immutable or trainable seeds
        if self.n_qubits >= 2:
            if self.seed_trainable:
                kappa_seed = params[idx]
                idx += 1
                chi_seed = params[idx]
                idx += 1
            else:
                kappa_seed = self.kappa_seed
                chi_seed = self.chi_seed
            # NN seed PEX
            for (i, j) in self.nn_edges:
                qml.SingleExcitation(phi=kappa_seed, wires=[i, j])
            # NNN seed HEX-like
            for (i, k) in self.nnn_edges:
                qml.SingleExcitation(phi=chi_seed, wires=[i, k])

        # Repeating layers
        for _layer in range(self.layers):
            # Global symmetry-adapted phases
            for q in range(self.n_qubits):
                if q < self.n_qubits:
                    th = params[idx]
                    idx += 1
                    qml.RZ(phi=th, wires=q)

            # Grouped pair-Z Jastrow with SingleExcitation conjugation
            if len(self.pairs) > 0:
                beta_pair = params[idx]
                idx += 1
                for (a, b) in self.pairs:
                    qml.SingleExcitation(phi=0.5 * beta_pair, wires=[a, b])
                    zeta = params[idx]
                    idx += 1
                    pair_jastrow((a, b), zeta)
                    qml.SingleExcitation(phi=-0.5 * beta_pair, wires=[a, b])

            # Color-grouped XY conjugations, U_J^S, and PEX
            for group in self.color_groups:
                if len(group) == 0:
                    continue
                beta_J = params[idx]
                idx += 1
                # Pre-conjugation
                for (i, j) in group:
                    qml.SingleExcitation(phi=0.5 * beta_J, wires=[i, j])
                # U_J^S per edge (number-preserving exchange)
                for (i, j) in group:
                    eta = params[idx]
                    idx += 1
                    qml.SingleExcitation(phi=eta, wires=[i, j])
                # Undo conjugation
                for (i, j) in group:
                    qml.SingleExcitation(phi=-0.5 * beta_J, wires=[i, j])
                # PEX per edge
                for (i, j) in group:
                    kap = params[idx]
                    idx += 1
                    qml.SingleExcitation(phi=kap, wires=[i, j])

            # Distance-2 PEX (NNN)
            for (i, k) in self.nnn_edges:
                k2 = params[idx]
                idx += 1
                qml.SingleExcitation(phi=k2, wires=[i, k])

            # Optional micro G2_k' sandwich (disjoint pairs)
            if self.use_kprime_block and len(self.kprime_pairs) > 0:
                thetas: List[float] = []
                for (i, j) in self.kprime_pairs:
                    th = params[idx]
                    idx += 1
                    thetas.append(th)
                    qml.SingleExcitation(phi=-th, wires=[i, j])
                for (i, j) in self.kprime_pairs:
                    etp = params[idx]
                    idx += 1
                    qml.SingleExcitation(phi=etp, wires=[i, j])
                for (th, (i, j)) in zip(thetas, self.kprime_pairs):
                    qml.SingleExcitation(phi=th, wires=[i, j])

            # cPEX over plaquettes (DoubleExcitation)
            for (a, b, c, d) in self.plaquettes:
                lam = params[idx]
                idx += 1
                qml.DoubleExcitation(phi=lam, wires=[a, b, c, d])
