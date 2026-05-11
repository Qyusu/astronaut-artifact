from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SAPEXCSJ(BaseVQEAnsatz):
    """Spin-Adapted Paired Exchange with Charge/Spin Jastrow (SAPEX-CSJ).

    Per-layer structure:
        1) Spin-adapted paired exchanges (XY) between selected occupied/virtual spatial-orbital pairs, tied across spins.
        2) On-site opposite-spin Jastrow (ZZ between alpha/beta on same spatial orbital), global per layer.
        3) Charge-charge inter-orbital Jastrow grouped by distance bins (ZZ on all four spin combinations), tied per group.
        4) Optional spin-spin Jastrow (ZαZα + ZβZβ - ZαZβ - ZβZα), grouped like charge-charge, tied per group.
        5) Optional per-orbital rephasing (RZ on alpha and beta of each spatial orbital), tied within spatial orbital.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        layers (int, optional): number of ansatz layers. Defaults to 2.
        max_pairs_per_occ (int, optional): K, number of virtuals per occupied for XY pairs. Defaults to 3.
        num_bins_cc (int, optional): number of distance bins for charge-charge grouping. Defaults to 4.
        use_spinspin (bool, optional): enable spin-spin Jastrow. Defaults to False.
        use_rephase (bool, optional): enable per-spatial-orbital rephasing. Defaults to False.
        prepare_hf (bool, optional): prepare Hartree-Fock reference state. Defaults to True.

    Notes:
        - This ansatz preserves particle number and S_z.
        - Parameter vector layout per layer l is:
            [theta_{(i,a)} for (i,a) in E_pair] + [eta_on] + [gamma_g for g in G_cc] + ([mu_g for g in G_ss] if enabled) + ([phi_p for p] if enabled)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        max_pairs_per_occ: int = 3,
        num_bins_cc: int = 4,
        use_spinspin: bool = False,
        use_rephase: bool = False,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from Hamiltonian (only via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        n_spatial_total: int = max(1, n_spin_orb // 2)

        active_orb: int = self.hamiltonian.get_active_orbitals()
        self.n_spatial: int = active_orb if isinstance(active_orb, int) and active_orb > 0 else n_spatial_total

        active_elec: int = self.hamiltonian.get_active_electrons()
        total_elec: int = self.hamiltonian.get_electrons()
        ne: int = active_elec if isinstance(active_elec, int) and active_elec > 0 else int(total_elec)
        ne = max(0, ne)

        # HF occupation (paired orbitals first). Use paired-occupied spatial orbitals and handle odd electron count.
        self.n_occ_pairs: int = ne // 2  # number of fully paired occupied spatial orbitals
        self.n_alpha: int = (ne + 1) // 2
        self.n_beta: int = ne // 2

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.max_pairs_per_occ: int = max(0, int(max_pairs_per_occ))
        self.num_bins_cc: int = max(1, int(num_bins_cc))
        self.use_spinspin: bool = bool(use_spinspin)
        self.use_rephase: bool = bool(use_rephase)
        self.prepare_hf: bool = bool(prepare_hf)

        # Precompute pairing sets and Jastrow groups
        self.E_pair: List[Tuple[int, int]] = self._build_pair_set()
        self.G_cc: List[List[Tuple[int, int]] ] = self._build_distance_binned_groups(self.num_bins_cc)
        self.G_ss: List[List[Tuple[int, int]] ] = self.G_cc if self.use_spinspin else []

        # Total number of trainable parameters
        per_layer_params = len(self.E_pair)  # XY pairs
        per_layer_params += 1  # on-site Jastrow (global per layer)
        per_layer_params += len(self.G_cc)  # charge-charge groups
        if self.use_spinspin:
            per_layer_params += len(self.G_ss)
        if self.use_rephase:
            per_layer_params += self.n_spatial

        self.n_params: int = self.layers * per_layer_params

    def _a_wire(self, p: int) -> int:
        return 2 * p

    def _b_wire(self, p: int) -> int:
        return 2 * p + 1

    def _build_pair_set(self) -> List[Tuple[int, int]]:
        """Select occupied-virtual spatial-orbital pairs (i, a).
        Heuristic: use first K virtual orbitals for each paired occupied orbital.
        """
        pairs: List[Tuple[int, int]] = []
        n_occ = min(self.n_occ_pairs, self.n_spatial)
        virtuals = list(range(n_occ, self.n_spatial))
        if len(virtuals) == 0 or self.max_pairs_per_occ == 0:
            return pairs
        K = min(self.max_pairs_per_occ, len(virtuals))
        for i in range(n_occ):
            # Choose the first K virtuals; simple, stable heuristic
            for a in virtuals[:K]:
                pairs.append((i, a))
        return pairs

    def _build_distance_binned_groups(self, num_bins: int) -> List[List[Tuple[int, int]]]:
        """Group unordered spatial-orbital pairs (p < q) into distance bins by index separation.
        Returns a list of groups, each group a list of (p, q) tuples.
        """
        if self.n_spatial < 2:
            return []
        # Initialize bins
        bins: List[List[Tuple[int, int]]] = [[] for _ in range(num_bins)]
        max_sep = self.n_spatial - 1
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                d = q - p  # separation in index space
                # Map separation d in [1, max_sep] to bin index in [0, num_bins-1]
                idx = (d - 1) * num_bins // max_sep
                idx = max(0, min(num_bins - 1, idx))
                bins[idx].append((p, q))
        # Drop empty groups to avoid wasteful parameters
        return [g for g in bins if len(g) > 0]

    def _prepare_hf(self) -> None:
        """Prepare Hartree-Fock reference determinant in the computational basis."""
        if not self.prepare_hf:
            return
        state = [0] * self.n_qubits
        # Fill alpha electrons first
        for p in range(min(self.n_alpha, self.n_spatial)):
            a = self._a_wire(p)
            if a < self.n_qubits:
                state[a] = 1
        # Then beta electrons
        for p in range(min(self.n_beta, self.n_spatial)):
            b = self._b_wire(p)
            if b < self.n_qubits:
                state[b] = 1
        qml.BasisState(state=tuple(state), wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAPEX-CSJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # Reference state
        self._prepare_hf()

        # Convenience handles
        E_pair = self.E_pair
        G_cc = self.G_cc
        G_ss = self.G_ss if self.use_spinspin else []

        idx = 0
        for _layer in range(self.layers):
            # 1) Spin-adapted paired exchanges (XY) -- tied across spins
            for (i, a) in E_pair:
                theta = params[idx]
                idx += 1
                # alpha channel
                qml.SingleExcitation(phi=theta, wires=(self._a_wire(i), self._a_wire(a)))
                # beta channel
                qml.SingleExcitation(phi=theta, wires=(self._b_wire(i), self._b_wire(a)))

            # 2) On-site opposite-spin Jastrow: exp(i eta Zα Zβ) per spatial orbital with global eta
            eta = params[idx]
            idx += 1
            for p in range(self.n_spatial):
                qml.IsingZZ(phi=-2.0 * eta, wires=(self._a_wire(p), self._b_wire(p)))

            # 3) Charge-charge inter-orbital Jastrow grouped by distance
            for g in G_cc:
                gamma = params[idx]
                idx += 1
                # Implement 4 ZZ terms each with angle gamma/4 => IsingZZ phi = -2*(gamma/4) = -gamma/2
                for (p, q) in g:
                    qml.IsingZZ(phi=-0.5 * gamma, wires=(self._a_wire(p), self._a_wire(q)))  # αα
                    qml.IsingZZ(phi=-0.5 * gamma, wires=(self._a_wire(p), self._b_wire(q)))  # αβ
                    qml.IsingZZ(phi=-0.5 * gamma, wires=(self._b_wire(p), self._a_wire(q)))  # βα
                    qml.IsingZZ(phi=-0.5 * gamma, wires=(self._b_wire(p), self._b_wire(q)))  # ββ

            # 4) Optional spin-spin Jastrow
            if self.use_spinspin and len(G_ss) > 0:
                for g in G_ss:
                    mu = params[idx]
                    idx += 1
                    for (p, q) in g:
                        # (Zα - Zβ)(Zα - Zβ) = ZαZα - ZαZβ - ZβZα + ZβZβ
                        # Each term uses magnitude mu/4; IsingZZ phi = -2*(±mu/4) = ∓ mu/2
                        qml.IsingZZ(phi=-0.5 * mu, wires=(self._a_wire(p), self._a_wire(q)))  # +
                        qml.IsingZZ(phi=+0.5 * mu, wires=(self._a_wire(p), self._b_wire(q)))   # -
                        qml.IsingZZ(phi=+0.5 * mu, wires=(self._b_wire(p), self._a_wire(q)))   # -
                        qml.IsingZZ(phi=-0.5 * mu, wires=(self._b_wire(p), self._b_wire(q)))  # +

            # 5) Optional per-orbital rephasing: exp(i phi (Zα + Zβ))
            if self.use_rephase:
                for p in range(self.n_spatial):
                    phi_p = params[idx]
                    idx += 1
                    qml.RZ(phi=-2.0 * phi_p, wires=self._a_wire(p))
                    qml.RZ(phi=-2.0 * phi_p, wires=self._b_wire(p))

        # No measurements here; handled by the VQE driver
