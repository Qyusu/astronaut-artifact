from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class RAGCSSoftSeedG2Ansatz(BaseVQEAnsatz):
    """R-AG-CS-SoftSeed-G2: Robust Adaptive-Grouped Commutator-Sandwiched Ansatz with Shot-Aware Diagnostics and
    Uncertainty‑Controlled Dual‑Basis (soft-seeded, G2-capable).

    The implementation focuses on the circuit structure; diagnostics and budget logic are reflected via
    hyperparameters and conservative defaults. The circuit adapts to any number of qubits using
    nearest-neighbor (NN) and next-nearest-neighbor (NNN) patterns and grouped commuting ZZ/Jastrow layers.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 4,
        # G2 depth and external G2-Jastrow sandwich blocks
        kprime_layers: int = 3,
        B_g2_blocks: int = 1,
        # Grouping and ranges
        jastrow_range: int = 2,
        pex_keep_fraction: float = 1.0,
        # Seeds (soft, heuristic calibration)
        enable_adaptive_seed: bool = True,
        g_x_seed: float = 1.0,
        g_p_seed: float = 1.0,
        # Exchange policy: 'auto'|'xy'|'heisenberg'
        exchange_mode: str = "auto",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System info (only via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.kprime_layers: int = max(1, int(kprime_layers))
        self.B_g2_blocks: int = max(0, int(B_g2_blocks))
        self.jastrow_range: int = max(1, int(jastrow_range))
        self.pex_keep_fraction: float = float(max(0.0, min(1.0, pex_keep_fraction)))
        self.enable_adaptive_seed: bool = bool(enable_adaptive_seed)
        self.g_x_seed: float = float(g_x_seed)
        self.g_p_seed: float = float(g_p_seed)

        # Exchange mode selection (S^2 policy proxy)
        self.exchange_mode: str = exchange_mode.lower().strip() if isinstance(exchange_mode, str) else "auto"
        if self.exchange_mode not in {"auto", "xy", "heisenberg"}:
            self.exchange_mode = "auto"

        # Connectivity and commuting groups
        self._build_connectivity()

        # G2 brickwork stages alternate even/odd NN pairings
        self.g2_stage_pairs: List[List[Tuple[int, int]]] = [
            (self.group_even if s % 2 == 0 else self.group_odd) for s in range(self.kprime_layers)
        ]

        # Seed calibration (heuristic amplitude selection)
        self.beta_seed: float = 0.07
        self.kappa_seed: float = 0.07
        if self.enable_adaptive_seed:
            self._heuristic_seed_calibration()

        # Decide exchange entangler used by grouped XY/Heisenberg blocks
        self._decide_exchange_mode()

        # Parameter counting
        self._n_params_g2_block: int = self._count_params_g2_block()
        self._n_params_layer: int = self._count_params_per_layer()
        self.n_params: int = self.B_g2_blocks * self._n_params_g2_block + self.L * self._n_params_layer

    # ---------- connectivity helpers ----------
    def _build_connectivity(self) -> None:
        self.wires: List[int] = list(range(self.n_qubits))
        # NN and NNN
        self.nn_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(self.n_qubits - 1)]
        self.nnn_pairs: List[Tuple[int, int]] = [(i, i + 2) for i in range(self.n_qubits - 2)]
        # Commuting groups by parity (for NN pairs)
        self.group_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
        self.group_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]
        # Bound pairs (pairZ)
        self.bound_pairs: List[Tuple[int, int]] = [(2 * i, 2 * i + 1) for i in range(self.n_qubits // 2)]
        # Jastrow edges up to given range, partitioned by start index parity
        self.jastrow_pairs_even: List[Tuple[int, int]] = []
        self.jastrow_pairs_odd: List[Tuple[int, int]] = []
        for d in range(1, self.jastrow_range + 1):
            for i in range(self.n_qubits - d):
                pair = (i, i + d)
                if i % 2 == 0:
                    self.jastrow_pairs_even.append(pair)
                else:
                    self.jastrow_pairs_odd.append(pair)
        # PEX kept subsets per commuting NN group
        def keep_fraction(pairs: List[Tuple[int, int]], frac: float) -> List[Tuple[int, int]]:
            k = int(round(frac * len(pairs)))
            return pairs[:k]

        self.pex_pairs_even: List[Tuple[int, int]] = keep_fraction(self.group_even, self.pex_keep_fraction)
        self.pex_pairs_odd: List[Tuple[int, int]] = keep_fraction(self.group_odd, self.pex_keep_fraction)
        # Spatial-orbital adjacent quadruples for DoubleExcitation seeds (pairs of bound pairs)
        self.spatial_quadruples: List[Tuple[int, int, int, int]] = []
        n_pairs = self.n_qubits // 2
        for s in range(max(0, n_pairs - 1)):
            i0, i1 = 2 * s, 2 * s + 1
            j0, j1 = 2 * (s + 1), 2 * (s + 1) + 1
            if j1 < self.n_qubits:
                self.spatial_quadruples.append((i0, i1, j0, j1))

    # ---------- policies and calibration ----------
    def _heuristic_seed_calibration(self) -> None:
        # Size-aware soft seeds (empirically robust)
        M = max(1, self.n_spin_orb // 2)
        if M <= 8:
            eps = 0.075
        elif M <= 16:
            eps = 0.07
        elif M <= 32:
            eps = 0.065
        else:
            eps = 0.06
        self.beta_seed = float(eps)
        self.kappa_seed = float(eps)

    def _decide_exchange_mode(self) -> None:
        if self.exchange_mode == "auto":
            # Simple proxy: prefer Heisenberg if odd electron count (likely open-shell)
            self._exchange_mode_effective = "heisenberg" if (self.n_electrons % 2 == 1) else "xy"
        else:
            self._exchange_mode_effective = self.exchange_mode

    # ---------- parameter counting ----------
    def _count_params_g2_block(self) -> int:
        # G2 stage: 2 params (theta, phi) per pair per stage
        g2_pairs_total = sum(len(stage) for stage in self.g2_stage_pairs)
        n = 2 * g2_pairs_total
        # Middle Jastrow on NN pairs
        n += len(self.nn_pairs)
        return n

    def _num_disjoint_triples(self) -> int:
        return self.n_qubits // 3

    def _count_params_per_layer(self) -> int:
        n = 0
        # U_G^{SA} (G2) at end of layer
        g2_pairs_total = sum(len(stage) for stage in self.g2_stage_pairs)
        n += 2 * g2_pairs_total
        # U3^grp (MultiRZ on disjoint triples)
        n += self._num_disjoint_triples()
        # Grouped XY-Jastrow-PEX
        n += 2  # betas for even/odd groups
        n += len(self.jastrow_pairs_even) + len(self.jastrow_pairs_odd)
        n += len(self.pex_pairs_even) + len(self.pex_pairs_odd)
        # XY^(2) shared parameter if there are NNN pairs
        if len(self.nnn_pairs) > 0:
            n += 1
        # pairZ sandwich: beta + one zeta per bound pair
        n += 1 + len(self.bound_pairs)
        return n

    # ---------- gate helpers ----------
    def _apply_exchange_on_pairs(self, pairs: List[Tuple[int, int]], beta: float) -> None:
        if beta == 0.0 or len(pairs) == 0:
            return
        if self._exchange_mode_effective == "xy":
            for i, j in pairs:
                qml.IsingXY(phi=beta, wires=(i, j))
        else:
            for i, j in pairs:
                qml.IsingXX(phi=beta, wires=(i, j))
                qml.IsingYY(phi=beta, wires=(i, j))
                qml.IsingZZ(phi=beta, wires=(i, j))

    def _apply_g2_stage(self, stage_pairs: List[Tuple[int, int]], thetas: List[float], phis: List[float], sign: float) -> None:
        for (i, j), th, ph in zip(stage_pairs, thetas, phis):
            if ph != 0.0:
                qml.RZ(phi=sign * ph, wires=i)
            qml.SingleExcitation(phi=sign * th, wires=(i, j))

    def _apply_g2(self, g2_vals: List[Tuple[List[float], List[float]]], sign: float) -> None:
        if sign > 0:
            order = range(len(self.g2_stage_pairs))
        else:
            order = reversed(range(len(self.g2_stage_pairs)))
        for s in order:
            stage_pairs = self.g2_stage_pairs[s]
            thetas, phis = g2_vals[s]
            self._apply_g2_stage(stage_pairs, thetas, phis, sign)

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the R-AG-CS-SoftSeed-G2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat vector of length n_params.
        """
        # Prepare HF reference |HF>: occupy first Ne wires
        for w in range(min(self.n_electrons, self.n_qubits)):
            qml.PauliX(wires=w)

        # Soft seeds
        if len(self.nn_pairs) > 0:
            self._apply_exchange_on_pairs(self.nn_pairs, self.g_x_seed * self.beta_seed)
        for q0, q1, q2, q3 in self.spatial_quadruples:
            qml.DoubleExcitation(phi=self.g_p_seed * self.kappa_seed, wires=(q0, q1, q2, q3))

        p = 0

        # Global G2^dagger J G2 blocks
        for _ in range(self.B_g2_blocks):
            # Read G2 params
            g2_vals: List[Tuple[List[float], List[float]]] = []
            for stage_pairs in self.g2_stage_pairs:
                thetas = [params[p + 2 * k] for k in range(len(stage_pairs))]
                phis = [params[p + 2 * k + 1] for k in range(len(stage_pairs))]
                p += 2 * len(stage_pairs)
                g2_vals.append((thetas, phis))
            # Apply G2^\dagger
            self._apply_g2(g2_vals, sign=-1.0)
            # Middle Jastrow on NN pairs
            for i, j in self.nn_pairs:
                qml.IsingZZ(phi=params[p], wires=(i, j))
                p += 1
            # Apply G2
            self._apply_g2(g2_vals, sign=+1.0)

        # Layered body
        for _ in range(self.L):
            # U_G^{SA} at end of layer: read now, apply later
            g2_vals_layer: List[Tuple[List[float], List[float]]] = []
            for stage_pairs in self.g2_stage_pairs:
                thetas = [params[p + 2 * k] for k in range(len(stage_pairs))]
                phis = [params[p + 2 * k + 1] for k in range(len(stage_pairs))]
                p += 2 * len(stage_pairs)
                g2_vals_layer.append((thetas, phis))

            # U3^grp on disjoint triples
            n_triples = self._num_disjoint_triples()
            for t in range(n_triples):
                a = 3 * t
                triple = (a, a + 1, a + 2)
                if triple[2] < self.n_qubits:
                    qml.MultiRZ(theta=params[p], wires=triple)
                    p += 1

            # Grouped XY-Jastrow-PEX per commuting color
            beta_even = params[p]
            p += 1
            beta_odd = params[p]
            p += 1

            # Even group
            if len(self.group_even) > 0:
                self._apply_exchange_on_pairs(self.group_even, 0.5 * (beta_even))
            for i, j in self.jastrow_pairs_even:
                qml.IsingZZ(phi=params[p], wires=(i, j))
                p += 1
            if len(self.group_even) > 0:
                self._apply_exchange_on_pairs(self.group_even, -0.5 * (beta_even))
            for i, j in self.pex_pairs_even:
                # Number-preserving pair excitation proxy on NN group edges
                qml.SingleExcitation(phi=params[p], wires=(i, j))
                p += 1

            # Odd group
            if len(self.group_odd) > 0:
                self._apply_exchange_on_pairs(self.group_odd, 0.5 * (beta_odd))
            for i, j in self.jastrow_pairs_odd:
                qml.IsingZZ(phi=params[p], wires=(i, j))
                p += 1
            if len(self.group_odd) > 0:
                self._apply_exchange_on_pairs(self.group_odd, -0.5 * (beta_odd))
            for i, j in self.pex_pairs_odd:
                qml.SingleExcitation(phi=params[p], wires=(i, j))
                p += 1

            # XY^(2) shared parameter on NNN pairs
            if len(self.nnn_pairs) > 0:
                beta2 = params[p]
                p += 1
                self._apply_exchange_on_pairs(self.nnn_pairs, beta2)

            # pairZ sandwich: beta then ZZ on bound pairs then inverse beta
            beta_pairz = params[p]
            p += 1
            if len(self.bound_pairs) > 0:
                self._apply_exchange_on_pairs(self.bound_pairs, 0.5 * beta_pairz)
            for i, j in self.bound_pairs:
                qml.IsingZZ(phi=params[p], wires=(i, j))
                p += 1
            if len(self.bound_pairs) > 0:
                self._apply_exchange_on_pairs(self.bound_pairs, -0.5 * beta_pairz)

            # Final Gaussian block in the layer
            self._apply_g2(g2_vals_layer, sign=+1.0)

        # No measurements here
        return
