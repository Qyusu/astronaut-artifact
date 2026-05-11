from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ISCSSAPEXV2Ansatz(BaseVQEAnsatz):
    """IS-CS-SAPEX v2.0 — Adaptive-Seeding, Shot-Aware & Pruning-Ready

    A resource-prunable, connectivity-aware ansatz with adaptive seed amplitudes.

    Hyperparameters default to robust, high-accuracy presets based on empirical guidance
    from the IS-CS-SAPEX v2.0 design.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 4,
        enable_adaptive_seed: bool = True,
        # Heuristic calibration knobs (lightweight defaults; no shot-based probing performed here)
        Ns_probe: int = 2000,
        S: int = 20,
        target_SNR: float = 1.5,
        epsilon_probe: float = 0.01,
        linearity_tolerance: float = 0.10,
        # Pruning/resource knobs
        kappa_J: int = 2,
        pex_keep_fraction: float = 1.0,
        kprime_threshold: float = 0.8,
        use_u3: bool = True,
        use_hex: bool = True,
        use_nnn_xy: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()

        # Layers
        self.L: int = max(1, int(L))

        # Calibration (heuristic, no QNode evaluations here)
        self.enable_adaptive_seed: bool = bool(enable_adaptive_seed)
        self.Ns_probe: int = int(Ns_probe)
        self.S: int = int(S)
        self.target_SNR: float = float(target_SNR)
        self.epsilon_probe: float = float(epsilon_probe)
        self.linearity_tolerance: float = float(linearity_tolerance)

        # Pruning knobs
        self.kappa_J: int = max(1, int(kappa_J))  # Jastrow interaction range (distance <= kappa_J)
        self.pex_keep_fraction: float = float(max(0.0, min(1.0, pex_keep_fraction)))
        self.kprime_threshold: float = float(kprime_threshold)  # maps to k' (Givens depth)
        self.use_u3: bool = bool(use_u3)
        self.use_hex: bool = bool(use_hex)
        self.use_nnn_xy: bool = bool(use_nnn_xy)

        # Derived connectivity
        self.wires: List[int] = list(range(self.n_qubits))
        self.nn_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(self.n_qubits - 1)]
        self.nnn_pairs: List[Tuple[int, int]] = [(i, i + 2) for i in range(self.n_qubits - 2)]
        self.bound_pairs: List[Tuple[int, int]] = [(2 * i, 2 * i + 1) for i in range(self.n_qubits // 2)]

        self.group_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
        self.group_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]

        # Jastrow edges up to range kappa_J, partitioned into commuting groups by start-index parity
        self.jastrow_pairs_even: List[Tuple[int, int]] = []
        self.jastrow_pairs_odd: List[Tuple[int, int]] = []
        for d in range(1, self.kappa_J + 1):
            for i in range(self.n_qubits - d):
                pair = (i, i + d)
                if i % 2 == 0:
                    self.jastrow_pairs_even.append(pair)
                else:
                    self.jastrow_pairs_odd.append(pair)

        # PEX kept subsets (deterministic prefix for reproducibility)
        def keep_fraction(pairs: List[Tuple[int, int]], frac: float) -> List[Tuple[int, int]]:
            k = int(round(frac * len(pairs)))
            return pairs[:k]

        self.pex_keep_even: List[Tuple[int, int]] = keep_fraction(self.group_even, self.pex_keep_fraction)
        self.pex_keep_odd: List[Tuple[int, int]] = keep_fraction(self.group_odd, self.pex_keep_fraction)
        self.pex_keep_nnn: List[Tuple[int, int]] = keep_fraction(self.nnn_pairs, self.pex_keep_fraction)

        # G2/Gaussian depth k' from threshold knob (robust mapping)
        self.kprime_layers: int = self._kprime_from_threshold(self.kprime_threshold)
        # Brickwork schedule for G2 stages
        self.g2_stage_pairs: List[List[Tuple[int, int]]] = [
            (self.group_even if s % 2 == 0 else self.group_odd) for s in range(self.kprime_layers)
        ]

        # Heuristic adaptive seed amplitudes
        self.beta_seed: float = 0.07  # XY seed
        self.kappa_seed: float = 0.07  # PEX seed (excitation-preserving)
        self.calibration_meta: Dict[str, object] = {}
        if self.enable_adaptive_seed:
            self._heuristic_calibrate_seeds()

        # Parameter accounting per layer
        self._n_layer_params: int = self._count_params_per_layer()
        self.n_params: int = self.L * self._n_layer_params

    def _kprime_from_threshold(self, thr: float) -> int:
        t = max(0.0, min(1.0, thr))
        # Recommended: 0.7->2, 0.8->3, 0.9->4; interpolate otherwise
        if t <= 0.75:
            return 2
        if t <= 0.85:
            return 3
        return 4

    def _heuristic_calibrate_seeds(self) -> None:
        # Lightweight rule using system size; matches typical ranges in v2.0 report
        M = max(1, self.hamiltonian.get_spin_orbitals() // 2)
        if M <= 8:
            eps = 0.07
        elif M <= 16:
            eps = 0.075
        elif M <= 32:
            eps = 0.06
        else:
            eps = 0.06
        eps = float(max(0.04, min(0.10, eps)))
        self.beta_seed = eps
        self.kappa_seed = eps
        self.calibration_meta = {
            "selected_epsilon": eps,
            "method": "heuristic",
            "inputs": {
                "Ns_probe": self.Ns_probe,
                "S": self.S,
                "target_SNR": self.target_SNR,
                "epsilon_probe": self.epsilon_probe,
                "linearity_tolerance": self.linearity_tolerance,
            },
            "system": {
                "n_qubits": self.n_qubits,
                "spin_orbitals": self.hamiltonian.get_spin_orbitals(),
                "electrons": self.n_electrons,
            },
        }

    def _count_params_per_layer(self) -> int:
        n = 0
        # G2 parameters (theta, phi) per stage and pair
        g2_pairs_total = sum(len(stage) for stage in self.g2_stage_pairs)
        n += 2 * g2_pairs_total  # theta and phi per pair

        # U3 triple-body diagonal
        if self.use_u3:
            n += self._num_disjoint_triples()

        # Jastrow' inside G2 sandwich (use NN pairs for stability)
        n += len(self.nn_pairs)

        # U_hex: per NN pair
        if self.use_hex:
            n += len(self.nn_pairs)

        # PEX NNN block
        n += len(self.pex_keep_nnn)

        # Grouped XY-Jastrow-XY and PEX per group
        # two group betas
        n += 2
        n += len(self.jastrow_pairs_even) + len(self.jastrow_pairs_odd)
        n += len(self.pex_keep_even) + len(self.pex_keep_odd)

        # XY^(2)
        if self.use_nnn_xy:
            n += 1

        # pairZ sandwich: beta_pairZ + zeta per bound pair
        n += 1 + len(self.bound_pairs)
        return n

    def _num_disjoint_triples(self) -> int:
        return self.n_qubits // 3

    # --- Gate application helpers ---
    def _apply_xy_on_pairs(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        if angle == 0.0:
            return
        for i, j in pairs:
            qml.IsingXX(phi=angle, wires=(i, j))
            qml.IsingYY(phi=angle, wires=(i, j))

    def _apply_g2_stage(self, stage_pairs: List[Tuple[int, int]], thetas: List[float], phis: List[float], sign: float) -> None:
        # Apply per-pair local phase then SingleExcitation
        for (i, j), th, ph in zip(stage_pairs, thetas, phis):
            if ph != 0.0:
                qml.RZ(phi=sign * ph, wires=i)
            qml.SingleExcitation(phi=sign * th, wires=(i, j))

    def _apply_g2(self, g2_vals: List[Tuple[List[float], List[float]]], sign: float) -> None:
        # sign>0 forward order, sign<0 inverse order
        if sign > 0:
            iterable = range(len(self.g2_stage_pairs))
        else:
            iterable = reversed(range(len(self.g2_stage_pairs)))
        for s in iterable:
            stage_pairs = self.g2_stage_pairs[s]
            thetas, phis = g2_vals[s]
            self._apply_g2_stage(stage_pairs, thetas, phis, sign)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IS-CS-SAPEX v2.0 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Trainable parameters, shape (n_params,).
        """
        # Prepare HF reference |HF> by filling first Ne wires
        for w in range(min(self.n_electrons, self.n_qubits)):
            qml.PauliX(wires=w)

        # Seeds
        if len(self.nn_pairs) > 0:
            self._apply_xy_on_pairs(self.nn_pairs, self.beta_seed)
        for i, j in self.nn_pairs:
            qml.SingleExcitation(phi=self.kappa_seed, wires=(i, j))

        # Layered structure
        p = 0
        for _ in range(self.L):
            # G2 parameters per stage (read once, reuse for dagger and the final block)
            g2_vals: List[Tuple[List[float], List[float]]] = []  # [(thetas_stage, phis_stage), ...]
            for stage_pairs in self.g2_stage_pairs:
                thetas = [params[p + 2 * k] for k in range(len(stage_pairs))]
                phis = [params[p + 2 * k + 1] for k in range(len(stage_pairs))]
                p += 2 * len(stage_pairs)
                g2_vals.append((thetas, phis))

            # U3: disjoint triples MultiRZ
            if self.use_u3:
                num_triples = self._num_disjoint_triples()
                for t in range(num_triples):
                    a = 3 * t
                    triple = (a, a + 1, a + 2)
                    if triple[2] < self.n_qubits:
                        qml.MultiRZ(theta=params[p], wires=triple)
                        p += 1

            # G2^dagger
            self._apply_g2(g2_vals, sign=-1.0)

            # Jastrow' on NN pairs inside sandwich
            for i, j in self.nn_pairs:
                qml.IsingZZ(phi=params[p], wires=(i, j))
                p += 1

            # G2 forward
            self._apply_g2(g2_vals, sign=+1.0)

            # U_hex (use distinct params on NN edges)
            if self.use_hex:
                for i, j in self.nn_pairs:
                    qml.IsingXX(phi=params[p], wires=(i, j))
                    p += 1

            # PEX over NNN kept edges
            for i, j in self.pex_keep_nnn:
                qml.SingleExcitation(phi=params[p], wires=(i, j))
                p += 1

            # Grouped XY-Jastrow-XY and PEX per commuting group
            # Group c=0 (even), c=1 (odd) betas
            beta_J_even = params[p]
            p += 1
            beta_J_odd = params[p]
            p += 1

            # Group even
            if len(self.group_even) > 0:
                self._apply_xy_on_pairs(self.group_even, 0.5 * beta_J_even)
            for i, j in self.jastrow_pairs_even:
                qml.IsingZZ(phi=params[p], wires=(i, j))
                p += 1
            if len(self.group_even) > 0:
                self._apply_xy_on_pairs(self.group_even, -0.5 * beta_J_even)
            for i, j in self.pex_keep_even:
                qml.SingleExcitation(phi=params[p], wires=(i, j))
                p += 1

            # Group odd
            if len(self.group_odd) > 0:
                self._apply_xy_on_pairs(self.group_odd, 0.5 * beta_J_odd)
            for i, j in self.jastrow_pairs_odd:
                qml.IsingZZ(phi=params[p], wires=(i, j))
                p += 1
            if len(self.group_odd) > 0:
                self._apply_xy_on_pairs(self.group_odd, -0.5 * beta_J_odd)
            for i, j in self.pex_keep_odd:
                qml.SingleExcitation(phi=params[p], wires=(i, j))
                p += 1

            # XY^(2) on NNN pairs (single scalar)
            if self.use_nnn_xy and len(self.nnn_pairs) > 0:
                beta2 = params[p]
                p += 1
                self._apply_xy_on_pairs(self.nnn_pairs, beta2)

            # pairZ block: XY sandwich with shared beta, then ZZ per bound pair
            beta_pairZ = params[p]
            p += 1
            if len(self.bound_pairs) > 0:
                self._apply_xy_on_pairs(self.bound_pairs, 0.5 * beta_pairZ)
            for i, j in self.bound_pairs:
                qml.IsingZZ(phi=params[p], wires=(i, j))
                p += 1
            if len(self.bound_pairs) > 0:
                self._apply_xy_on_pairs(self.bound_pairs, -0.5 * beta_pairZ)

            # Final Gaussian block U_G^{SA} reusing the same stage angles (no extra params)
            self._apply_g2(g2_vals, sign=+1.0)

        # No measurements here (handled externally)
        return
