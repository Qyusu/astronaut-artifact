from typing import List, Sequence, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class StirWrappedAFRank3ZZR2GeminalSplitRingDualMatchingRefined(BaseVQEAnsatz):
    """Stir‑Wrapped, Ancilla‑Free Rank‑3 ZZ + Unconditional r=2 Geminal + Split Ring Tilings within Dual‑Matching Sandwich Core (Refined).

    This ansatz prepares a Hartree–Fock reference and applies:
      - small pre-mix exchanges (two tied angles on even/odd matchings),
      - a full nearest-neighbour layer with per-edge trainables,
      - four brickwork passes (distance 1..4) with tied angles,
      - a micro-conjugated ancilla-free rank-3 ZZ Jastrow (3 trainables),
      - explicit pair-hopping block (K_pair DoubleExcitations),
      - an unconditional r=2 geminal (2 DoubleExcitations),
      - split ring tilings (two tied angles for disjoint 4-qubit rings),
      - L dual-matching sandwich layers [M1 exchanges -> ZZ NN -> M2 exchanges] with tied angles per sub-block.

    All patterns are topology-agnostic and defined over a canonical wire chain.

    Args:
        device: backend device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        m_max: cap on active spatial orbitals (informational default; not used to alter qubit count here)
        d_max: degree cap proxy (used to bound helper constructs; default 3)
        L: number of dual-sandwich layers (default scales with active space, upper-bounded by 6)
        K_pair: number of explicit pair-hopping channels (default ~ m/3, capped by availability)
        bins: logical bin count used in scheduling heuristics (unused in this simplified compile; kept for API completeness)
        epsilon_wrap: micro-conjugation magnitude for stir-wrapping (default 0.02)
        support_clip_k: geminal support clipping size (kept for API completeness; fixed patterns here)
        measurement_strategy: placeholder configuration flag (not used inside the ansatz circuit)
        use_ACA: placeholder configuration flag (not used inside the ansatz circuit)
        optimizer_choice: placeholder configuration flag (not used inside the ansatz circuit)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        m_max: Optional[int] = None,
        d_max: int = 3,
        L: Optional[int] = None,
        K_pair: Optional[int] = None,
        bins: int = 2,
        epsilon_wrap: float = 0.02,
        support_clip_k: int = 3,
        measurement_strategy: str = "grouping",
        use_ACA: bool = False,
        optimizer_choice: str = "L-BFGS-B",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        try:
            active_spin_orbs = self.hamiltonian.get_active_spin_orbitals()
            if active_spin_orbs is None or active_spin_orbs <= 0:
                active_spin_orbs = self.hamiltonian.get_spin_orbitals()
        except Exception:
            active_spin_orbs = self.n_qubits
        if active_spin_orbs is None or active_spin_orbs <= 0:
            active_spin_orbs = self.n_qubits
        m_spatial = max(1, active_spin_orbs // 2)

        # Electrons (as number of occupied spin orbitals)
        try:
            nelec = self.hamiltonian.get_active_electrons()
            if nelec is None or nelec <= 0:
                nelec = self.hamiltonian.get_electrons()
        except Exception:
            nelec = self.hamiltonian.get_electrons()
        if nelec is None:
            nelec = min(self.n_qubits, 2 * m_spatial)
        self.nelec = int(max(0, min(self.n_qubits, nelec)))

        # Hyperparameters and defaults
        if m_max is None:
            # informational only in this implementation
            from math import ceil

            m_max = min(16, int(ceil(0.6 * m_spatial)))
        self.m_max = int(max(1, m_max))
        self.d_max = int(max(1, d_max))
        if L is None:
            from math import ceil

            L = min(6, max(2, int(ceil(m_spatial / 4))))
        self.L = int(max(0, L))
        if K_pair is None:
            from math import ceil

            K_pair = min(4, int(ceil(m_spatial / 3)))
        self.K_pair = int(max(0, K_pair))
        self.bins = int(max(1, bins))
        self.epsilon_wrap = float(epsilon_wrap)
        self.support_clip_k = int(max(1, support_clip_k))
        self.measurement_strategy = measurement_strategy
        self.use_ACA = bool(use_ACA)
        self.optimizer_choice = optimizer_choice

        # Canonical wire list and helpers
        self.wires: List[int] = list(range(self.n_qubits))
        self.nearest_edges: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(self.n_qubits - 1)
        ]
        self.match_even: List[Tuple[int, int]] = [e for e in self.nearest_edges if (e[0] % 2) == 0]
        self.match_odd: List[Tuple[int, int]] = [e for e in self.nearest_edges if (e[0] % 2) == 1]
        # Brickwork distances 1..4, only keep if at least one pair exists
        self.bw_distances: List[int] = [
            d for d in range(1, 5) if any((i + d) < self.n_qubits for i in range(self.n_qubits))
        ]

        # Ring tilings (disjoint 4-site rings)
        self.rings_A: List[Tuple[int, int, int, int]] = [
            (s, s + 1, s + 2, s + 3)
            for s in range(0, max(0, self.n_qubits - 3), 4)
            if (s + 3) < self.n_qubits
        ]
        self.rings_B: List[Tuple[int, int, int, int]] = [
            (s, s + 1, s + 2, s + 3)
            for s in range(2, max(0, self.n_qubits - 3), 4)
            if (s + 3) < self.n_qubits
        ]

        # Pair-hopping quads: (i,i+1 -> v,v+1) style
        occ = self.nelec
        virt = max(0, self.n_qubits - occ)
        self.pair_quads_all: List[Tuple[int, int, int, int]] = []
        max_pairs = min(occ // 2, virt // 2)
        for t in range(max_pairs):
            i0 = 2 * t
            j0 = i0 + 1
            k0 = occ + 2 * t
            l0 = k0 + 1
            if l0 < self.n_qubits:
                self.pair_quads_all.append((i0, j0, k0, l0))
        # apply K_pair cap
        self.pair_quads: List[Tuple[int, int, int, int]] = self.pair_quads_all[: self.K_pair]

        # Unconditional r=2 geminal quads (near frontier)
        self.gem_quads: List[Tuple[int, int, int, int]] = []
        if occ >= 2 and virt >= 2 and (occ + 1) < self.n_qubits:
            self.gem_quads.append((occ - 2, occ - 1, occ, occ + 1))
        if occ >= 4 and virt >= 4 and (occ + 3) < self.n_qubits:
            self.gem_quads.append((occ - 4, occ - 3, occ + 2, occ + 3))
        self.gem_quads = self.gem_quads[:2]

        # Rank-3 ZZ mode vectors over wires (simple low-rank harmonic basis)
        import pennylane.numpy as _np

        n = max(1, self.n_qubits)
        p = _np.arange(n)
        v0 = _np.ones(n, dtype=float)
        # harmonic modes (shifted to avoid trivial symmetries)
        v1 = _np.cos(2.0 * _np.pi * (p + 0.5) / max(2, n))
        v2 = _np.sin(2.0 * _np.pi * (p + 1.0) / max(2, n))
        self.rank3_modes: List[_np.ndarray] = [v0, v1, v2]

        # Constant stir phase for PD stir (ancilla-free ZZ on NN)
        self.pd_stir_phase: float = 0.01

        # Parameter accounting
        #  - pre-mix: 2 (even/odd) if there is at least one edge
        self.c_pre_mix = 2 if len(self.nearest_edges) > 0 else 0
        #  - L1_full: one per NN edge
        self.c_L1_full = len(self.nearest_edges)
        #  - BW distances: one per available distance
        self.c_BW = len(self.bw_distances)
        #  - rank-3 ZZ: 3 lambdas
        self.c_rank3 = 3
        #  - pair-hopping: one per selected quad
        self.c_pair = len(self.pair_quads)
        #  - geminal r=2: up to 2 channels
        self.c_gem = len(self.gem_quads)
        #  - ring tilings: one per nonempty tiling
        self.c_ringA = 1 if len(self.rings_A) > 0 else 0
        self.c_ringB = 1 if len(self.rings_B) > 0 else 0
        #  - dual-sandwich layers: 3 params per layer (thetaA, lambdaZZ, thetaB)
        self.c_dualsand = 3 * self.L if len(self.nearest_edges) > 0 else 0

        self.n_params = (
            self.c_pre_mix
            + self.c_L1_full
            + self.c_BW
            + self.c_rank3
            + self.c_pair
            + self.c_gem
            + self.c_ringA
            + self.c_ringB
            + self.c_dualsand
        )

    def _prepare_reference(self) -> None:
        # Hartree–Fock-like reference: occupy lowest 'nelec' spin orbitals
        if self.n_qubits <= 0:
            return
        import pennylane.numpy as _np

        bits = _np.zeros(self.n_qubits, dtype=int)
        if self.nelec > 0:
            bits[: min(self.nelec, self.n_qubits)] = 1
        qml.BasisState(state=bits, wires=self.wires)

    def _apply_single_exc_layer(self, edges: Sequence[Tuple[int, int]], angle: float) -> None:
        for a, b in edges:
            qml.SingleExcitation(phi=angle, wires=[a, b])

    def _apply_iszing_layer(self, edges: Sequence[Tuple[int, int]], phi: float) -> None:
        for a, b in edges:
            qml.IsingZZ(phi=phi, wires=[a, b])

    def _apply_micro_exchange(self, eps: float) -> None:
        if eps == 0.0:
            return
        # Use nearest-neighbour even+odd matchings for O(1) depth stir
        self._apply_single_exc_layer(self.match_even, eps)
        self._apply_single_exc_layer(self.match_odd, eps)

    def _apply_rank3_zz(self, lambdas: Sequence[float]) -> None:
        # Implements prod_{p<q} exp(-i (2*sum_t lambda_t v_t[p] v_t[q]) Z_p Z_q)
        # Using IsingZZ: exp(-i phi/2 Z Z), hence phi = 2 * (2 * sum) = 4 * sum_t lambda_t v[p] v[q]
        import pennylane.numpy as _np

        if self.n_qubits <= 1:
            return
        v0, v1, v2 = self.rank3_modes
        lam0 = lambdas[0]
        lam1 = lambdas[1]
        lam2 = lambdas[2]
        for p in range(self.n_qubits - 1):
            for q in range(p + 1, self.n_qubits):
                coeff = (
                    lam0 * v0[p] * v0[q]
                    + lam1 * v1[p] * v1[q]
                    + lam2 * v2[p] * v2[q]
                )
                phi = 4.0 * coeff
                qml.IsingZZ(phi=phi, wires=[p, q])

    def _apply_ring_exchange(self, ring: Tuple[int, int, int, int], zeta: float) -> None:
        a, b, c, d = ring
        # ladder forward
        qml.SingleExcitation(phi=zeta, wires=[a, b])
        qml.SingleExcitation(phi=zeta, wires=[b, c])
        qml.SingleExcitation(phi=zeta, wires=[c, d])
        qml.SingleExcitation(phi=zeta, wires=[d, a])
        # diagonal ring phase proxies
        qml.IsingZZ(phi=zeta, wires=[a, c])
        qml.IsingZZ(phi=zeta, wires=[b, d])
        # ladder backward (inverse)
        qml.SingleExcitation(phi=-zeta, wires=[c, d])
        qml.SingleExcitation(phi=-zeta, wires=[b, c])
        qml.SingleExcitation(phi=-zeta, wires=[a, b])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Reference state
        self._prepare_reference()

        idx = 0

        # Small pre-mix exchanges (even/odd)
        if self.c_pre_mix == 2:
            chi1 = params[idx]
            idx += 1
            chi2 = params[idx]
            idx += 1
            self._apply_single_exc_layer(self.match_even, chi1)
            self._apply_single_exc_layer(self.match_odd, chi2)

        # L1_full: nearest-neighbour per-edge parameters
        for a, b in self.nearest_edges:
            if idx < len(params):
                theta_ab = params[idx]
                idx += 1
                qml.SingleExcitation(phi=theta_ab, wires=[a, b])

        # Brickwork passes for distances 1..4 with tied angles
        for d in self.bw_distances:
            if idx < len(params):
                vtheta = params[idx]
                idx += 1
                for i in range(self.n_qubits - d):
                    qml.SingleExcitation(phi=vtheta, wires=[i, i + d])

        # Micro-conjugation (stir wrap) before rank-3 ZZ
        self._apply_micro_exchange(self.epsilon_wrap)

        # Ancilla-free rank-3 ZZ Jastrow (3 trainables)
        if self.c_rank3 == 3 and (idx + 2) < len(params):
            lam0 = params[idx]
            lam1 = params[idx + 1]
            lam2 = params[idx + 2]
            idx += 3
            self._apply_rank3_zz([lam0, lam1, lam2])

        # Micro-conjugation (inverse) after rank-3 ZZ
        self._apply_micro_exchange(-self.epsilon_wrap)

        # Explicit pair-hopping block
        for q in self.pair_quads:
            if idx < len(params):
                phi = params[idx]
                idx += 1
                qml.DoubleExcitation(phi=phi, wires=list(q))

        # PD stir: small constant ZZ on nearest-neighbour pairs
        if self.pd_stir_phase != 0.0 and len(self.nearest_edges) > 0:
            self._apply_iszing_layer(self.nearest_edges, self.pd_stir_phase)

        # Unconditional r=2 geminal channels
        for q in self.gem_quads:
            if idx < len(params):
                kappa = params[idx]
                idx += 1
                qml.DoubleExcitation(phi=kappa, wires=list(q))

        # Split ring tilings (two tied parameters if rings present)
        if self.c_ringA == 1 and idx < len(params):
            zA = params[idx]
            idx += 1
            for ring in self.rings_A:
                self._apply_ring_exchange(ring, zA)
        if self.c_ringB == 1 and idx < len(params):
            zB = params[idx]
            idx += 1
            for ring in self.rings_B:
                self._apply_ring_exchange(ring, zB)

        # Dual-matching asymmetric sandwich layers
        for _ in range(self.L):
            if idx < len(params):
                thetaA = params[idx]
                idx += 1
                self._apply_single_exc_layer(self.match_even, thetaA)
            if idx < len(params):
                lamSand = params[idx]
                idx += 1
                # ZZ on nearest-neighbour edges inside the sandwich
                self._apply_iszing_layer(self.nearest_edges, lamSand)
            if idx < len(params):
                thetaB = params[idx]
                idx += 1
                self._apply_single_exc_layer(self.match_odd, thetaB)

        # No measurements here; measurement is handled by the VQE workflow outside this ansatz.
        return None
