from typing import List, Sequence, Tuple, Optional, Dict, cast

import pennylane as qml
import pennylane.numpy as qnp
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DistanceBinnedDualMatchingStirredRank3ZZR2GeminalEvenOddRingsTFOrbitalAware(BaseVQEAnsatz):
    """Distance‑Binned Dual‑Matching with Ancilla‑Free Stirred Rank‑3 ZZ, Unconditional r=2 Geminal, Even/Odd Ring Tilings (TF‑downfolded, orbital‑aware).

    Device/topology independent. Parameter count scales O(N^2) with number of qubits N.

    Args:
        device: backend device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        L: number of dual‑sandwich layers; default 1 + floor(N_act/8), clamped to [2, 6]
        Dmax: brickwork maximum distance; default min(4, floor(N_act/4)) with lower bound 1
        epsilon0: base micro‑conjugation magnitude for stir wrapping (adaptive scaler)
        alt_stir_phase: small constant ZZ phase for alternating NN stir
        orb_variational: if True, OrbitalRotation preconditioning angles are variational; else fixed small pre‑optimized angles
        eta_support: geminal support coverage target (heuristic placeholder for selection logic)
        tau_ring: ring selection threshold (heuristic placeholder; used to decide enabling rings)
        gamma_TF: TF retention fraction (heuristic placeholder for weights)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        Dmax: Optional[int] = None,
        epsilon0: float = 0.02,
        alt_stir_phase: float = 0.008,
        orb_variational: bool = False,
        eta_support: float = 0.85,
        tau_ring: float = 1e-4,
        gamma_TF: float = 0.995,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            n_spin_act = self.hamiltonian.get_active_spin_orbitals()
            if n_spin_act is None or n_spin_act <= 0:
                n_spin_act = self.hamiltonian.get_spin_orbitals()
        except Exception:
            n_spin_act = self.n_qubits
        if n_spin_act is None or n_spin_act <= 0:
            n_spin_act = self.n_qubits
        n_spin_act = int(n_spin_act)
        m_spatial = max(1, n_spin_act // 2)

        try:
            nelec = self.hamiltonian.get_active_electrons()
            if nelec is None or nelec <= 0:
                nelec = self.hamiltonian.get_electrons()
        except Exception:
            nelec = self.hamiltonian.get_electrons()
        if nelec is None:
            nelec = min(self.n_qubits, 2 * m_spatial)
        self.nelec = int(max(0, min(self.n_qubits, nelec)))

        # Hyperparameters
        if L is None:
            from math import floor

            L = max(2, min(6, 1 + floor(m_spatial / 8)))
        self.L = int(L)
        if Dmax is None:
            from math import floor

            Dmax = max(1, min(4, floor(m_spatial / 4)))
        self.Dmax = int(Dmax)
        self.epsilon0 = float(epsilon0)
        self.alt_stir_phase = float(alt_stir_phase)
        self.orb_variational = bool(orb_variational)
        self.eta_support = float(eta_support)
        self.tau_ring = float(tau_ring)
        self.gamma_TF = float(gamma_TF)

        # Heuristic diagnostics for adaptive epsilon
        occ = self.nelec
        virt = max(0, self.n_qubits - occ)
        if occ > 0 and virt > 0:
            ratio = min(occ, virt) / max(1.0, max(occ, virt))
        else:
            ratio = 0.0
        # Map ratio in [0, ~0.5] to f in [0.5, 1.5] and clamp eps to [0.01, 0.06]
        f_scale = 0.5 + min(1.0, max(0.0, ratio / 0.2))
        self.epsilon_wrap = float(max(0.01, min(0.06, self.epsilon0 * f_scale)))

        # Canonical wire chain
        self.wires: List[int] = list(range(self.n_qubits))

        # Distance-binned edges
        self.edges_by_dist: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, max(1, self.Dmax) + 1):
            edges_d = [(i, i + d) for i in range(self.n_qubits - d)]
            if len(edges_d) > 0:
                self.edges_by_dist[d] = edges_d
        self.nn_edges: List[Tuple[int, int]] = self.edges_by_dist.get(1, [])
        self.d2_edges: List[Tuple[int, int]] = self.edges_by_dist.get(2, [])
        self.long_edges: List[Tuple[int, int]] = []
        for d in range(3, max(1, self.Dmax) + 1):
            self.long_edges.extend(self.edges_by_dist.get(d, []))

        # Matchings (parity split)
        def parity_split(edges: Sequence[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            m1 = [e for e in edges if (e[0] % 2) == 0]
            m2 = [e for e in edges if (e[0] % 2) == 1]
            return m1, m2

        self.M1_d1, self.M2_d1 = parity_split(self.nn_edges)
        self.M1_d2, self.M2_d2 = parity_split(self.d2_edges)
        self.M1_dL, self.M2_dL = parity_split(self.long_edges)

        # Brickwork distances list
        self.bw_distances: List[int] = [d for d in range(1, self.Dmax + 1) if d in self.edges_by_dist]

        # Ring tilings (even/odd disjoint 4-cycles)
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

        # Geminal quads near Fermi frontier (unconditional r=2)
        self.gem_quads: List[Tuple[int, int, int, int]] = []
        if occ >= 2 and virt >= 2 and (occ + 1) < self.n_qubits:
            self.gem_quads.append((occ - 2, occ - 1, occ, occ + 1))
        if occ >= 4 and virt >= 4 and (occ + 3) < self.n_qubits:
            self.gem_quads.append((occ - 4, occ - 3, occ + 2, occ + 3))
        self.gem_quads = self.gem_quads[:2]

        # Orbital preconditioning pairs: neighbor spatial orbital rotations
        self.orb_pairs: List[Tuple[int, int, int, int]] = []
        if (self.n_qubits % 2) == 0 and (m_spatial >= 2):
            for s in range(0, 2 * (m_spatial - 1), 2):
                a = s
                b = s + 1
                c = s + 2
                d = s + 3
                if d < self.n_qubits:
                    self.orb_pairs.append((a, b, c, d))
        # Fixed small angles for non-variational orbital preconditioning
        self.orb_fixed_phi: List[float] = []
        if len(self.orb_pairs) > 0:
            base_phi = 0.05 * (0.5 + 0.5 * ratio)
            self.orb_fixed_phi = [base_phi for _ in self.orb_pairs]

        # Rank-3 ZZ global modes over wires
        import numpy as _np

        n = max(1, self.n_qubits)
        p = qnp.arange(n, dtype=float)
        v0 = qnp.ones(n, dtype=float)
        v1 = qnp.cos(2.0 * qnp.pi * (p + 0.5) / max(2, n))
        v2 = qnp.sin(2.0 * qnp.pi * (p + 1.0) / max(2, n))
        self.rank3_modes: List[_np.ndarray] = [v0, v1, v2]

        # Parameter accounting
        self.c_orb = len(self.orb_pairs) if self.orb_variational else 0
        self.c_pre_mix = 2 if len(self.nn_edges) > 0 else 0
        self.c_L1_full = len(self.nn_edges)
        self.c_rank3 = 3  # shared across both insertions
        self.c_BW = len(self.bw_distances)
        self.c_gem = len(self.gem_quads)
        self.c_ringA = 1 if len(self.rings_A) > 0 else 0
        self.c_ringB = 1 if len(self.rings_B) > 0 else 0

        # Active bins among {d1, d2, dL}
        self.active_bins: List[str] = []
        if len(self.nn_edges) > 0:
            self.active_bins.append("d1")
        if len(self.d2_edges) > 0:
            self.active_bins.append("d2")
        if len(self.long_edges) > 0:
            self.active_bins.append("dL")
        self.c_dualsand = 3 * len(self.active_bins) * self.L

        self.n_params = (
            self.c_orb
            + self.c_pre_mix
            + self.c_L1_full
            + self.c_rank3
            + self.c_BW
            + self.c_gem
            + self.c_ringA
            + self.c_ringB
            + self.c_dualsand
        )

    def _prepare_reference(self) -> None:
        # Hartree–Fock-like reference: occupy lowest `nelec` spin orbitals
        if self.n_qubits <= 0:
            return
        import numpy as _np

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
        # Use nearest-neighbour parity matchings for low-depth stir
        m1 = [e for e in self.nn_edges if (e[0] % 2) == 0]
        m2 = [e for e in self.nn_edges if (e[0] % 2) == 1]
        self._apply_single_exc_layer(m1, eps)
        self._apply_single_exc_layer(m2, eps)

    def _apply_rank3_zz(self, lam0: float, lam1: float, lam2: float) -> None:
        # exp(-i * sum_{p<q} (4 * sum_t lambda_t v_t[p] v_t[q]) ZZ_{pq}/2) via IsingZZ(phi)
        if self.n_qubits <= 1:
            return
        v0, v1, v2 = self.rank3_modes
        for p in range(self.n_qubits - 1):
            for q in range(p + 1, self.n_qubits):
                coeff = lam0 * v0[p] * v0[q] + lam1 * v1[p] * v1[q] + lam2 * v2[p] * v2[q]
                phi = 4.0 * coeff
                qml.IsingZZ(phi=phi, wires=[p, q])

    def _apply_ring_exchange(self, ring: Tuple[int, int, int, int], zeta: float) -> None:
        a, b, c, d = ring
        # forward ladder
        qml.SingleExcitation(phi=zeta, wires=[a, b])
        qml.SingleExcitation(phi=zeta, wires=[b, c])
        qml.SingleExcitation(phi=zeta, wires=[c, d])
        qml.SingleExcitation(phi=zeta, wires=[d, a])
        # diagonal phases
        qml.IsingZZ(phi=zeta, wires=[a, c])
        qml.IsingZZ(phi=zeta, wires=[b, d])
        # backward ladder (inverse)
        qml.SingleExcitation(phi=-zeta, wires=[c, d])
        qml.SingleExcitation(phi=-zeta, wires=[b, c])
        qml.SingleExcitation(phi=-zeta, wires=[a, b])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Reference state
        self._prepare_reference()

        idx = 0

        # Helper to safely extract scalar-like values (supports ArrayBox)
        def _safe_scalar(x):
            try:
                return float(x)
            except Exception:
                return qml.math.squeeze(x)

        # Optional orbital preconditioning
        if self.orb_variational and len(self.orb_pairs) > 0:
            for (a, b, c, d) in self.orb_pairs:
                phi = _safe_scalar(params[idx])
                idx += 1
                qml.OrbitalRotation(phi=phi, wires=[a, b, c, d])
        elif len(self.orb_pairs) > 0 and len(self.orb_fixed_phi) == len(self.orb_pairs):
            for (phi, (a, b, c, d)) in zip(self.orb_fixed_phi, self.orb_pairs):
                qml.OrbitalRotation(phi=float(phi), wires=[a, b, c, d])

        # Minimal pre-mix exchanges on NN (even/odd tied angles)
        if self.c_pre_mix == 2:
            chi1 = _safe_scalar(params[idx]); idx += 1
            chi2 = _safe_scalar(params[idx]); idx += 1
            m_even = [e for e in self.nn_edges if (e[0] % 2) == 0]
            m_odd = [e for e in self.nn_edges if (e[0] % 2) == 1]
            self._apply_single_exc_layer(m_even, chi1)
            self._apply_single_exc_layer(m_odd, chi2)

        # L1_full: per-edge NN parameters
        for a, b in self.nn_edges:
            theta = _safe_scalar(params[idx]); idx += 1
            qml.SingleExcitation(phi=theta, wires=[a, b])

        # First stirred rank-3 ZZ insertion (shared lambdas)
        lam0 = _safe_scalar(params[idx]); lam1 = _safe_scalar(params[idx + 1]); lam2 = _safe_scalar(params[idx + 2]); idx += 3
        self._apply_micro_exchange(self.epsilon_wrap)
        self._apply_rank3_zz(lam0, lam1, lam2)
        self._apply_micro_exchange(-self.epsilon_wrap)

        # Brickwork passes for distances 1..Dmax (tied per distance)
        for d in self.bw_distances:
            vtheta = _safe_scalar(params[idx]); idx += 1
            for i in range(self.n_qubits - d):
                qml.SingleExcitation(phi=vtheta, wires=[i, i + d])

        # Second stirred rank-3 ZZ insertion (reuse same lambdas)
        self._apply_micro_exchange(self.epsilon_wrap)
        self._apply_rank3_zz(lam0, lam1, lam2)
        self._apply_micro_exchange(-self.epsilon_wrap)

        # Alternating small ZZ stir on NN edges (fixed, ancilla-free)
        if self.alt_stir_phase != 0.0 and len(self.nn_edges) > 0:
            for k, (a, b) in enumerate(self.nn_edges):
                sign = 1.0 if (k % 2) == 0 else -1.0
                qml.IsingZZ(phi=float(sign * self.alt_stir_phase), wires=[a, b])

        # Unconditional r=2 geminal channels (two DoubleExcitations if available)
        for quad in self.gem_quads:
            kappa = _safe_scalar(params[idx]); idx += 1
            qml.DoubleExcitation(phi=kappa, wires=list(quad))

        # Split ring tilings (two tied parameters if rings present)
        if len(self.rings_A) > 0:
            zA = _safe_scalar(params[idx]); idx += 1
            for ring in self.rings_A:
                self._apply_ring_exchange(ring, zA)
        if len(self.rings_B) > 0:
            zB = _safe_scalar(params[idx]); idx += 1
            for ring in self.rings_B:
                self._apply_ring_exchange(ring, zB)

        # Dual-matching asymmetric sandwiches per distance bin
        for _ in range(self.L):
            for bin_name in self.active_bins:
                if bin_name == "d1":
                    E = self.nn_edges; M1 = self.M1_d1; M2 = self.M2_d1
                elif bin_name == "d2":
                    E = self.d2_edges; M1 = self.M1_d2; M2 = self.M2_d2
                else:
                    E = self.long_edges; M1 = self.M1_dL; M2 = self.M2_dL
                thetaA = _safe_scalar(params[idx]); idx += 1
                lam = _safe_scalar(params[idx]); idx += 1
                thetaB = _safe_scalar(params[idx]); idx += 1
                self._apply_single_exc_layer(M1, thetaA)
                self._apply_iszing_layer(E, lam)
                self._apply_single_exc_layer(M2, thetaB)

        return None
