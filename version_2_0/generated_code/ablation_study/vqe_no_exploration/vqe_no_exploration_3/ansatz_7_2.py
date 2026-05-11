from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import random


class VerifiedCoverageGroupedGuardedInterleavedAnsatzOVXVer2(BaseVQEAnsatz):
    """Verified-Coverage Grouped-Guarded Interleaved Ansatz with OV-Kick (vGG-IA-OVX, ver2).

    Spin-adapted, particle-number and Sz-preserving ansatz with:
      - HF reference
      - OV-kick seed (optional trainable epsilon)
      - Small non-diagonal seed blocks (EX and PEX) for robust start
      - Layered grouped interleaving of spin-adapted Givens (spatial OrbitalRotation),
        pair-Z phases, stride-2 exciters, Jastrow (ZZ), singlet PEX (DoubleExcitation),
        range-2 variants, dual-basis micro-sandwich (G2k • J' • G2k^†), and local phases.

    Defaults target high accuracy while remaining hardware efficient; parameter count and
    gate structure scale with the number of (active) spin orbitals but are independent of
    the device qubit count interface.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): problem Hamiltonian
        layers (int, optional): number of macro layers L. Default 3.
        mu_cb (float, optional): fraction determining the change-of-basis mesh depth k ≈ ceil(mu_cb * n_orb).
            Default 0.2.
        include_range2 (bool, optional): include range-2 (NNN) PEX and XY blocks per layer. Default True.
        stride2_enabled (bool, optional): include stride-2 EX block per layer with a shared angle. Default True.
        rng_seed (int, optional): RNG seed for deterministic small seed amplitudes. Default 7.
        seed_amp (float, optional): amplitude for small non-trainable seed gates. Default 1e-2.
        epsilon0 (float, optional): OV-kick base strength. Default 1e-3.
        trainable_epsilon0 (bool, optional): if True, epsilon0 is optimized as the first parameter. Default False.
        ov_kick_K (int, optional): number of virtuals per occupied used by OV-kick per spin. Default 2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        mu_cb: float = 0.2,
        include_range2: bool = True,
        stride2_enabled: bool = True,
        rng_seed: int = 7,
        seed_amp: float = 1e-2,
        epsilon0: float = 1e-3,
        trainable_epsilon0: bool = False,
        ov_kick_K: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed getters only
        n_spin = self.hamiltonian.get_active_spin_orbitals()
        if not n_spin:
            n_spin = self.hamiltonian.get_spin_orbitals()
        self.n_qubits = int(n_spin)
        self.n_orb = max(0, self.n_qubits // 2)

        nelec = self.hamiltonian.get_active_electrons()
        if not nelec:
            nelec = self.hamiltonian.get_electrons()
        nelec = int(nelec)
        # Closed-/open-shell split (alpha first, beta second)
        self.n_alpha = (nelec + 1) // 2
        self.n_beta = nelec // 2

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.mu_cb = float(mu_cb)
        self.include_range2 = bool(include_range2)
        self.stride2_enabled = bool(stride2_enabled)
        self.epsilon0_default = float(epsilon0)
        self.trainable_epsilon0 = bool(trainable_epsilon0)
        self.ov_kick_K = max(0, int(ov_kick_K))

        # Deterministic small seeds
        self.seed_amp = float(seed_amp)
        rng = random.Random(int(rng_seed))
        # Seed amplitudes per NN spatial pair
        self.seed_ex_nn: List[float] = [
            rng.uniform(-self.seed_amp, self.seed_amp) for _ in range(max(0, self.n_orb - 1))
        ]
        self.seed_pex_nn: List[float] = [
            rng.uniform(-self.seed_amp, self.seed_amp) for _ in range(max(0, self.n_orb - 1))
        ]

        # Spin block offset (alpha [0..n_orb-1], beta [n_orb..2*n_orb-1])
        self.beta_off = self.n_orb

        # Mesh pairs for in-layer spin-adapted Givens (single sweep: even->odd)
        self.sa_pairs: List[Tuple[int, int]] = self._single_sweep_pairs(self.n_orb)
        # Change-of-basis depth (k) and pairs (repeated sweeps)
        k_depth = max(1, int(math.ceil(self.mu_cb * self.n_orb)))
        # Cap k_depth mildly for stability on large problems
        if self.n_orb <= 12:
            k_depth = min(k_depth, 8)
        elif self.n_orb <= 24:
            k_depth = min(k_depth, 6)
        else:
            k_depth = min(k_depth, 4)
        self.cb_pairs: List[Tuple[int, int]] = self._mesh_pairs(self.n_orb, k_depth)

        # Precompute parameter count
        self.n_params = 0
        if self.trainable_epsilon0:
            self.n_params += 1  # epsilon0

        per_layer = 0
        # U_G^SA: one angle per SA pair
        per_layer += len(self.sa_pairs)
        # U_pairZ: one per spatial orbital (alpha-beta ZZ)
        per_layer += self.n_orb
        # U_EX^(2): one shared angle per layer if enabled and n_orb>=3
        if self.stride2_enabled and self.n_orb >= 3:
            per_layer += 1
        # U_J^S (NN ZZ across spatial): one per edge
        per_layer += max(0, self.n_orb - 1)
        # U_PEX^NN: one per NN pair
        per_layer += max(0, self.n_orb - 1)
        # U_PEX^NNN: one per NNN pair
        if self.include_range2 and self.n_orb >= 3:
            per_layer += max(0, self.n_orb - 2)
        # U_hex (NNN XY) per pair
        if self.include_range2 and self.n_orb >= 3:
            per_layer += max(0, self.n_orb - 2)
        # G2k change-of-basis (forward only; dagger uses same angles)
        per_layer += len(self.cb_pairs)
        # U_J^S' post-sandwich
        per_layer += max(0, self.n_orb - 1)
        # Local U3 phases (use RZ per qubit)
        per_layer += self.n_qubits

        self.n_params += self.layers * per_layer

        # Prepare HF occupation vector
        self.hf_state = self._hf_state()

    def _hf_state(self):
        import pennylane.numpy as pnp

        occ = [0] * self.n_qubits
        for i in range(min(self.n_alpha, self.n_orb)):
            occ[i] = 1
        for j in range(min(self.n_beta, self.n_orb)):
            occ[self.beta_off + j] = 1
        return pnp.array(occ, dtype=int)

    @staticmethod
    def _single_sweep_pairs(n_orb: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if n_orb <= 1:
            return pairs
        # even layer
        for p in range(0, n_orb - 1, 2):
            pairs.append((p, p + 1))
        # odd layer
        for p in range(1, n_orb - 1, 2):
            pairs.append((p, p + 1))
        return pairs

    @staticmethod
    def _mesh_pairs(n_orb: int, depth: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if n_orb <= 1 or depth <= 0:
            return pairs
        for _ in range(depth):
            # even layer
            for p in range(0, n_orb - 1, 2):
                pairs.append((p, p + 1))
            # odd layer
            for p in range(1, n_orb - 1, 2):
                pairs.append((p, p + 1))
        return pairs

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the vGG-IA-OVX (ver2) ansatz.

        Parameter order:
          [epsilon0 (optional)] + layers × {
            U_G^SA [len(sa_pairs)],
            U_pairZ [n_orb],
            U_EX^(2) [1 if enabled & n_orb>=3],
            U_J^S [n_orb-1],
            U_PEX^NN [n_orb-1],
            U_PEX^NNN [n_orb-2 if include_range2],
            U_hex(NNN XY) [n_orb-2 if include_range2],
            G2k change-of-basis [len(cb_pairs)],
            U_J^S' [n_orb-1],
            U3 local RZ [n_qubits]
          }
        """
        # HF reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        # OV-kick
        idx = 0
        eps0 = params[idx] if self.trainable_epsilon0 else self.epsilon0_default
        if self.trainable_epsilon0:
            idx += 1
        # apply on top-K virtuals per occupied for each spin
        # alpha sector
        nvirt_a = max(0, self.n_orb - self.n_alpha)
        for i in range(min(self.n_alpha, self.n_orb)):
            vmax = min(self.ov_kick_K, nvirt_a)
            for a_rel in range(vmax):
                a = self.n_alpha + a_rel
                if a < self.n_orb:
                    qml.SingleExcitation(phi=eps0, wires=[i, a])
        # beta sector
        nvirt_b = max(0, self.n_orb - self.n_beta)
        for i in range(min(self.n_beta, self.n_orb)):
            vmax = min(self.ov_kick_K, nvirt_b)
            for a_rel in range(vmax):
                a = self.n_beta + a_rel
                if a < self.n_orb:
                    qml.SingleExcitation(phi=eps0, wires=[i + self.beta_off, a + self.beta_off])

        # Non-diagonal seed: small EX on NN (shared amplitudes per pair)
        for p in range(max(0, self.n_orb - 1)):
            amp = self.seed_ex_nn[p] if p < len(self.seed_ex_nn) else 0.0
            qml.SingleExcitation(phi=amp, wires=[p, p + 1])
            qml.SingleExcitation(phi=amp, wires=[p + self.beta_off, p + 1 + self.beta_off])
        # Seed PEX on NN
        for p in range(max(0, self.n_orb - 1)):
            amp = self.seed_pex_nn[p] if p < len(self.seed_pex_nn) else 0.0
            qml.DoubleExcitation(
                phi=amp, wires=[p, p + self.beta_off, p + 1, p + 1 + self.beta_off]
            )

        # Layers
        for _layer in range(self.layers):
            # 1) U_G^SA (spin-adapted Givens via OrbitalRotation on spatial pairs)
            for (p, q) in self.sa_pairs:
                phi = params[idx]
                idx += 1
                qml.OrbitalRotation(phi=phi, wires=[p, p + self.beta_off, q, q + self.beta_off])

            # 2) U_pairZ: ZZ within spatial orbital (alpha-beta)
            for p in range(self.n_orb):
                zphi = params[idx]
                idx += 1
                qml.IsingZZ(phi=zphi, wires=[p, p + self.beta_off])

            # 3) U_EX^(2): stride-2 EX with one shared angle per layer
            if self.stride2_enabled and self.n_orb >= 3:
                beta = params[idx]
                idx += 1
                for p in range(0, self.n_orb - 2, 2):
                    qml.SingleExcitation(phi=beta, wires=[p, p + 2])
                    qml.SingleExcitation(phi=beta, wires=[p + self.beta_off, p + 2 + self.beta_off])
                for p in range(1, self.n_orb - 2, 2):
                    qml.SingleExcitation(phi=beta, wires=[p, p + 2])
                    qml.SingleExcitation(phi=beta, wires=[p + self.beta_off, p + 2 + self.beta_off])

            # 4) U_J^S (neighbor Jastrow on spatial neighbors, identical in both spins)
            for p in range(self.n_orb - 1):
                jphi = params[idx]
                idx += 1
                qml.IsingZZ(phi=jphi, wires=[p, p + 1])
                qml.IsingZZ(phi=jphi, wires=[p + self.beta_off, p + 1 + self.beta_off])

            # 5) U_PEX^NN (singlet pair exchange on NN spatial pairs)
            for p in range(self.n_orb - 1):
                kphi = params[idx]
                idx += 1
                qml.DoubleExcitation(
                    phi=kphi, wires=[p, p + self.beta_off, p + 1, p + 1 + self.beta_off]
                )

            # 6) U_PEX^NNN (range-2)
            if self.include_range2 and self.n_orb >= 3:
                for p in range(self.n_orb - 2):
                    k2 = params[idx]
                    idx += 1
                    qml.DoubleExcitation(
                        phi=k2, wires=[p, p + self.beta_off, p + 2, p + 2 + self.beta_off]
                    )

            # 7) U_hex^grp (range-2 XY-like mixing; per-pair independent)
            if self.include_range2 and self.n_orb >= 3:
                for p in range(self.n_orb - 2):
                    hphi = params[idx]
                    idx += 1
                    qml.SingleExcitation(phi=hphi, wires=[p, p + 2])
                    qml.SingleExcitation(phi=hphi, wires=[p + self.beta_off, p + 2 + self.beta_off])

            # 8) G2k change-of-basis (apply forward)
            cb_angles: List[float] = []
            for (p, q) in self.cb_pairs:
                cphi = params[idx]
                cb_angles.append(cphi)
                idx += 1
                qml.OrbitalRotation(phi=cphi, wires=[p, p + self.beta_off, q, q + self.beta_off])

            # 9) U_J^S' post-sandwich
            for p in range(self.n_orb - 1):
                j2 = params[idx]
                idx += 1
                qml.IsingZZ(phi=j2, wires=[p, p + 1])
                qml.IsingZZ(phi=j2, wires=[p + self.beta_off, p + 1 + self.beta_off])

            # 10) G2k dagger (reverse order, negative angles)
            for (p, q), cphi in zip(reversed(self.cb_pairs), reversed(cb_angles)):
                qml.OrbitalRotation(phi=-cphi, wires=[p, p + self.beta_off, q, q + self.beta_off])

            # 11) Local U3 phases (here as RZ per qubit)
            for w in range(self.n_qubits):
                lphi = params[idx]
                idx += 1
                qml.RZ(phi=lphi, wires=w)

        return None
