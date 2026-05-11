from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class XYLockBGseedOVSeed(BaseVQEAnsatz):
    """XYLock-BGseed+OV-Seed | Global Nonlocal → Palindromic H/F with MGJ and Split Pair-Z

    Hardware-efficient, particle-number-preserving ansatz with:
      - HF reference
      - BG seed via spin-adapted orbital rotations (interleaved spin assumption)
      - OV seed via Jordan–Wigner single excitations
      - Palindromic blocks per layer: [Global nonlocal] · H(+Θ/2) · F(+Θ) · H(−Θ/2)
        with two-ring XY (via FermionicSWAP) and ZZ-Jastrow (MGJ) couplings

    Hyperparameters are set to robust defaults and the construction is device-agnostic.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods)
        depth: number of palindromic blocks (layers). If None, set heuristically.
        global_pattern: 'expander' or 'butterfly' for U_NL^{glob} pairing selection.
        two_global_angles: if True, two shared angles per layer for global rounds; else one.
        z_groups: number of Z-parameter groups per layer (split-pair Z locals).
        use_orbital_rotation_seed: enable BG seed using spin-adapted orbital rotations.
        spin_interleaved: assume interleaved spin-orbital ordering (pα,pβ) for BG seed.
        ov_per_occ: number of OV single-excitation seeds per occupied spin-orbital (cap by available virtuals).
        use_mgj_zz: include ZZ Jastrow per layer.
        include_global: include U_NL^{glob} per layer.
        k_gem: cap on number of BG orbital-rotation seed pairs; if None, set to min(ceil(0.1*N_orb),6).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: Optional[int] = None,
        global_pattern: str = "expander",
        two_global_angles: bool = True,
        z_groups: int = 2,
        use_orbital_rotation_seed: bool = True,
        spin_interleaved: bool = True,
        ov_per_occ: int = 1,
        use_mgj_zz: bool = True,
        include_global: bool = True,
        k_gem: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Store hyperparameters
        self.global_pattern: str = global_pattern if global_pattern in ("expander", "butterfly") else "expander"
        self.two_global_angles: bool = bool(two_global_angles)
        self.z_groups: int = max(1, int(z_groups))
        self.use_orbital_rotation_seed: bool = bool(use_orbital_rotation_seed)
        self.spin_interleaved: bool = bool(spin_interleaved)
        self.ov_per_occ: int = max(0, int(ov_per_occ))
        self.use_mgj_zz: bool = bool(use_mgj_zz)
        self.include_global: bool = bool(include_global)

        # Electrons and spin orbitals (active-aware fallbacks)
        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        ns_act = self.hamiltonian.get_active_spin_orbitals()
        if ns_act <= 0:
            ns_act = self.hamiltonian.get_spin_orbitals()
        # Clamp to device Hamiltonian qubits just in case
        self.n_electrons: int = int(max(0, min(ne_act, self.n_qubits)))
        self.n_spin_orbitals: int = int(max(0, min(ns_act, self.n_qubits)))

        # Default depth heuristic (training/benchmark aware but simple):
        if depth is None:
            # Mild scaling with system size, clamped by 6
            depth = min(6, max(1, int(math.ceil(self.n_qubits / 6)) ))
        self.depth: int = int(depth)

        # HF reference state (first n_electrons spin orbitals occupied)
        self.hf_state = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        if self.n_electrons > 0:
            self.hf_state[: self.n_electrons] = 1

        # Seed: BG via orbital rotations between adjacent spatial orbitals (interleaved spins)
        self.orb_rot_pairs: List[Tuple[int, int, int, int]] = []
        if self.use_orbital_rotation_seed and self.spin_interleaved and self.n_qubits >= 4:
            n_spatial = self.n_spin_orbitals // 2
            if n_spatial >= 2:
                if k_gem is None:
                    k_gem_eff = min(max(1, int(math.ceil(0.1 * n_spatial))), 6)
                else:
                    k_gem_eff = max(1, int(k_gem))
                max_pairs = min(n_spatial - 1, k_gem_eff)
                for s in range(max_pairs):
                    a_up = 2 * s
                    a_dn = 2 * s + 1
                    b_up = 2 * (s + 1)
                    b_dn = 2 * (s + 1) + 1
                    if max(a_up, a_dn, b_up, b_dn) < self.n_qubits:
                        self.orb_rot_pairs.append((a_up, a_dn, b_up, b_dn))

        # Seed: OV single excitations from occupied -> virtual (simple automatic selection)
        self.ov_seed_pairs: List[List[int]] = []
        n_occ = self.n_electrons
        n_virt = max(0, self.n_qubits - n_occ)
        if self.ov_per_occ > 0 and n_occ > 0 and n_virt > 0:
            used: set = set()
            for i in range(n_occ):
                for j in range(min(self.ov_per_occ, n_virt)):
                    a = n_occ + ((i + j) % n_virt)
                    if a == i:
                        continue
                    key = (min(i, a), max(i, a))
                    if key in used:
                        continue
                    used.add(key)
                    # JW parity chain wires between i and a
                    wire_path = list(range(key[0], key[1] + 1))
                    self.ov_seed_pairs.append(wire_path)

        # Precompute nearest-neighbor ring pairings for XY/ZZ layers
        self.ring_even_pairs: List[Tuple[int, int]] = []  # (0,1),(2,3),...
        self.ring_odd_pairs: List[Tuple[int, int]] = []   # (1,2),(3,4),... and closure if even N
        if self.n_qubits >= 2:
            for i in range(0, self.n_qubits - 1, 2):
                self.ring_even_pairs.append((i, i + 1))
            for i in range(1, self.n_qubits, 2):
                self.ring_odd_pairs.append((i, (i + 1) % self.n_qubits))

        # Global nonlocal rounds (at most two rounds for compactness)
        self.global_rounds: List[List[Tuple[int, int]]] = []
        if self.include_global and self.n_qubits >= 2:
            if self.global_pattern == "butterfly":
                # Butterfly only well-defined for power-of-two; else fallback
                def is_pow2(x: int) -> bool:
                    return (x & (x - 1) == 0) and x > 0
                if is_pow2(self.n_qubits):
                    max_rounds = min(2, int(math.log2(self.n_qubits)))
                    for r in range(max_rounds):
                        pairs_set = set()
                        for i in range(self.n_qubits):
                            j = i ^ (1 << r)
                            if i < j:
                                pairs_set.add((i, j))
                        self.global_rounds.append(sorted(pairs_set))
                else:
                    # Fallback to expander (single stride)
                    stride = max(1, self.n_qubits // 2)
                    pairs = self._pairs_with_stride(self.n_qubits, stride)
                    if pairs:
                        self.global_rounds.append(pairs)
            else:  # expander
                strides = []
                s1 = self.n_qubits // 2
                if s1 >= 1:
                    strides.append(s1)
                s2 = self.n_qubits // 4
                if s2 >= 1 and s2 != s1:
                    strides.append(s2)
                for s in strides[:2]:
                    pairs = self._pairs_with_stride(self.n_qubits, s)
                    if pairs:
                        self.global_rounds.append(pairs)

        # Count parameters
        n_seed_bg = len(self.orb_rot_pairs)
        n_seed_ov = len(self.ov_seed_pairs)
        if len(self.global_rounds) == 0:
            n_glob = 0
        elif self.two_global_angles and len(self.global_rounds) > 1:
            n_glob = 2
        else:
            n_glob = 1
        n_H = self.z_groups if self.n_qubits > 0 else 0
        n_F = 2 if self.n_qubits > 1 else 0
        n_mgj = 1 if (self.use_mgj_zz and self.n_qubits > 1) else 0

        self.n_params = n_seed_bg + n_seed_ov + self.depth * (n_glob + n_H + n_F + n_mgj)

    def _pairs_with_stride(self, n: int, stride: int) -> List[Tuple[int, int]]:
        pairs = []
        seen = set()
        if n <= 1 or stride <= 0:
            return pairs
        for i in range(n):
            j = (i + stride) % n
            a, b = (i, j) if i < j else (j, i)
            if a == b:
                continue
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the XYLock-BGseed+OV-Seed palindromic ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters with shape (n_params,).
                Note: do not reassign or modify 'params' itself.
        """
        # Prepare HF reference
        if self.n_qubits > 0:
            qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        p = 0  # running index into params

        # Seed: BG orbital rotations (spin-adapted)
        for (a_up, a_dn, b_up, b_dn) in self.orb_rot_pairs:
            qml.OrbitalRotation(phi=params[p], wires=[a_up, a_dn, b_up, b_dn])
            p += 1

        # Seed: OV single excitations (JW path)
        for wires_path in self.ov_seed_pairs:
            qml.FermionicSingleExcitation(weight=params[p], wires=wires_path)
            p += 1

        # Layered palindromic blocks
        for _ in range(self.depth):
            # Global nonlocal unitary (shared angles)
            if len(self.global_rounds) > 0:
                if self.two_global_angles and len(self.global_rounds) > 1:
                    g1 = params[p]
                    g2 = params[p + 1]
                    p += 2
                else:
                    g1 = params[p]
                    g2 = g1
                    p += 1
                for ridx, pairs in enumerate(self.global_rounds):
                    angle = g1 if (ridx % 2 == 0) else g2
                    for (i, j) in pairs:
                        qml.FermionicSWAP(phi=angle, wires=[i, j])

            # H(+Theta/2): split-pair Z locals with grouped parameters
            h_angles: List[float] = []
            if self.n_qubits > 0:
                for g in range(self.z_groups):
                    a = params[p]
                    p += 1
                    h_angles.append(a)
                    half = a * 0.5
                    for w in range(self.n_qubits):
                        if (w % self.z_groups) == g:
                            qml.RZ(phi=half, wires=w)

            # F(+Theta): XY two-ring entanglers (even/odd)
            if self.n_qubits > 1:
                theta_even = params[p]
                p += 1
                for (i, j) in self.ring_even_pairs:
                    qml.FermionicSWAP(phi=theta_even, wires=[i, j])
                theta_odd = params[p]
                p += 1
                for (i, j) in self.ring_odd_pairs:
                    qml.FermionicSWAP(phi=theta_odd, wires=[i, j])

                # MGJ: ZZ Jastrow on even pairs (lightweight)
                if self.use_mgj_zz:
                    gamma = params[p]
                    p += 1
                    for (i, j) in self.ring_even_pairs:
                        qml.IsingZZ(phi=gamma, wires=[i, j])

            # H(-Theta/2): close palindrome
            if self.n_qubits > 0 and h_angles:
                for g in range(self.z_groups):
                    half_neg = -0.5 * h_angles[g]
                    for w in range(self.n_qubits):
                        if (w % self.z_groups) == g:
                            qml.RZ(phi=half_neg, wires=w)
