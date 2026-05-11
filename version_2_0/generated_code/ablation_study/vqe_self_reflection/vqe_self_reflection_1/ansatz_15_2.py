from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class PCXYLockBGseedOV(BaseVQEAnsatz):
    """PC‑XYLock‑BGseed+OV | Global Nonlocal → Palindromic EX–J + SPB↔EX, MGJ, Global Pair‑Z (Parameter‑Compressed) — Refined v2

    Single-pass, parameter-compressed, hardware-efficient VQE ansatz.
      - HF reference preparation
      - BG seed (spin-adapted orbital rotations) and OV seed (single excitations)
      - Per-layer palindromic block with shared angles:
        U_glob · H(+Θ/2) · [EX–J echo] · [SPB↔EX echo] · MGJ · PairZ · H(−Θ/2)

    Implementation is independent of the number of qubits and device-agnostic.

    Args:
        device: device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods)
        depth: number of palindromic layers; default heuristic if None
        global_pattern: 'expander' or 'butterfly' pairing pattern for U_glob
        two_global_angles: use two shared angles across global rounds per layer
        z_groups: number of local Z parameter groups per layer (split groups)
        use_orbital_rotation_seed: include BG seed orbital rotations
        spin_interleaved: assume wires ordered (pα,pβ, (p+1)α,(p+1)β, ...)
        ov_per_occ: OV seed cap per occupied spin orbital (preselection proxy)
        include_spb: include SPB ring echo (skip automatically for two-electron)
        use_mgj_zz: include modified global Jastrow ZZ per layer
        include_pair_z: include global on-site pair Z per spatial orbital
        use_qubit_excitations: implement EX/SPB using PauliRot(XX/YY) instead of FermionicSWAP
        k_gem: cap on BG seed neighbor pairs; None → min(ceil(0.1*N_orb), 6)
        adapt_screening: enable simple offline preselection safeguards (caps/two-e safeguard)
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
        include_spb: bool = True,
        use_mgj_zz: bool = True,
        include_pair_z: bool = True,
        use_qubit_excitations: bool = False,
        k_gem: Optional[int] = None,
        adapt_screening: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.global_pattern: str = global_pattern if global_pattern in ("expander", "butterfly") else "expander"
        self.two_global_angles: bool = bool(two_global_angles)
        self.z_groups: int = max(1, int(z_groups))
        self.use_orbital_rotation_seed: bool = bool(use_orbital_rotation_seed)
        self.spin_interleaved: bool = bool(spin_interleaved)
        self.ov_per_occ: int = max(0, int(ov_per_occ))
        self.include_spb: bool = bool(include_spb)
        self.use_mgj_zz: bool = bool(use_mgj_zz)
        self.include_pair_z: bool = bool(include_pair_z)
        self.use_qubit_excitations: bool = bool(use_qubit_excitations)
        self.adapt_screening: bool = bool(adapt_screening)

        # Active-electron/spin-orbital fallbacks
        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        ns_act = self.hamiltonian.get_active_spin_orbitals()
        if ns_act <= 0:
            ns_act = self.hamiltonian.get_spin_orbitals()
        self.n_electrons: int = int(max(0, min(ne_act, self.n_qubits)))
        self.n_spin_orbitals: int = int(max(0, min(ns_act, self.n_qubits)))

        # Default depth heuristic: shallow but expressive; clamp to 3
        if depth is None:
            depth = min(3, max(1, int(math.ceil(self.n_qubits / 8))))
        self.depth: int = int(depth)

        # HF reference occupation (first n_electrons filled)
        self.hf_state = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        if self.n_electrons > 0:
            self.hf_state[: self.n_electrons] = 1

        # Two-electron safeguard for SPB
        if self.adapt_screening and self.n_electrons <= 2:
            self.include_spb = False

        # BG seed: spin-adapted orbital rotations between neighboring spatial orbitals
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

        # OV seed: select short-range occupied→virtual pairs with minimal parity chain
        self.ov_seed_paths: List[List[int]] = []
        n_occ = self.n_electrons
        n_virt = max(0, self.n_qubits - n_occ)
        if self.ov_per_occ > 0 and n_occ > 0 and n_virt > 0:
            # Preselection cap (offline screening proxy): limit K_OV for large systems
            k_cap = max(1, n_occ // 6) if self.adapt_screening else self.ov_per_occ
            k_use = min(self.ov_per_occ, k_cap)
            used = set()
            for i in range(n_occ):
                for j in range(min(k_use, n_virt)):
                    a = n_occ + ((i + j) % n_virt)
                    if a == i:
                        continue
                    key = (min(i, a), max(i, a))
                    if key in used:
                        continue
                    used.add(key)
                    path = list(range(key[0], key[1] + 1))
                    self.ov_seed_paths.append(path)

        # Ring pairings for local motifs (even/odd tiling)
        self.ring_even_pairs: List[Tuple[int, int]] = []
        self.ring_odd_pairs: List[Tuple[int, int]] = []
        if self.n_qubits >= 2:
            for i in range(0, self.n_qubits - 1, 2):
                self.ring_even_pairs.append((i, i + 1))
            for i in range(1, self.n_qubits, 2):
                self.ring_odd_pairs.append((i, (i + 1) % self.n_qubits))

        # Global nonlocal pairing rounds
        self.global_rounds: List[List[Tuple[int, int]]] = []
        if self.n_qubits >= 2:
            if self.global_pattern == "butterfly":
                def is_pow2(x: int) -> bool:
                    return (x & (x - 1) == 0) and x > 0
                if is_pow2(self.n_qubits):
                    max_r = min(2, int(math.log2(self.n_qubits)))
                    for r in range(max_r):
                        s = set()
                        for i in range(self.n_qubits):
                            j = i ^ (1 << r)
                            if i < j:
                                s.add((i, j))
                        self.global_rounds.append(sorted(s))
                else:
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

        # Pair-Z pairs (on-site α-β if interleaved; else nearest even pairing)
        self.pairZ_pairs: List[Tuple[int, int]] = []
        if self.n_qubits >= 2 and self.include_pair_z:
            for k in range(0, self.n_qubits - 1, 2):
                self.pairZ_pairs.append((k, k + 1))

        # Parameter count
        n_seed_bg = len(self.orb_rot_pairs)
        n_seed_ov = len(self.ov_seed_paths)
        if len(self.global_rounds) == 0:
            n_glob = 0
        elif self.two_global_angles and len(self.global_rounds) > 1:
            n_glob = 2
        else:
            n_glob = 1
        n_H = self.z_groups if self.n_qubits > 0 else 0
        n_exj = 2 if self.n_qubits > 1 else 0  # Theta (EX), chi (J)
        n_spb = 1 if (self.include_spb and self.n_qubits > 1) else 0
        n_mgj = 1 if (self.use_mgj_zz and self.n_qubits > 1) else 0
        n_pairz = 1 if (self.include_pair_z and self.n_qubits > 1) else 0

        self.n_params = n_seed_bg + n_seed_ov + self.depth * (n_glob + n_H + n_exj + n_spb + n_mgj + n_pairz)

    def _pairs_with_stride(self, n: int, stride: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if n <= 1 or stride <= 0:
            return pairs
        seen = set()
        for i in range(n):
            j = (i + stride) % n
            a, b = (i, j) if i < j else (j, i)
            if a == b:
                continue
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _apply_xy(self, theta: float, i: int, j: int) -> None:
        # EX implementation: FermionicSWAP or QEB-style PauliRot XX+YY factorization
        if not self.use_qubit_excitations:
            qml.FermionicSWAP(phi=theta, wires=[i, j])
        else:
            qml.PauliRot(theta=theta, pauli_word='XX', wires=[i, j])
            qml.PauliRot(theta=theta, pauli_word='YY', wires=[i, j])

    def _ex_shared(self, theta: float) -> None:
        # Shared EX across both even and odd rings
        for (i, j) in self.ring_even_pairs:
            self._apply_xy(theta, i, j)
        for (i, j) in self.ring_odd_pairs:
            self._apply_xy(theta, i, j)

    def _jastrow_even(self, chi: float) -> None:
        for (i, j) in self.ring_even_pairs:
            qml.IsingZZ(phi=chi, wires=[i, j])

    def _spb_ring(self, lam: float) -> None:
        # SPB echo motif on odd ring pairs
        for (i, j) in self.ring_odd_pairs:
            self._apply_xy(lam, i, j)

    def _mgj_odd(self, gamma: float) -> None:
        for (i, j) in self.ring_odd_pairs:
            qml.IsingZZ(phi=gamma, wires=[i, j])

    def _pairZ(self, xi: float) -> None:
        for (i, j) in self.pairZ_pairs:
            qml.IsingZZ(phi=xi, wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the parameter-compressed palindromic ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,)
        """
        # Hartree–Fock reference
        if self.n_qubits > 0:
            qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        p = 0

        # BG seed
        for (a_up, a_dn, b_up, b_dn) in self.orb_rot_pairs:
            qml.OrbitalRotation(phi=params[p], wires=[a_up, a_dn, b_up, b_dn])
            p += 1

        # OV seed
        for path in self.ov_seed_paths:
            qml.FermionicSingleExcitation(weight=params[p], wires=path)
            p += 1

        # Layered palindromic blocks
        for _ in range(self.depth):
            # Global nonlocal unitary with shared angle(s)
            if len(self.global_rounds) > 0 and self.n_qubits > 1:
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
                        self._apply_xy(angle, i, j)

            # H(+Θ/2): Z locals in groups
            h_angles: List[float] = []
            if self.n_qubits > 0:
                for g in range(self.z_groups):
                    a = params[p]
                    p += 1
                    h_angles.append(a)
                    half = 0.5 * a
                    for w in range(self.n_qubits):
                        if (w % self.z_groups) == g:
                            qml.RZ(phi=half, wires=w)

            # EX–J palindrome (parameter-compressed)
            if self.n_qubits > 1:
                theta_ex = params[p]
                chi_j = params[p + 1]
                p += 2
                # EX(Θ/2)
                self._ex_shared(0.5 * theta_ex)
                # J(χ/2)
                self._jastrow_even(0.5 * chi_j)
                # EX(−Θ)
                self._ex_shared(-theta_ex)
                # J(χ/2)
                self._jastrow_even(0.5 * chi_j)
                # EX(Θ/2)
                self._ex_shared(0.5 * theta_ex)

                # SPB ↔ EX echo
                if self.include_spb:
                    lam = params[p]
                    p += 1
                    self._spb_ring(0.5 * lam)
                    self._ex_shared(0.5 * theta_ex)
                    self._spb_ring(-lam)
                    self._ex_shared(0.5 * theta_ex)
                    self._spb_ring(0.5 * lam)

                # MGJ (odd ring)
                if self.use_mgj_zz:
                    gamma = params[p]
                    p += 1
                    self._mgj_odd(gamma)

                # Global Pair-Z (on-site α-β)
                if self.include_pair_z and len(self.pairZ_pairs) > 0:
                    xi = params[p]
                    p += 1
                    self._pairZ(xi)

            # H(−Θ/2): mirror locals
            if self.n_qubits > 0 and h_angles:
                for g in range(self.z_groups):
                    half_neg = -0.5 * h_angles[g]
                    for w in range(self.n_qubits):
                        if (w % self.z_groups) == g:
                            qml.RZ(phi=half_neg, wires=w)
