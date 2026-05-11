from typing import List, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as np

# Try to access an excitations generator compatible with PL 0.39.0 (pennylane-qchem plugin or legacy location)
try:  # pragma: no cover - optional dependency
    from pennylane_qchem import excitations as qchem_excitations  # type: ignore
except Exception:  # pragma: no cover - optional dependency not available
    try:
        from pennylane.qchem import excitations as qchem_excitations  # type: ignore
    except Exception:  # pragma: no cover
        qchem_excitations = None  # type: ignore


class ONBSU2RobustV2(BaseVQEAnsatz):
    """ONB-SU2-Robust v2 ansatz.

    Layered, particle-number and spin-z conserving ansatz with:
      - HF reference state
      - XY scaffold (ring of SingleExcitation in each spin sector)
      - Compiled ONB-XY block (selected Singles)
      - On-site SU(2)-symmetric phase and diagonal Jastrow (alpha-beta on each spatial orbital)
      - Exchange (selected Doubles) and pair-logical transport (alpha/beta pair Doubles)
      - Second scaffold and compiled XY block

    The construction adapts to the number of wires and electrons.

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian
        n_layers: number of repeated layers (L)
        r_xy: number of selected single excitations per layer (compiled ONB-XY)
        r_ex: number of selected double excitations per layer (exchange block)
        r_pair: number of selected pair (alpha/beta) double excitations per layer
        include_scaffolds: include XY scaffolds (ring per spin sector)
        include_on_site_phase: include on-site SU(2)-symmetric RZ phases per spatial orbital
        include_jastrow_diag: include on-site diagonal Jastrow (IsingZZ) per spatial orbital
        selection_seed: tie-breaker randomness for selection when distances tie
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        r_xy: int = 8,
        r_ex: int = 4,
        r_pair: int = 4,
        include_scaffolds: bool = True,
        include_on_site_phase: bool = True,
        include_jastrow_diag: bool = True,
        selection_seed: int | None = 13,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes from Hamiltonian (strictly via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # active electrons preferred if available
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(nelec, self.n_qubits))

        # adopt spin-orbital count equal to qubit count for mapped systems
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = self.n_spin_orbitals // 2

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.include_scaffolds: bool = bool(include_scaffolds)
        self.include_on_site_phase: bool = bool(include_on_site_phase)
        self.include_jastrow_diag: bool = bool(include_jastrow_diag)

        # Build HF reference bitstring (alpha-first ordering assumption)
        self.hf_state: np.ndarray = np.zeros(self.n_qubits, dtype=int)
        self.hf_state[: self.n_electrons] = 1

        # Spin sector partition (alpha first, beta second)
        self.alpha_size: int = self.n_spin_orbitals // 2
        self.beta_size: int = self.n_spin_orbitals - self.alpha_size
        self.alpha_wires: List[int] = list(range(self.alpha_size))
        self.beta_wires: List[int] = list(range(self.alpha_size, self.alpha_size + self.beta_size))

        # XY ring scaffold pairs per sector (nearest-neighbor ring)
        self.alpha_ring_pairs: List[Tuple[int, int]] = []
        self.beta_ring_pairs: List[Tuple[int, int]] = []
        if self.include_scaffolds:
            if self.alpha_size >= 2:
                self.alpha_ring_pairs = [
                    (self.alpha_wires[k], self.alpha_wires[(k + 1) % self.alpha_size])
                    for k in range(self.alpha_size)
                ]
            if self.beta_size >= 2:
                self.beta_ring_pairs = [
                    (self.beta_wires[k], self.beta_wires[(k + 1) % self.beta_size])
                    for k in range(self.beta_size)
                ]

        # Select Singles and Doubles using qchem_excitations when available
        singles_all: List[Sequence[int]] = []
        doubles_all: List[Sequence[int]] = []
        try:
            if qchem_excitations is None:
                raise RuntimeError("pennylane-qchem excitations not available")
            singles_all, doubles_all = qchem_excitations(
                self.n_electrons, self.n_spin_orbitals
            )  # type: ignore[misc]
        except Exception:
            # Fallback: generate spin-conserving excitations under alpha-first ordering
            occ = list(range(self.n_electrons))
            virt = list(range(self.n_electrons, self.n_spin_orbitals))
            # Singles
            for i in occ:
                for a in virt:
                    # alpha sector
                    if (i < self.alpha_size and a < self.alpha_size) or (
                        i >= self.alpha_size and a >= self.alpha_size
                    ):
                        singles_all.append([i, a])
            # Doubles (spin-conserving pairs)
            for i in occ:
                for j in occ:
                    if j <= i:
                        continue
                    for a in virt:
                        for b in virt:
                            if b <= a:
                                continue
                            # ensure same-spin pairing per excitation
                            spins_ok = ((i < self.alpha_size) == (a < self.alpha_size)) and (
                                (j < self.alpha_size) == (b < self.alpha_size)
                            )
                            if spins_ok:
                                doubles_all.append([i, j, a, b])

        # Rank-limited selections with distance heuristic
        rng = np.random.default_rng(selection_seed)

        def _single_key(ex: Sequence[int]) -> tuple:
            i, a = int(ex[0]), int(ex[1])
            return (abs(a - i), i % 2, a % 2, rng.random())

        def _double_key(ex: Sequence[int]) -> tuple:
            i, j, a, b = map(int, ex)
            return (abs(a - i) + abs(b - j), (j - i), (b - a), rng.random())

        singles_sorted = sorted(singles_all, key=_single_key)
        doubles_sorted = sorted(doubles_all, key=_double_key)

        # Effective ranks per layer
        self.r_xy_eff: int = int(min(max(0, r_xy), len(singles_sorted)))
        self.r_ex_eff: int = int(min(max(0, r_ex), len(doubles_sorted)))

        self.singles_sel: List[Sequence[int]] = singles_sorted[: self.r_xy_eff]
        self.doubles_sel: List[Sequence[int]] = doubles_sorted[: self.r_ex_eff]

        # Pair-logical transport doubles: (alpha_i, beta_i) -> (alpha_a, beta_a)
        pair_cands: List[Tuple[int, int, int, int]] = []
        n_occ_spatial = min(self.n_electrons // 2, self.n_spatial_orbitals)
        for s in range(n_occ_spatial):
            i_a = s  # alpha
            i_b = s + self.n_spatial_orbitals  # beta
            for a in range(self.n_spatial_orbitals):
                if a <= n_occ_spatial - 1:
                    continue
                a_a = a
                a_b = a + self.n_spatial_orbitals
                pair_cands.append((i_a, i_b, a_a, a_b))
        pair_cands_sorted = sorted(pair_cands, key=lambda t: (abs((t[2] - t[0]) // 2), t[0], t[2]))
        self.r_pair_eff: int = int(min(max(0, r_pair), len(pair_cands_sorted)))
        self.pair_doubles_sel: List[Tuple[int, int, int, int]] = pair_cands_sorted[: self.r_pair_eff]

        # Parameter count per layer
        p_scaf = (len(self.alpha_ring_pairs) + len(self.beta_ring_pairs)) if self.include_scaffolds else 0
        p_xy = len(self.singles_sel)
        p_phase = self.n_spatial_orbitals if self.include_on_site_phase else 0
        p_zz = self.n_spatial_orbitals if self.include_jastrow_diag else 0
        p_ex = len(self.doubles_sel)
        p_pair = len(self.pair_doubles_sel)
        params_per_layer = (p_scaf + p_xy + p_phase + p_zz + p_ex + p_pair + p_scaf + p_xy)

        self.n_params: int = self.n_layers * params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ONB-SU2-Robust v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        n = self.n_qubits
        if n == 0:
            return

        # Initialize HF state
        qml.BasisState(state=self.hf_state, wires=range(n))

        # Helper indices
        m_spatial = self.n_spatial_orbitals
        idx = 0

        for _ in range(self.n_layers):
            # Scaffold 1: ring of SingleExcitation in each spin sector
            if self.include_scaffolds:
                for i, j in self.alpha_ring_pairs:
                    qml.SingleExcitation(phi=params[idx], wires=[i, j])
                    idx += 1
                for i, j in self.beta_ring_pairs:
                    qml.SingleExcitation(phi=params[idx], wires=[i, j])
                    idx += 1

            # Compiled ONB-XY block (selected Singles)
            for (i, a) in self.singles_sel:
                qml.SingleExcitation(phi=params[idx], wires=[int(i), int(a)])
                idx += 1

            # On-site SU(2)-symmetric phases and Jastrow (alpha-beta per spatial orbital)
            for s in range(m_spatial):
                if self.include_on_site_phase:
                    qw_a = s
                    qw_b = s + m_spatial
                    qml.RZ(phi=params[idx], wires=qw_a)
                    qml.RZ(phi=params[idx], wires=qw_b)
                    idx += 1
                if self.include_jastrow_diag:
                    qw_a = s
                    qw_b = s + m_spatial
                    qml.IsingZZ(phi=params[idx], wires=[qw_a, qw_b])
                    idx += 1

            # Exchange block (selected Doubles)
            for (i, j, a, b) in self.doubles_sel:
                qml.DoubleExcitation(phi=params[idx], wires=[int(i), int(j), int(a), int(b)])
                idx += 1

            # Pair-logical transport block
            for (i_a, i_b, a_a, a_b) in self.pair_doubles_sel:
                qml.DoubleExcitation(phi=params[idx], wires=[i_a, i_b, a_a, a_b])
                idx += 1

            # Scaffold 2
            if self.include_scaffolds:
                for i, j in self.alpha_ring_pairs:
                    qml.SingleExcitation(phi=params[idx], wires=[i, j])
                    idx += 1
                for i, j in self.beta_ring_pairs:
                    qml.SingleExcitation(phi=params[idx], wires=[i, j])
                    idx += 1

            # Second compiled XY
            for (i, a) in self.singles_sel:
                qml.SingleExcitation(phi=params[idx], wires=[int(i), int(a)])
                idx += 1

        # End of circuit
        return
