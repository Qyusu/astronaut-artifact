from typing import cast, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HExOVBBLR2(BaseVQEAnsatz):
    """HEx-OVB-BLR2 ansatz.

    Operator design: start/end Z phases, optional pre Heisenberg ring, occupied-virtual (OVB)
    exchanges, XY exchange layer, k-space and local Jastrow phases via basis changes, two RVB
    pair-excitation matchings, followed by L macro-layers comprising OV/OO/VV Heisenberg couplings,
    a Benes-style permutation (two SWAP layers), and per-qubit micro features. No measurements.

    All structures adapt to the qubit count and electrons obtained from the MolecularHamiltonian.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int | None): number of macro layers; default ceil(log2(n_qubits))
        include_start_z (bool): include initial per-qubit RZ phases
        include_pre_heis (bool): include a pre Heisenberg ring
        include_ovb (bool): include initial OV Heisenberg matchings
        include_exchange (bool): include XY exchange on ring
        enable_kspace_jastrow (bool): include QFT-based Jastrow block
        use_f_fft (bool): use QFT as proxy for fermionic FFT
        enable_local_jastrow (bool): include local-basis Jastrow (Hadamard basis)
        enable_rvb (bool): include two RVB matchings (even/odd)
        include_benes (bool): include two SWAP layers between macro sub-blocks
        include_micro (bool): include per-qubit RX inside each macro layer
        include_end_z (bool): include final per-qubit RZ phases
        periodic (bool): periodic boundary for ring layers
        init_hf (bool): prepare Hartree-Fock bitstring state (first n_occ qubits flipped)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        include_start_z: bool = True,
        include_pre_heis: bool = True,
        include_ovb: bool = True,
        include_exchange: bool = True,
        enable_kspace_jastrow: bool = True,
        use_f_fft: bool = True,
        enable_local_jastrow: bool = True,
        enable_rvb: bool = True,
        include_benes: bool = True,
        include_micro: bool = True,
        include_end_z: bool = True,
        periodic: bool = True,
        init_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (strictly via allowed API)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_elec_total: int = self.hamiltonian.get_electrons()
        self.n_occ: int = max(0, min(self.n_qubits, n_elec_total))
        self.n_vir: int = max(0, self.n_qubits - self.n_occ)

        # Hyperparameters
        self.include_start_z = bool(include_start_z)
        self.include_pre_heis = bool(include_pre_heis)
        self.include_ovb = bool(include_ovb)
        self.include_exchange = bool(include_exchange)
        self.enable_kspace_jastrow = bool(enable_kspace_jastrow)
        self.use_f_fft = bool(use_f_fft)
        self.enable_local_jastrow = bool(enable_local_jastrow)
        self.enable_rvb = bool(enable_rvb)
        self.include_benes = bool(include_benes)
        self.include_micro = bool(include_micro)
        self.include_end_z = bool(include_end_z)
        self.periodic = bool(periodic)
        self.init_hf = bool(init_hf)

        if L is None:
            self.L = max(1, math.ceil(math.log2(max(2, self.n_qubits))))
        else:
            self.L = max(1, int(L))

        # Precompute graph structures
        n = self.n_qubits
        ring_edges = self._ring_edges(n, periodic=self.periodic)
        even_pairs = self._matching_pairs(n, offset=0)
        odd_pairs = self._matching_pairs(n, offset=1)
        spin_pairs = self._spin_pairs(n)

        # Parameter counting
        n_params = 0

        # Start Z phases
        if self.include_start_z:
            n_params += n

        # Pre Heisenberg ring
        if self.include_pre_heis and n >= 2:
            n_params += len(ring_edges)

        # Initial OVB matchings
        if self.include_ovb and self.n_occ > 0 and self.n_vir > 0:
            n_params += min(self.n_occ, self.n_vir)

        # XY exchange ring
        if self.include_exchange and n >= 2:
            n_params += len(ring_edges)

        # k-space Jastrow (phi_k for ZZ on spin pairs, psi_k for on-site Z)
        if self.enable_kspace_jastrow and n > 0:
            n_params += len(spin_pairs)  # phi_k
            n_params += n                # psi_k

        # Local Jastrow
        if self.enable_local_jastrow and n > 0:
            n_params += len(spin_pairs)  # phi_p
            n_params += n                # psi_p

        # RVB pair exciters (two disjoint matchings)
        if self.enable_rvb and n >= 2:
            n_params += len(even_pairs)  # gamma^(1)
            n_params += len(odd_pairs)   # gamma^(2)

        # Macro layers
        m_ov = min(self.n_occ, self.n_vir)
        oo_even = self._segment_matching_pairs(start=0, length=self.n_occ, offset=0)
        oo_odd = self._segment_matching_pairs(start=0, length=self.n_occ, offset=1)
        vv_even = self._segment_matching_pairs(start=self.n_occ, length=self.n_vir, offset=0)
        vv_odd = self._segment_matching_pairs(start=self.n_occ, length=self.n_vir, offset=1)
        per_layer = m_ov + len(oo_even) + len(oo_odd) + len(vv_even) + len(vv_odd)
        if self.include_micro:
            per_layer += n
        n_params += self.L * per_layer

        # End Z phases
        if self.include_end_z:
            n_params += n

        self.n_params = int(n_params)

    # ===================== helpers =====================
    def _ring_edges(self, n: int, periodic: bool = True) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        edges = [(i, i + 1) for i in range(n - 1)]
        if periodic:
            edges.append((n - 1, 0))
        return edges

    def _matching_pairs(self, n: int, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(offset, n - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _segment_matching_pairs(self, start: int, length: int, offset: int) -> List[Tuple[int, int]]:
        if length < 2:
            return []
        abs_offset = start + offset
        pairs: List[Tuple[int, int]] = []
        end = start + length
        for i in range(abs_offset, end - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _spin_pairs(self, n: int) -> List[Tuple[int, int]]:
        # (2k, 2k+1) as (alpha, beta) proxy
        return [(2 * k, 2 * k + 1) for k in range(n // 2)]

    # ===================== primitive blocks =====================
    def _heisenberg(self, theta: float, i: int, j: int) -> None:
        # Realizes exp(-i theta/2 (XX+YY+ZZ)) by commuting factors
        qml.IsingXX(phi=theta, wires=(i, j))
        qml.IsingYY(phi=theta, wires=(i, j))
        qml.IsingZZ(phi=theta, wires=(i, j))

    def _xy_exchange(self, theta: float, i: int, j: int) -> None:
        # exp(-i theta/2 (XX+YY))
        qml.IsingXX(phi=theta, wires=(i, j))
        qml.IsingYY(phi=theta, wires=(i, j))

    def _rvb_pair_exciter(self, gamma: float, i: int, j: int) -> None:
        # Implement PE via XY mixing
        qml.IsingXX(phi=gamma, wires=(i, j))
        qml.IsingYY(phi=gamma, wires=(i, j))

    # ===================== circuit =====================
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the HEx-OVB-BLR2 circuit with a flat parameter vector.

        Args:
            params (qml.numpy.ndarray): parameters of shape (n_params,)
        """
        n = self.n_qubits
        idx = 0

        # HF initialization (|1> on occupied wires)
        if self.init_hf:
            for w in range(self.n_occ):
                qml.PauliX(wires=w)

        # Start Z phases
        if self.include_start_z:
            for w in range(n):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

        # Pre Heisenberg ring
        if self.include_pre_heis and n >= 2:
            for (i, j) in self._ring_edges(n, periodic=self.periodic):
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1

        # Initial OVB couplings
        if self.include_ovb and self.n_occ > 0 and self.n_vir > 0:
            m = min(self.n_occ, self.n_vir)
            for k in range(m):
                i = k  # occupied index
                j = self.n_occ + k  # virtual index
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1

        # Exchange XY ring
        if self.include_exchange and n >= 2:
            for (i, j) in self._ring_edges(n, periodic=self.periodic):
                self._xy_exchange(theta=params[idx], i=i, j=j)
                idx += 1

        # k-space Jastrow via QFT basis
        if self.enable_kspace_jastrow and n > 0:
            if self.use_f_fft:
                qml.QFT(wires=list(range(n)))
            for (i, j) in self._spin_pairs(n):
                qml.IsingZZ(phi=2.0 * params[idx], wires=(i, j))
                idx += 1
            for w in range(n):
                qml.RZ(phi=2.0 * params[idx], wires=w)
                idx += 1
            if self.use_f_fft:
                qml.adjoint(qml.QFT)(wires=list(range(n)))

        # Local Jastrow via Hadamard basis
        if self.enable_local_jastrow and n > 0:
            for w in range(n):
                qml.Hadamard(wires=w)
            for (i, j) in self._spin_pairs(n):
                qml.IsingZZ(phi=2.0 * params[idx], wires=(i, j))
                idx += 1
            for w in range(n):
                qml.RZ(phi=2.0 * params[idx], wires=w)
                idx += 1
            for w in range(n):
                qml.Hadamard(wires=w)

        # RVB pair exciters (even then odd matching)
        if self.enable_rvb and n >= 2:
            for (i, j) in self._matching_pairs(n, offset=0):
                self._rvb_pair_exciter(gamma=params[idx], i=i, j=j)
                idx += 1
            for (i, j) in self._matching_pairs(n, offset=1):
                self._rvb_pair_exciter(gamma=params[idx], i=i, j=j)
                idx += 1

        # Macro layers
        for _ in range(self.L):
            # OV couplings (occupied-virtual)
            m = min(self.n_occ, self.n_vir)
            for k in range(m):
                i = k
                j = self.n_occ + k
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1

            # OO couplings within occupied segment (even then odd)
            for (i, j) in self._segment_matching_pairs(start=0, length=self.n_occ, offset=0):
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1
            for (i, j) in self._segment_matching_pairs(start=0, length=self.n_occ, offset=1):
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1

            # VV couplings within virtual segment (even then odd)
            for (i, j) in self._segment_matching_pairs(start=self.n_occ, length=self.n_vir, offset=0):
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1
            for (i, j) in self._segment_matching_pairs(start=self.n_occ, length=self.n_vir, offset=1):
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1

            # Benes-style permutation (two SWAP layers)
            if self.include_benes and n >= 2:
                for (i, j) in self._matching_pairs(n, offset=0):
                    qml.SWAP(wires=(i, j))
                for (i, j) in self._matching_pairs(n, offset=1):
                    qml.SWAP(wires=(i, j))

            # Micro features (per-qubit RX)
            if self.include_micro:
                for w in range(n):
                    qml.RX(phi=params[idx], wires=w)
                    idx += 1

        # End Z phases
        if self.include_end_z:
            for w in range(n):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

        return
