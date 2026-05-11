from typing import cast, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HExOVBRVBMFPlus(BaseVQEAnsatz):
    """HEx-OVB-RVB-MF+ ansatz.

    A hardware-efficient chemistry ansatz implementing OV-butterfly matchings,
    RVB-style pair exciters, k-space and local Jastrow phases, and Heisenberg exchange layers.
    The construction adapts automatically to the number of qubits and electrons from the
    provided MolecularHamiltonian. No measurements are performed here.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int | None): number of macro layers; if None, sets L = ceil(log2(n_qubits))
        include_start_z (bool): include initial per-qubit Z phases
        include_pre_heis (bool): include a ring of Heisenberg couplings before OV/RVB
        include_ovb (bool): include occupied-virtual Heisenberg matchings
        include_exchange (bool): include exchange XY-mixing on a ring
        include_butterfly (bool): include OV butterfly stages (log rounds)
        enable_kspace_jastrow (bool): include k-space Jastrow block with (optional) QFT basis
        use_f_fft (bool): use QFT as a proxy for fermionic FFT basis change for k-space Jastrow
        enable_local_jastrow (bool): include localized-basis Jastrow with Hadamard as basis change
        enable_rvb (bool): include RVB pair exciters on two alternating matchings
        include_plaquettes (bool): include plaquette ZZ phases in windows of size `plaquette_size`
        plaquette_size (int): size of plaquettes (default 4)
        include_benes (bool): include a Benes-style swap network between macro sub-blocks
        include_micro (bool): include per-qubit RX micro features within each macro layer
        include_end_z (bool): include final per-qubit Z phases
        periodic (bool): use periodic boundary edges for ring layers
        init_hf (bool): prepare Hartree-Fock state by flipping first n_occ qubits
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
        include_butterfly: bool = True,
        enable_kspace_jastrow: bool = True,
        use_f_fft: bool = True,
        enable_local_jastrow: bool = True,
        enable_rvb: bool = True,
        include_plaquettes: bool = True,
        plaquette_size: int = 4,
        include_benes: bool = True,
        include_micro: bool = True,
        include_end_z: bool = True,
        periodic: bool = True,
        init_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes via allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_elec_total: int = self.hamiltonian.get_electrons()
        self.n_occ: int = max(0, min(self.n_qubits, n_elec_total))
        self.n_vir: int = max(0, self.n_qubits - self.n_occ)

        # Hyperparameters
        self.periodic = bool(periodic)
        self.include_start_z = bool(include_start_z)
        self.include_pre_heis = bool(include_pre_heis)
        self.include_ovb = bool(include_ovb)
        self.include_exchange = bool(include_exchange)
        self.include_butterfly = bool(include_butterfly)
        self.enable_kspace_jastrow = bool(enable_kspace_jastrow)
        self.use_f_fft = bool(use_f_fft)
        self.enable_local_jastrow = bool(enable_local_jastrow)
        self.enable_rvb = bool(enable_rvb)
        self.include_plaquettes = bool(include_plaquettes)
        self.plaquette_size = int(max(2, plaquette_size))
        self.include_benes = bool(include_benes)
        self.include_micro = bool(include_micro)
        self.include_end_z = bool(include_end_z)
        self.init_hf = bool(init_hf)

        if L is None:
            # Depth recommended by design: logarithmic in system size
            self.L = max(1, math.ceil(math.log2(max(2, self.n_qubits))))
        else:
            self.L = max(1, int(L))

        # Precompute counts for parameters
        n = self.n_qubits
        n_params = 0

        # Helper sizes
        ring_edges = self._ring_edges(n, periodic=self.periodic)
        even_pairs = self._matching_pairs(n, offset=0)
        odd_pairs = self._matching_pairs(n, offset=1)
        spin_pairs = self._spin_pairs(n)
        n_phi_pairs = len(spin_pairs)

        # Start Z phases
        if self.include_start_z:
            n_params += n

        # Pre Heisenberg ring
        if self.include_pre_heis and n >= 2:
            n_params += len(ring_edges)

        # OVB (occupied-virtual) matching
        if self.include_ovb and self.n_occ > 0 and self.n_vir > 0:
            n_params += min(self.n_occ, self.n_vir)

        # Exchange ring
        if self.include_exchange and n >= 2:
            n_params += len(ring_edges)

        # OV-butterfly stages
        if self.include_butterfly and self.n_vir > 0 and self.n_occ > 0:
            T = math.ceil(math.log2(self.n_vir))
            for t in range(T):
                step = 1 << t
                for o in range(self.n_occ):
                    v = o ^ step
                    if v < self.n_vir:
                        n_params += 1

        # k-space Jastrow: ZZ on spin-like pairs + per-qubit Z
        if self.enable_kspace_jastrow and n > 0:
            n_params += n_phi_pairs  # phi_k (ZZ on spin-like pairs)
            n_params += n  # psi_k (Z per wire)

        # Local Jastrow (with U_loc = H^{\otimes n})
        if self.enable_local_jastrow and n > 0:
            n_params += n_phi_pairs  # phi_p
            n_params += n  # psi_p

        # RVB: two alternating matchings
        if self.enable_rvb and n >= 2:
            n_params += len(even_pairs)  # gamma^(1)
            n_params += len(odd_pairs)   # gamma^(2)

        # Plaquettes (size window) with one parameter per plaquette
        if self.include_plaquettes and n >= self.plaquette_size:
            n_params += self._num_plaquettes(n, self.plaquette_size)

        # Macro layers: Heisenberg (even+odd) + micro per-qubit RX
        if n >= 2:
            per_layer_heis = len(even_pairs) + len(odd_pairs)
        else:
            per_layer_heis = 0
        per_layer_micro = n if self.include_micro else 0
        n_params += self.L * (per_layer_heis + per_layer_micro)

        # End Z phases
        if self.include_end_z:
            n_params += n

        self.n_params = int(n_params)

    # ===================== helper topology builders =====================
    def _ring_edges(self, n: int, periodic: bool = True) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        edges = [(i, i + 1) for i in range(n - 1)]
        if periodic:
            edges.append((n - 1, 0))
        return edges

    def _matching_pairs(self, n: int, offset: int) -> List[Tuple[int, int]]:
        pairs = []
        start = offset
        for i in range(start, n - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _spin_pairs(self, n: int) -> List[Tuple[int, int]]:
        # Proxy for (alpha, beta) pairing: (0,1), (2,3), ...
        return [(2 * k, 2 * k + 1) for k in range(n // 2)]

    def _num_plaquettes(self, n: int, size: int) -> int:
        if n < size:
            return 0
        return n // size

    # ===================== primitive gates =====================
    def _heisenberg(self, theta: float, i: int, j: int) -> None:
        # U = exp(-i theta (XX+YY+ZZ)) = IsingXX(2theta) IsingYY(2theta) IsingZZ(2theta)
        qml.IsingXX(phi=2.0 * theta, wires=(i, j))
        qml.IsingYY(phi=2.0 * theta, wires=(i, j))
        qml.IsingZZ(phi=2.0 * theta, wires=(i, j))

    def _exchange_xy(self, theta: float, i: int, j: int) -> None:
        # XY exchange: exp(-i theta (XX+YY))
        qml.IsingXX(phi=2.0 * theta, wires=(i, j))
        qml.IsingYY(phi=2.0 * theta, wires=(i, j))

    def _pair_excitation_rvb(self, gamma: float, i: int, j: int) -> None:
        # RVB-like pair exciter via XY mixing
        qml.IsingXX(phi=2.0 * gamma, wires=(i, j))
        qml.IsingYY(phi=2.0 * gamma, wires=(i, j))

    # ===================== circuit =====================
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEx-OVB-RVB-MF+ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened trainable parameters of shape (n_params,).
                Note: do not reassign or modify `params` itself. Access by index only.
        """
        n = self.n_qubits
        idx = 0

        # Optional HF initialization: flip first n_occ qubits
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

        # OVB stage: match first min(n_occ, n_vir)
        if self.include_ovb and self.n_occ > 0 and self.n_vir > 0:
            m = min(self.n_occ, self.n_vir)
            occ_wires = list(range(self.n_occ))
            vir_wires = list(range(self.n_occ, n))
            for k in range(m):
                self._heisenberg(theta=params[idx], i=occ_wires[k], j=vir_wires[k])
                idx += 1

        # Exchange along ring
        if self.include_exchange and n >= 2:
            for (i, j) in self._ring_edges(n, periodic=self.periodic):
                self._exchange_xy(theta=params[idx], i=i, j=j)
                idx += 1

        # OV-butterfly stages (o in occ, partner in vir via XOR)
        if self.include_butterfly and self.n_vir > 0 and self.n_occ > 0:
            T = math.ceil(math.log2(self.n_vir))
            occ_wires = list(range(self.n_occ))
            vir_wires = list(range(self.n_occ, n))
            for t in range(T):
                step = 1 << t
                for o in range(self.n_occ):
                    v = o ^ step
                    if v < self.n_vir:
                        self._heisenberg(theta=params[idx], i=occ_wires[o], j=vir_wires[v])
                        idx += 1

        # k-space Jastrow: U_fFFT · (ZZ on spin-pairs + Z on each) · U_fFFT^†
        if self.enable_kspace_jastrow and n > 0:
            if self.use_f_fft:
                qml.QFT(wires=list(range(n)))
            # ZZ on spin-like pairs (phi_k)
            for (i, j) in self._spin_pairs(n):
                qml.IsingZZ(phi=2.0 * params[idx], wires=(i, j))
                idx += 1
            # On-site Z fields (psi_k)
            for w in range(n):
                qml.RZ(phi=2.0 * params[idx], wires=w)
                idx += 1
            if self.use_f_fft:
                qml.adjoint(qml.QFT)(wires=list(range(n)))

        # Local Jastrow: U_loc (H-layer) · phases · U_loc
        if self.enable_local_jastrow and n > 0:
            # U_loc = H^{\otimes n}
            for w in range(n):
                qml.Hadamard(wires=w)
            # ZZ on spin-like pairs (phi_p)
            for (i, j) in self._spin_pairs(n):
                qml.IsingZZ(phi=2.0 * params[idx], wires=(i, j))
                idx += 1
            # On-site Z fields (psi_p)
            for w in range(n):
                qml.RZ(phi=2.0 * params[idx], wires=w)
                idx += 1
            # U_loc^† = U_loc (Hadamard is self-adjoint)
            for w in range(n):
                qml.Hadamard(wires=w)

        # RVB: two disjoint matchings
        if self.enable_rvb and n >= 2:
            # Matching M1: even bonds
            for (i, j) in self._matching_pairs(n, offset=0):
                self._pair_excitation_rvb(gamma=params[idx], i=i, j=j)
                idx += 1
            # Matching M2: odd bonds
            for (i, j) in self._matching_pairs(n, offset=1):
                self._pair_excitation_rvb(gamma=params[idx], i=i, j=j)
                idx += 1

        # Plaquette ZZ rings in non-overlapping windows of size `plaquette_size`
        if self.include_plaquettes and n >= self.plaquette_size:
            n_plaq = self._num_plaquettes(n, self.plaquette_size)
            for p in range(n_plaq):
                base = p * self.plaquette_size
                window = list(range(base, base + self.plaquette_size))
                # apply ZZ on ring edges of the plaquette with shared kappa
                kappa = params[idx]
                idx += 1
                for e in range(len(window)):
                    i = window[e]
                    j = window[(e + 1) % len(window)]
                    qml.IsingZZ(phi=2.0 * kappa, wires=(i, j))

        # Macro layers: [Heisenberg on even+odd] -> Benes swaps -> micro RX
        for _ in range(self.L):
            # Even bonds
            for (i, j) in self._matching_pairs(n, offset=0):
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1
            # Odd bonds
            for (i, j) in self._matching_pairs(n, offset=1):
                self._heisenberg(theta=params[idx], i=i, j=j)
                idx += 1

            # Benes-style permutation via two swap layers
            if self.include_benes and n >= 2:
                for (i, j) in self._matching_pairs(n, offset=0):
                    qml.SWAP(wires=(i, j))
                for (i, j) in self._matching_pairs(n, offset=1):
                    qml.SWAP(wires=(i, j))

            # Micro features: per-qubit RX
            if self.include_micro:
                for w in range(n):
                    qml.RX(phi=params[idx], wires=w)
                    idx += 1

        # End Z phases
        if self.include_end_z:
            for w in range(n):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

        # Sanity: ensure all parameters consumed
        # (No measurement should be placed here.)
        return
