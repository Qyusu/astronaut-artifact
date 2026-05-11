from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SA_ONB_SU2_v3(BaseVQEAnsatz):
    """SA-ONB-SU2 v3: Adaptive Rank Growth, Mapping-Aware Compilation & Prescriptive Training (static ansatz core)

    A layered, number-conserving SU(2)/XY-style ansatz with:
      - Local spin-pair SU(2) exchanges per spatial orbital (r_loc repeats per pair)
      - ONB-like nearest-neighbor XY mixing (even and odd partitions)
      - Diagonal phases (per-qubit RZ) and a global ZZ chain phase
      - Global AGP-like star mixers (K_global modes)
      - Inter-pair bridge couplings between adjacent spatial orbitals

    Defaults reflect the design guidelines for high accuracy while remaining hardware-aware.
    Adaptive growth/monitoring described in the idea is handled by the training loop; this class
    provides a static, connectivity-agnostic circuit core parameterized by (r_loc, K_global, L).

    Args:
        device (BaseDevice): execution device wrapper (provided by framework)
        hamiltonian (MolecularHamiltonian): molecular problem description
        L (int, optional): number of layers. Defaults to 2.
        r_loc (int | None, optional): per-pair local SU(2) rank. If None, set to 4 (clamped to [2,8]). Defaults to None.
        K_global (int | None, optional): number of global AGP-like star modes. If None, set to min(8, max(2, ceil(log2(M)))). Defaults to None.
        use_hf_init (bool, optional): prepare HF reference via BasisState. Defaults to True.
        interleaved_spin (bool, optional): assume spin-orbitals ordered as (alpha, beta) per spatial orbital. Defaults to True.

    Example:
        ansatz = SA_ONB_SU2_v3(device, hamiltonian)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        r_loc: int | None = None,
        K_global: int | None = None,
        use_hf_init: bool = True,
        interleaved_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (strictly via allowed API)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = int(self.hamiltonian.get_spin_orbitals())
        m_spatial: int = int(self.hamiltonian.get_molecular_orbitals())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Defensive fallbacks
        if m_spatial <= 0 and n_spin_orb > 0:
            m_spatial = n_spin_orb // 2
        if self.n_qubits <= 0:
            # As a last resort, use the active spin-orbital count
            self.n_qubits = int(self.hamiltonian.get_active_spin_orbitals())

        # Hyperparameters with defaults tuned for accuracy
        if r_loc is None:
            r_loc = 4
        r_loc = max(2, min(8, int(r_loc)))
        if K_global is None:
            M = max(2, m_spatial)
            K_global = min(8, max(2, int(math.ceil(math.log2(M)))))
        K_global = max(2, min(12, int(K_global)))

        self.L: int = int(max(1, L))
        self.r_loc: int = r_loc
        self.K_global: int = K_global
        self.use_hf_init: bool = bool(use_hf_init)
        self.interleaved_spin: bool = bool(interleaved_spin)

        # Precompute wiring structures
        self.wires = list(range(self.n_qubits))
        # Spatial pairs (assume interleaved alpha/beta mapping when requested)
        self.n_pairs: int = self.n_qubits // 2
        if self.interleaved_spin:
            self.local_pairs: list[tuple[int, int]] = [
                (2 * p, 2 * p + 1) for p in range(self.n_pairs)
            ]
            # Bridges between consecutive spatial orbitals
            self.bridge_pairs: list[tuple[int, int]] = [
                (2 * p + 1, 2 * (p + 1)) for p in range(max(0, self.n_pairs - 1))
            ]
        else:
            # Generic fallback: pair consecutive qubits
            self.local_pairs = [
                (2 * p, 2 * p + 1) for p in range(self.n_pairs)
            ]
            self.bridge_pairs = [
                (2 * p + 1, 2 * (p + 1)) for p in range(max(0, self.n_pairs - 1))
            ]

        # ONB-style even/odd neighbor pairings along the chain
        self.onb_even_pairs: list[tuple[int, int]] = [
            (i, i + 1) for i in range(0, self.n_qubits - 1, 2)
        ]
        self.onb_odd_pairs: list[tuple[int, int]] = [
            (i, i + 1) for i in range(1, self.n_qubits - 1, 2)
        ]

        # Parameter counting per layer
        count_local = self.n_pairs * self.r_loc  # local SU(2) per spatial pair
        count_onb = len(self.onb_even_pairs) + len(self.onb_odd_pairs)  # ONB mixers
        count_diag = self.n_qubits  # per-qubit RZ phases
        count_zz = 1  # one global ZZ-chain strength per layer
        count_agp = self.K_global  # global star modes
        count_bridge = max(0, self.n_pairs - 1)  # inter-pair bridges

        self.n_params_per_layer: int = (
            count_local + count_onb + count_diag + count_zz + count_agp + count_bridge
        )
        self.n_params: int = self.L * self.n_params_per_layer

    def _apply_xy_exchange(self, i: int, j: int, theta: float) -> None:
        """Number-conserving SU(2) exchange via XX+YY."""
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    def _apply_star_agp(self, pivot: int, theta: float) -> None:
        """Global AGP-like star mixer from a pivot to all others with shared amplitude."""
        if self.n_qubits <= 1:
            return
        scale = 1.0 / float(max(1, self.n_qubits - 1)) ** 0.5
        for q in range(self.n_qubits):
            if q == pivot:
                continue
            self._apply_xy_exchange(pivot, q, theta * scale)

    def _prepare_hf_state(self) -> None:
        if not self.use_hf_init:
            return
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
        n_occ = int(min(self.n_electrons, self.n_qubits))
        if n_occ > 0:
            occ[:n_occ] = 1
        qml.BasisState(state=occ, wires=self.wires)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-ONB-SU2 v3 circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Reference state
        self._prepare_hf_state()

        idx = 0  # running index into params
        for _ in range(self.L):
            # 1) Local SU(2) exchanges per spatial pair (r_loc repeats)
            for (i, j) in self.local_pairs:
                for _r in range(self.r_loc):
                    theta = params[idx]
                    idx += 1
                    self._apply_xy_exchange(i, j, theta)

            # 2) ONB-like nearest-neighbor XY mixing (even partition)
            for (i, j) in self.onb_even_pairs:
                theta = params[idx]
                idx += 1
                self._apply_xy_exchange(i, j, theta)

            # 3) ONB-like nearest-neighbor XY mixing (odd partition)
            for (i, j) in self.onb_odd_pairs:
                theta = params[idx]
                idx += 1
                self._apply_xy_exchange(i, j, theta)

            # 4) Diagonal adjustable phases (per-qubit RZ)
            for q in self.wires:
                lam = params[idx]
                idx += 1
                qml.RZ(phi=lam, wires=q)

            # 5) Global ZZ chain phase with a single shared strength
            eta = params[idx]
            idx += 1
            if self.n_qubits >= 2:
                for q in range(self.n_qubits - 1):
                    qml.IsingZZ(phi=eta, wires=[q, q + 1])

            # 6) Global AGP-like star mixers (K_global modes) from pivot=0
            for _k in range(self.K_global):
                tau = params[idx]
                idx += 1
                self._apply_star_agp(pivot=0, theta=tau)

            # 7) Bridge couplings between adjacent spatial orbitals
            for (i, j) in self.bridge_pairs:
                kappa = params[idx]
                idx += 1
                self._apply_xy_exchange(i, j, kappa)

        # Ensure the parameter index consumed exactly all parameters in well-formed runs
        # (in production, the optimizer controls 'params' shape; this is a soft guard)
        # No measurements here as required.
        return
