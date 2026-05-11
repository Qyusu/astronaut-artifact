from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SS_FSN_ONB_SU2(BaseVQEAnsatz):
    """Spin-Scalar FSN-Scheduled ONB–SU2 (SS-FSN-ONB-SU2)

    Number-conserving, spin-symmetric SU(2) core with FSN-style (even/odd) ONB mixing,
    low-rank AGP-inspired global star modes, diagonal phases, and bridge couplings.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Default: 2.
        r_loc (int | None, optional): per-pair SU(2) local exchange repeats (clamped to [2,8]). Default: None -> 4.
        s_agp (int | None, optional): number of low-rank AGP star modes per layer. Default: None -> min(4, max(1, floor(M/4))).
        use_hf_init (bool, optional): prepare HF reference state. Default: True.
        interleaved_spin (bool, optional): wires arranged as (p,alpha),(p,beta). Default: True.
        include_jastrow (bool, optional): include ZZ-chain Jastrow phase per layer. Default: True.
        include_bridges (bool, optional): include inter-pair bridges between adjacent spatial orbitals. Default: True.
        include_local_su2 (bool, optional): include local SU(2) per spatial pair. Default: True.
        include_onb_mix (bool, optional): include ONB even/odd neighbor XY mixing. Default: True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        r_loc: int | None = None,
        s_agp: int | None = None,
        use_hf_init: bool = True,
        interleaved_spin: bool = True,
        include_jastrow: bool = True,
        include_bridges: bool = True,
        include_local_su2: bool = True,
        include_onb_mix: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes strictly via allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = int(self.hamiltonian.get_spin_orbitals())
        m_spatial: int = int(self.hamiltonian.get_molecular_orbitals())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        if self.n_qubits <= 0 and n_spin_orb > 0:
            self.n_qubits = n_spin_orb
        if m_spatial <= 0 and self.n_qubits > 0:
            m_spatial = self.n_qubits // 2

        # Defaults tuned for accuracy
        if r_loc is None:
            r_loc = 4
        r_loc = int(max(2, min(8, r_loc)))
        if s_agp is None:
            M = max(1, m_spatial)
            s_agp = min(4, max(1, M // 4))
        s_agp = int(max(0, s_agp))

        self.L: int = int(max(1, L))
        self.r_loc: int = r_loc
        self.s_agp: int = s_agp
        self.use_hf_init: bool = bool(use_hf_init)
        self.interleaved_spin: bool = bool(interleaved_spin)
        self.include_jastrow: bool = bool(include_jastrow)
        self.include_bridges: bool = bool(include_bridges)
        self.include_local_su2: bool = bool(include_local_su2)
        self.include_onb_mix: bool = bool(include_onb_mix)

        # Wiring
        self.wires = list(range(self.n_qubits))
        self.n_pairs: int = self.n_qubits // 2
        if self.interleaved_spin:
            self.local_pairs: list[tuple[int, int]] = [
                (2 * p, 2 * p + 1) for p in range(self.n_pairs)
            ]
            self.bridge_pairs: list[tuple[int, int]] = [
                (2 * p + 1, 2 * (p + 1)) for p in range(max(0, self.n_pairs - 1))
            ]
        else:
            # generic fallback: pair consecutive wires
            self.local_pairs = [
                (2 * p, 2 * p + 1) for p in range(self.n_pairs)
            ]
            self.bridge_pairs = [
                (2 * p + 1, 2 * (p + 1)) for p in range(max(0, self.n_pairs - 1))
            ]

        # FSN-style ONB (even/odd) along the chain
        self.onb_even_pairs: list[tuple[int, int]] = [
            (i, i + 1) for i in range(0, max(0, self.n_qubits - 1), 2)
        ]
        self.onb_odd_pairs: list[tuple[int, int]] = [
            (i, i + 1) for i in range(1, max(0, self.n_qubits - 1), 2)
        ]

        # Parameter counting per layer
        count_local = self.n_pairs * self.r_loc if self.include_local_su2 else 0
        count_onb = (
            (len(self.onb_even_pairs) + len(self.onb_odd_pairs)) if self.include_onb_mix else 0
        )
        count_diag = self.n_qubits  # per-qubit RZ
        count_jast = 1 if self.include_jastrow else 0  # ZZ chain strength
        count_agp = self.s_agp  # global star modes
        count_bridge = (self.n_pairs - 1) if self.include_bridges else 0

        self.n_params_per_layer: int = (
            count_local + count_onb + count_diag + count_jast + count_agp + count_bridge
        )
        self.n_params: int = self.L * self.n_params_per_layer

    # --- helpers ---
    def _apply_xy_exchange(self, i: int, j: int, theta: float) -> None:
        # SU(2) number-conserving exchange via XX+YY
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    def _apply_star_mode(self, pivot: int, theta: float) -> None:
        # Low-rank AGP-inspired global star mixer with uniform weights
        if self.n_qubits <= 1:
            return
        scale = 1.0 / float(max(1, self.n_qubits - 1)) ** 0.5
        for q in range(self.n_qubits):
            if q == pivot:
                continue
            self._apply_xy_exchange(pivot, q, theta * scale)

    def _apply_jastrow_chain(self, eta: float) -> None:
        # Sparse ZZ chain as Jastrow-like phase
        if self.n_qubits < 2:
            return
        for q in range(self.n_qubits - 1):
            qml.IsingZZ(phi=eta, wires=[q, q + 1])

    def _prepare_hf(self) -> None:
        if not self.use_hf_init:
            return
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
        n_occ = int(min(self.n_electrons, self.n_qubits))
        if n_occ > 0:
            occ[:n_occ] = 1
        qml.BasisState(state=occ, wires=self.wires)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SS-FSN-ONB-SU2 circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        self._prepare_hf()

        idx = 0
        for _ in range(self.L):
            # 1) Local SU(2) per spatial pair
            if self.include_local_su2:
                for (i, j) in self.local_pairs:
                    for _r in range(self.r_loc):
                        theta = params[idx]
                        idx += 1
                        self._apply_xy_exchange(i, j, theta)

            # 2) ONB even-pass mixers
            if self.include_onb_mix:
                for (i, j) in self.onb_even_pairs:
                    theta = params[idx]
                    idx += 1
                    self._apply_xy_exchange(i, j, theta)

                # 3) ONB odd-pass mixers
                for (i, j) in self.onb_odd_pairs:
                    theta = params[idx]
                    idx += 1
                    self._apply_xy_exchange(i, j, theta)

            # 4) Per-qubit diagonal phases
            for q in self.wires:
                lam = params[idx]
                idx += 1
                qml.RZ(phi=lam, wires=q)

            # 5) Jastrow ZZ chain
            if self.include_jastrow:
                eta = params[idx]
                idx += 1
                self._apply_jastrow_chain(eta)

            # 6) Low-rank AGP star modes from pivot=0
            for _m in range(self.s_agp):
                tau = params[idx]
                idx += 1
                self._apply_star_mode(pivot=0, theta=tau)

            # 7) Bridge couplings between adjacent spatial orbitals
            if self.include_bridges:
                for (i, j) in self.bridge_pairs:
                    kappa = params[idx]
                    idx += 1
                    self._apply_xy_exchange(i, j, kappa)

        return
