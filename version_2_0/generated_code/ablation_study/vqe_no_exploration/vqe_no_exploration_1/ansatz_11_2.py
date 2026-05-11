from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FLR2CompactSingMESsharedEXJXliteSJ(BaseVQEAnsatz):
    """FLR2-Compact-Sing-MESshared-EXJXlite-SJ (Refined v2: Shift-aware + Compiler-aware).

    Compact, routing- and compiler-aware ansatz with strong parameter tying:
    - HF reference preparation.
    - U_orb: tied fermionic exchanger sweeps (even/odd) repeated n_orb_sweeps times.
    - XJXlite (early): exchange - ZZ - exchange with tied angles.
    - Singles: tied SingleExcitation across even/odd matchings.
    - MESshared: shared-parameter exchangers on even/odd matchings.
    - U_F,in/out: global Hadamard layers (cheap mixers).
    - SA-FLR2 (two channels per stage): tied singles sweeps (two stages total).
    - EXJXlite: echoing singles around a single-bin exchanger with ZZ core.
    - Geminal SJ layers: intra-pair SingleExcitation on (2k, 2k+1) pairs (two layers).
    - XJXlite (late) and a final pruned exchanger at the occ/virt boundary.

    Defaults are qubit-count agnostic and emphasize commuting/tied blocks for
    favorable parameter-shift grouping and synthesis.

    Args:
        device: wrapped execution device
        hamiltonian: MolecularHamiltonian
        n_orb_sweeps: number of tied orbital sweeps (even+odd per sweep). Defaults to 2.
        interleaved_spin: assume interleaved spin pairing for geminals (pairs (2k,2k+1)). Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_orb_sweeps: int = 2,
        interleaved_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_orb_sweeps: int = max(1, int(n_orb_sweeps))
        self.interleaved_spin: bool = bool(interleaved_spin)

        # Determine electron count for HF reference (prefer active electrons if provided)
        ne = 0
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            pass
        if ne <= 0:
            try:
                ne = int(self.hamiltonian.get_electrons())
            except Exception:
                ne = 0
        self.n_electrons: int = max(0, min(ne, self.n_qubits))

        # Total number of trainable parameters (tied blocks, independent of qubit count)
        # - U_orb: 2 per sweep (even, odd)
        # - XJXlite early: 2
        # - Singles: 2
        # - MESshared: 2
        # - SA-FLR2 stage 1: 4 (two channels x (even, odd))
        # - EXJXlite: 2 (theta_echo, gamma_bin)
        # - Geminal(1): 1
        # - U_F,out: 0
        # - SA-FLR2 stage 2: 4
        # - Geminal(2): 1
        # - XJXlite late: 2
        # - Final pruned pair: 1
        if self.n_qubits < 2:
            self.n_params = 0
        else:
            self.n_params = 2 * self.n_orb_sweeps + 21

    # ------------------------ helpers (blocks) ------------------------
    def _prepare_hf_reference(self) -> None:
        if self.n_qubits == 0:
            return
        if self.n_electrons <= 0:
            state = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        else:
            state = qml.numpy.array([1] * self.n_electrons + [0] * (self.n_qubits - self.n_electrons), dtype=int)
        qml.BasisState(state=state, wires=range(self.n_qubits))

    def _exchanger_sweep(self, phi_even: float, phi_odd: float) -> None:
        n = self.n_qubits
        for i in range(0, n - 1, 2):
            qml.FermionicSWAP(phi=phi_even, wires=[i, i + 1])
        for i in range(1, n - 1, 2):
            qml.FermionicSWAP(phi=phi_odd, wires=[i, i + 1])

    def _jastrow_adjacent(self, eta: float) -> None:
        n = self.n_qubits
        for i in range(0, n - 1, 2):
            qml.IsingZZ(phi=eta, wires=[i, i + 1])
        for i in range(1, n - 1, 2):
            qml.IsingZZ(phi=eta, wires=[i, i + 1])

    def _singles_sweep(self, kappa_even: float, kappa_odd: float) -> None:
        n = self.n_qubits
        for i in range(0, n - 1, 2):
            qml.SingleExcitation(phi=kappa_even, wires=[i, i + 1])
        for i in range(1, n - 1, 2):
            qml.SingleExcitation(phi=kappa_odd, wires=[i, i + 1])

    def _xjx_lite(self, gamma: float, eta: float) -> None:
        half = 0.5 * gamma
        self._exchanger_sweep(phi_even=half, phi_odd=half)
        self._jastrow_adjacent(eta=eta)
        self._exchanger_sweep(phi_even=half, phi_odd=half)

    def _geminal_layer(self, xi: float) -> None:
        # Pairs (2k, 2k+1) under interleaved spin assumption
        n = self.n_qubits
        for i in range(0, n - 1, 2):
            qml.SingleExcitation(phi=xi, wires=[i, i + 1])

    def _final_boundary_exchanger(self, phi: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        i = max(0, min(self.n_electrons - 1, n - 2))
        j = i + 1
        if self.n_electrons == 0 or self.n_electrons >= n:
            i = max(0, (n // 2) - 1)
            j = min(n - 1, i + 1)
        qml.FermionicSWAP(phi=phi, wires=[i, j])

    # --------------------------- circuit -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the compact FLR2 ansatz. params shape = (n_params,)."""
        # HF reference
        self._prepare_hf_reference()
        if self.n_qubits < 2:
            return

        p = 0
        # U_orb sweeps (tied exchangers)
        for _ in range(self.n_orb_sweeps):
            phi_e = params[p]
            phi_o = params[p + 1]
            p += 2
            self._exchanger_sweep(phi_even=phi_e, phi_odd=phi_o)

        # XJXlite (early)
        gamma_e = params[p]
        eta_e = params[p + 1]
        p += 2
        self._xjx_lite(gamma=gamma_e, eta=eta_e)

        # Singles
        kap_e = params[p]
        kap_o = params[p + 1]
        p += 2
        self._singles_sweep(kappa_even=kap_e, kappa_odd=kap_o)

        # MESshared (two disjoint matchings, shared per matching)
        lam_e = params[p]
        lam_o = params[p + 1]
        p += 2
        self._exchanger_sweep(phi_even=lam_e, phi_odd=lam_o)

        # U_F,in (global cheap mix)
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # SA-FLR2 stage 1 (two channels)
        for _ in range(2):
            s1e = params[p]
            s1o = params[p + 1]
            p += 2
            self._singles_sweep(kappa_even=s1e, kappa_odd=s1o)

        # EXJXlite block (echo around single-bin exchanger)
        theta_echo = params[p]
        gamma_bin = params[p + 1]
        p += 2
        self._singles_sweep(kappa_even=0.5 * theta_echo, kappa_odd=0.5 * theta_echo)
        self._exchanger_sweep(phi_even=gamma_bin, phi_odd=gamma_bin)
        self._jastrow_adjacent(eta=0.5 * theta_echo)
        self._singles_sweep(kappa_even=0.5 * theta_echo, kappa_odd=0.5 * theta_echo)

        # Geminal (1)
        xi1 = params[p]
        p += 1
        self._geminal_layer(xi=xi1)

        # U_F,out
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # SA-FLR2 stage 2 (two channels)
        for _ in range(2):
            s2e = params[p]
            s2o = params[p + 1]
            p += 2
            self._singles_sweep(kappa_even=s2e, kappa_odd=s2o)

        # Geminal (2)
        xi2 = params[p]
        p += 1
        self._geminal_layer(xi=xi2)

        # XJXlite (late)
        gamma_l = params[p]
        eta_l = params[p + 1]
        p += 2
        self._xjx_lite(gamma=gamma_l, eta=eta_l)

        # Final pruned boundary exchanger
        phi_final = params[p]
        p += 1
        self._final_boundary_exchanger(phi=phi_final)

        return
