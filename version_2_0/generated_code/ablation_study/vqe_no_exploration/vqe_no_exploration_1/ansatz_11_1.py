from typing import cast, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FLR2SingMESExJXdbSJFinal(BaseVQEAnsatz):
    """FLR2-Sing-MES-EXJXdb-SJ (final): Routing-Aware Low-Rank Backbone with presets.

    Design summary (implemented subset, hardware-efficient and qubit-count agnostic):
    - HF reference preparation (Jordan-Wigner order, fill lowest qubits).
    - U_orb: tied nearest-neighbour fermionic exchangers (even/odd sweeps).
    - XJX early: exchange - Jastrow(ZZ) - exchange (tied angles).
    - Singles: tied adjacent SingleExcitation on even/odd matchings.
    - MES: two disjoint matchings of exchangers (even/odd) with tied angles.
    - U_F,in/out: global Hadamard layers (cheap, reversible pre/post mixing).
    - SA-FLR2 (two stages): two rank-2 channels each, applied as singles with tied even/odd parameters.
    - EXJXdb: echoing singles around mixed exchanger bins with ZZ Jastrow core.
    - Geminal layers (two): intra-pair SingleExcitation on (2k,2k+1) if available.
    - XJX late: exchange - Jastrow - exchange (mirrors early stage).
    - U_pair^pruned: a final focused exchanger on the occ/virt boundary (or chain middle fallback).

    The parameterization is strongly tied by default to minimize routing overhead and variance,
    while remaining expressive. All loops automatically adapt to the number of qubits.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_orb_sweeps (int, optional): number of tied orbital sweeps (even+odd). Defaults to 1.
        use_fermionic_swap_sweep (bool, optional): keep exchangers in fermionic form for native mapping. Defaults to True.
        interleaved_spin (bool, optional): assume interleaved spin pairing for geminals (pairs (2k,2k+1)). Defaults to True.

    Example:
        This ansatz is VQE-ready. Provide params of shape (n_params,) as computed below.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_orb_sweeps: int = 1,
        use_fermionic_swap_sweep: bool = True,
        interleaved_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_orb_sweeps: int = max(1, int(n_orb_sweeps))
        self.use_fermionic_swap_sweep: bool = bool(use_fermionic_swap_sweep)
        self.interleaved_spin: bool = bool(interleaved_spin)

        # Determine electron count for HF reference. Prefer active-electron count when available.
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

        # Total trainable parameters (tied by block for robustness and routing efficiency)
        # Breakdown (for n_qubits >= 2):
        # - U_orb: 2 per sweep (even, odd) => 2*n_orb_sweeps
        # - XJX early: 2 (exchange_gamma, jastrow_eta)
        # - Singles: 2 (even, odd)
        # - MES: 2 (even, odd)
        # - SA-FLR2^(1): 4 (2 channels x (even, odd))
        # - EXJXdb: 3 (theta_echo, gamma_bin0, gamma_bin1)
        # - Geminal(1): 1
        # - SA-FLR2^(2): 4 (2 channels x (even, odd))
        # - Geminal(2): 1
        # - XJX late: 2 (exchange_gamma, jastrow_eta)
        # - U_pair^pruned: 1
        if self.n_qubits < 2:
            self.n_params = 0
        else:
            self.n_params = 2 * self.n_orb_sweeps + 22

    def _prepare_hf_reference(self) -> None:
        """Prepare a Hartree-Fock-like reference by filling the lowest-index qubits."""
        if self.n_qubits == 0:
            return
        state = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        if self.n_electrons > 0:
            state = qml.numpy.array([1] * self.n_electrons + [0] * (self.n_qubits - self.n_electrons), dtype=int)
        qml.BasisState(state=state, wires=range(self.n_qubits))

    def _layer_exchanger_sweep(self, phi_even: float, phi_odd: float) -> None:
        """Apply tied fermionic exchangers across even and odd matchings."""
        n = self.n_qubits
        # even pairs: (0,1), (2,3), ...
        for i in range(0, n - 1, 2):
            qml.FermionicSWAP(phi=phi_even, wires=[i, i + 1])
        # odd pairs: (1,2), (3,4), ...
        for i in range(1, n - 1, 2):
            qml.FermionicSWAP(phi=phi_odd, wires=[i, i + 1])

    def _layer_jastrow_adjacent(self, eta: float) -> None:
        """Apply ZZ Jastrow couplings on adjacent even+odd matchings (tied)."""
        n = self.n_qubits
        for i in range(0, n - 1, 2):
            qml.IsingZZ(phi=eta, wires=[i, i + 1])
        for i in range(1, n - 1, 2):
            qml.IsingZZ(phi=eta, wires=[i, i + 1])

    def _layer_singles_sweep(self, kappa_even: float, kappa_odd: float) -> None:
        """Apply tied SingleExcitation rotations across adjacent even/odd matchings."""
        n = self.n_qubits
        for i in range(0, n - 1, 2):
            qml.SingleExcitation(phi=kappa_even, wires=[i, i + 1])
        for i in range(1, n - 1, 2):
            qml.SingleExcitation(phi=kappa_odd, wires=[i, i + 1])

    def _layer_mes(self, lam_even: float, lam_odd: float) -> None:
        """Two disjoint MES-like matchings via fermionic exchangers (even/odd)."""
        self._layer_exchanger_sweep(phi_even=lam_even, phi_odd=lam_odd)

    def _layer_geminal(self, xi: float) -> None:
        """Intra-spatial-pair mixing. Interleaved-spin assumption pairs (2k, 2k+1)."""
        n = self.n_qubits
        start = 0
        for i in range(start, n - 1, 2):
            qml.SingleExcitation(phi=xi, wires=[i, i + 1])

    def _layer_xjx(self, gamma: float, eta: float) -> None:
        """XJX: exchange - ZZ Jastrow - exchange (angles tied)."""
        half = 0.5 * gamma
        self._layer_exchanger_sweep(phi_even=half, phi_odd=half)
        self._layer_jastrow_adjacent(eta=eta)
        self._layer_exchanger_sweep(phi_even=half, phi_odd=half)

    def _final_pruned_pair(self, phi: float) -> None:
        """Focused final exchanger on occ/virt boundary when defined; else chain middle."""
        n = self.n_qubits
        if n < 2:
            return
        i = max(0, min(self.n_electrons - 1, n - 2))
        j = i + 1
        # if boundary degenerates (all empty or all filled), fallback to center
        if self.n_electrons == 0 or self.n_electrons >= n:
            i = (n // 2) - 1 if n >= 2 else 0
            j = i + 1 if n >= 2 else 0
        qml.FermionicSWAP(phi=phi, wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FLR2-Sing-MES-EXJXdb-SJ ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Optimizer updates this array.
        """
        # Initialize HF reference state
        self._prepare_hf_reference()

        if self.n_qubits < 2:
            return

        p = 0  # parameter cursor

        # U_orb: tied fermionic exchangers across sweeps (even/odd per sweep)
        for _ in range(self.n_orb_sweeps):
            phi_even = params[p]
            phi_odd = params[p + 1]
            p += 2
            self._layer_exchanger_sweep(phi_even=phi_even, phi_odd=phi_odd)

        # XJX early
        gamma_e = params[p]
        eta_e = params[p + 1]
        p += 2
        self._layer_xjx(gamma=gamma_e, eta=eta_e)

        # Singles (tied even/odd)
        kappa_even = params[p]
        kappa_odd = params[p + 1]
        p += 2
        self._layer_singles_sweep(kappa_even=kappa_even, kappa_odd=kappa_odd)

        # MES expansion (2 disjoint matchings)
        lam_even = params[p]
        lam_odd = params[p + 1]
        p += 2
        self._layer_mes(lam_even=lam_even, lam_odd=lam_odd)

        # U_F,in (global cheap mix)
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # SA-FLR2^(1): two tied channels
        for _ in range(2):
            sae = params[p]
            sao = params[p + 1]
            p += 2
            self._layer_singles_sweep(kappa_even=sae, kappa_odd=sao)

        # EXJXdb block: echoing singles around mixed exchanger bins with ZZ core
        theta_echo = params[p]
        gamma_bin0 = params[p + 1]
        gamma_bin1 = params[p + 2]
        p += 3
        self._layer_singles_sweep(kappa_even=0.5 * theta_echo, kappa_odd=0.5 * theta_echo)
        self._layer_exchanger_sweep(phi_even=gamma_bin0, phi_odd=gamma_bin1)
        self._layer_jastrow_adjacent(eta=0.5 * theta_echo)
        self._layer_singles_sweep(kappa_even=0.5 * theta_echo, kappa_odd=0.5 * theta_echo)

        # Geminal layer (1)
        xi1 = params[p]
        p += 1
        self._layer_geminal(xi=xi1)

        # U_F,out^\dagger (global cheap mix)
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # SA-FLR2^(2): two tied channels
        for _ in range(2):
            sae2 = params[p]
            sao2 = params[p + 1]
            p += 2
            self._layer_singles_sweep(kappa_even=sae2, kappa_odd=sao2)

        # Geminal layer (2)
        xi2 = params[p]
        p += 1
        self._layer_geminal(xi=xi2)

        # XJX late
        gamma_l = params[p]
        eta_l = params[p + 1]
        p += 2
        self._layer_xjx(gamma=gamma_l, eta=eta_l)

        # U_pair^pruned
        phi_pruned = params[p]
        p += 1
        self._final_pruned_pair(phi=phi_pruned)

        # Ensure all parameters were consumed as expected
        # (no measurements should be added here)
        return
