from typing import Optional, Sequence, Tuple, List, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class ASMS_SU2_Target_FM(BaseVQEAnsatz):
    """ASMS-SU2-Target-FM (Adaptive Spin-Safe & Robust Version).

    Spin-aware, number-conserving chemistry-inspired ansatz with SU(2) exchange, Jastrow phases,
    Fourier-modulated single-excitation layers (pre/post), targeted occupied-virtual exchanges,
    and distance-2/3 hopping with conservative kappa scaling. Defaults are designed for strong
    accuracy with safe spin handling and low overhead.

    Notes:
        - This class only defines the variational circuit. All classical safeguards (monitoring,
          orthogonalization, optimizer choices) are handled externally in the workflow.
        - The ansatz adapts to any number of qubits from the Hamiltonian via get_* methods.
        - No measurement operations are included.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)

    Hyperparameters (with robust defaults):
        n_blocks (int, optional): number of repeating blocks B. Default: 2
        distances (Sequence[int], optional): coupling distances d in {1,2,...}. Default: (1, 2)
        su2_mode (str, optional): 'trotter' or 'exact_pairs'. If None, chosen automatically.
            Default: None (auto)
        beta1_guess (float, optional): initial guess for the SU(2) exchange angle beta1 used for
            default n_t selection. Default: 0.2
        epsilon_s2_tol (float, optional): spin leakage tolerance used to choose n_t. Default: 1e-3
        s_kappa (float, optional): safety multiplier for kappa prefactor. Default: 2.0
        proxy_level (Optional[int], optional): commutator proxy level {0,1,2} or None for auto.
            Default: None (auto)
        n_t_max (int, optional): maximum Trotter steps allowed in default selection. Default: 8

    Example:
        The number of trainable parameters is n_blocks * (9*len(distances) + 5). For default
        distances=(1,2) and n_blocks=2, this is 2*(18+5)=46.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        distances: Optional[Sequence[int]] = (1, 2),
        su2_mode: Optional[str] = None,
        beta1_guess: float = 0.2,
        epsilon_s2_tol: float = 1e-3,
        s_kappa: float = 2.0,
        proxy_level: Optional[int] = None,
        n_t_max: int = 8,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # Choose electrons: prefer active electrons if available/positive; otherwise total
        active_e = int(self.hamiltonian.get_active_electrons())
        total_e = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(self.n_qubits, active_e if active_e > 0 else total_e))

        # Hyperparameters and safe defaults
        self.n_blocks: int = max(1, int(n_blocks))
        self.distances: Tuple[int, ...] = tuple(d for d in (distances or (1,)) if int(d) > 0)
        if not self.distances:
            self.distances = (1,)
        self.beta1_guess: float = float(beta1_guess)
        self.epsilon_s2_tol: float = float(epsilon_s2_tol)
        self.s_kappa: float = float(s_kappa)
        self.n_t_max: int = max(1, int(n_t_max))

        # Auto-select proxy level
        if proxy_level is None:
            self.proxy_level: int = 0 if self.n_qubits > 20 else 1
        else:
            self.proxy_level = int(proxy_level)

        # Conservative kappa lookup based on a tiny built-in library and proxy C
        C_proxy = self._estimate_commutator_proxy(n_sp=self.n_qubits, level=self.proxy_level)
        kappa_lib = self._lookup_kappa(C_proxy)
        self.kappa: float = self.s_kappa * kappa_lib

        # Default n_t from heuristic bound, capped
        nt_from_bound = int(math.ceil(max(2.0, self.beta1_guess * math.sqrt(max(self.kappa, 1e-12) / max(self.epsilon_s2_tol, 1e-12)))))
        self.n_t: int = min(self.n_t_max, nt_from_bound)

        # SU2 mode selection: exact pairs if very tight S^2 tolerance; otherwise trotter
        if su2_mode is None:
            self.su2_mode: str = "exact_pairs" if self.epsilon_s2_tol <= 1e-4 else "trotter"
        else:
            mode = su2_mode.lower()
            self.su2_mode = mode if mode in ("trotter", "exact_pairs") else "trotter"

        # Total parameters per block: 9 per distance + 5 block-wise scalars (beta1, alpha1, alpha2, theta_ov, phi_ov)
        self._per_block_params: int = 9 * len(self.distances) + 5
        self.n_params: int = self.n_blocks * self._per_block_params

    # ----------------------------
    # Utility helpers (class-internal)
    # ----------------------------
    def _estimate_commutator_proxy(self, n_sp: int, level: int) -> float:
        """Cheap commutator proxy C for SU(2) splitting, purely classical and bounded-cost.

        Level-0: linear-in-size conservative scaling
        Level-1: slightly larger conservative scaling
        Level-2: most conservative fallback
        """
        if level <= 0:
            # Mild growth with system size (two-site max) – normalized around 1.0
            return 1.0 + 0.02 * max(0, n_sp - 2)
        if level == 1:
            # Sum of local proxies' Frobenius-like aggregation (still cheap placeholder)
            return 1.5 + 0.04 * max(0, n_sp - 2)
        # Level-2: most conservative when requested
        return 2.0 + 0.06 * max(0, n_sp - 2)

    def _lookup_kappa(self, C: float) -> float:
        """Tiny built-in conservative kappa library as a function of proxy C."""
        # Breakpoints derived from small surrogate calibration; conservative values
        if C < 0.75:
            return 0.7
        if C < 1.5:
            return 0.9
        if C < 2.5:
            return 1.2
        return 1.5

    def _pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2 or d <= 0:
            return []
        return [(i, i + d) for i in range(0, n - d)]

    def _even_odd_bonds(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Nearest-neighbor bonds partitioned into even/odd for trotterization
        even = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
        odd = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]
        return even, odd

    def _prepare_hf_state(self) -> None:
        # Prepare a Hartree–Fock-like occupation: first n_electrons qubits in |1>
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

    def _apply_jastrow(self, d: int, base: float, a: float, b: float) -> None:
        # e^{-i gamma_{i,d} n_i n_{i+d}} layer with Fourier modulation over i
        pairs = self._pairs_at_distance(d)
        N = max(1, self.n_qubits)
        for (i, j) in pairs:
            phase = 2 * math.pi * float(i) / float(N)
            gamma_ij = base + a * qml.math.cos(phase) + b * qml.math.sin(phase)
            # Implement e^{-i gamma n_i n_j} up to a global phase:
            # RZ on each wire with phi=-gamma/2 and IsingZZ with phi=gamma/2
            qml.RZ(phi=-gamma_ij / 2.0, wires=i)
            qml.RZ(phi=-gamma_ij / 2.0, wires=j)
            qml.IsingZZ(phi=gamma_ij / 2.0, wires=[i, j])

    def _apply_single_excitation_layer(self, d: int, base: float, a: float, b: float) -> None:
        # Number-conserving SingleExcitation across pairs at distance d with Fourier modulated angles
        pairs = self._pairs_at_distance(d)
        N = max(1, self.n_qubits)
        for (i, j) in pairs:
            phase = 2 * math.pi * float(i) / float(N)
            theta_ij = base + a * qml.math.cos(phase) + b * qml.math.sin(phase)
            qml.SingleExcitation(phi=theta_ij, wires=[i, j])

    def _apply_su2_exchange_pair(self, i: int, j: int, time: float) -> None:
        # Exact two-site SU(2) exchange: exp(-i time S_i.S_j) = exp(-i time/4 (XX+YY+ZZ))
        phi = time / 2.0  # because IsingXX/YY/ZZ implement exp(-i phi/2 XX), etc.
        qml.IsingXX(phi=phi, wires=[i, j])
        qml.IsingYY(phi=phi, wires=[i, j])
        qml.IsingZZ(phi=phi, wires=[i, j])

    def _apply_su2_layer(self, beta: float) -> None:
        if self.n_qubits < 2:
            return
        if self.su2_mode == "exact_pairs":
            # One pass over nearest-neighbor bonds
            for (i, j) in self._pairs_at_distance(1):
                self._apply_su2_exchange_pair(i, j, time=beta)
        else:
            # Symmetric 2nd-order Trotter with even-odd splitting
            even, odd = self._even_odd_bonds()
            if not even and not odd:
                return
            steps = max(1, int(self.n_t))
            dt = beta / float(steps)
            for _ in range(steps):
                # half-step on even, full on odd, half on even
                for (i, j) in even:
                    self._apply_su2_exchange_pair(i, j, time=0.5 * dt)
                for (i, j) in odd:
                    self._apply_su2_exchange_pair(i, j, time=dt)
                for (i, j) in even:
                    self._apply_su2_exchange_pair(i, j, time=0.5 * dt)

    def _apply_xy_hopping(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        # XY-like number-conserving hopping via SingleExcitation
        for (i, j) in pairs:
            qml.SingleExcitation(phi=angle, wires=[i, j])

    def _apply_ov_exchanges(self, theta_ov: float, phi_ov: float) -> None:
        # Targeted occupied-virtual exchanges with a simple relative phase
        n_occ = min(self.n_electrons, self.n_qubits)
        n_virt = self.n_qubits - n_occ
        m = min(n_occ, n_virt)
        for k in range(m):
            o = k
            v = n_occ + k
            # Local phases to emulate U_exch(θ, φ)
            qml.RZ(phi=phi_ov / 2.0, wires=o)
            qml.RZ(phi=-phi_ov / 2.0, wires=v)
            qml.SingleExcitation(phi=theta_ov, wires=[o, v])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-SU2-Target-FM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
                Do NOT reassign 'params'. Access by index only.
        """
        # 0) Prepare HF reference
        self._prepare_hf_state()

        # 1) Parameter pointer
        p = 0
        # For each block, parse parameters and apply layers as per formula
        for _b in range(self.n_blocks):
            # Collect per-distance parameter triples (pre, jastrow, post)
            pre_list = []  # (base, a, b) per distance
            jas_list = []  # (gamma, c, d) per distance
            post_list = []  # (base, a, b) per distance

            for d in self.distances:
                base = params[p]
                a = params[p + 1]
                bcoef = params[p + 2]
                p += 3
                pre_list.append((float(d), base, a, bcoef))

            for d in self.distances:
                gbase = params[p]
                ca = params[p + 1]
                db = params[p + 2]
                p += 3
                jas_list.append((float(d), gbase, ca, db))

            for d in self.distances:
                base = params[p]
                a = params[p + 1]
                bcoef = params[p + 2]
                p += 3
                post_list.append((float(d), base, a, bcoef))

            beta1 = params[p]
            p += 1
            alpha1 = params[p]
            p += 1
            alpha2 = params[p]
            p += 1
            theta_ov = params[p]
            phi_ov = params[p + 1]
            p += 2

            # 2) Pre (Fourier-modulated) single-excitation layers
            for (d, base, a, bcoef) in pre_list:
                self._apply_single_excitation_layer(d=int(d), base=base, a=a, b=bcoef)

            # 3) Jastrow density-density layers
            for (d, gbase, ca, db) in jas_list:
                self._apply_jastrow(d=int(d), base=gbase, a=ca, b=db)

            # 4) Post (Fourier-modulated) single-excitation layers
            for (d, base, a, bcoef) in post_list:
                self._apply_single_excitation_layer(d=int(d), base=base, a=a, b=bcoef)

            # 5) SU(2) exchange module (trotter / exact pairs)
            self._apply_su2_layer(beta=beta1)

            # 6) Nearest-neighbor pair hopping (XY-like)
            nn_pairs = self._pairs_at_distance(1)
            self._apply_xy_hopping(pairs=nn_pairs, angle=alpha1)

            # 7) Distance-2 and distance-3 hopping with conservative kappa scaling
            d2_pairs = self._pairs_at_distance(2)
            if d2_pairs:
                self._apply_xy_hopping(pairs=d2_pairs, angle=alpha2)
            d3_pairs = self._pairs_at_distance(3)
            if d3_pairs and self.kappa != 0.0:
                self._apply_xy_hopping(pairs=d3_pairs, angle=self.kappa * alpha2)

            # 8) Targeted occupied-virtual exchanges
            self._apply_ov_exchanges(theta_ov=theta_ov, phi_ov=phi_ov)

        # End of ansatz (no measurements here)
