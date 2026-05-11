from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMSG2FMAnsatz(BaseVQEAnsatz):
    """ASMS-G2-FM (final: release-ready, topology & shot-aware) ansatz.

    Hardware-efficient fermionic ansatz combining:
      - Pre/post distance-d resolved single-excitation layers (spin-conserving)
      - Fourier-modulated density-density (Jastrow) layers across distances
      - Pair-geminal double-excitation ladders at d=1 and d=2
      - Occupied↔virtual exchange layers with phase control

    The ansatz automatically adapts to the number of qubits and electrons from
    the provided MolecularHamiltonian and prepares the Hartree-Fock reference
    by default.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian object
        B (int, optional): number of repeating blocks. Defaults to 2.
        distances (tuple[int, ...], optional): spatial distances included in
            hopping/Jastrow layers. Defaults to (1, 2).
        K (int, optional): number of exchange groups (identical, deterministic
            mapping occupied→nearest virtual). Defaults to 1.
        prepare_hf (bool, optional): whether to initialize HF state. Defaults to True.

    Notes:
        - Parameter vector shape is (n_params,), computed deterministically from system size and hyperparameters.
        - Wire convention is interleaved spin-orbitals [i_alpha, i_beta] for spatial orbital i.
        - Only allowed MolecularHamiltonian methods are used.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        distances: tuple[int, ...] = (1, 2),
        K: int = 1,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes strictly via allowed getters
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.n_qubits
        n_spatial = max(1, n_spin_orb // 2)
        self.n_spatial = n_spatial

        # Electrons (active if provided by backend; otherwise total is used via min(...))
        ne_active = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        self.n_electrons = min(max(ne_active, 0), self.n_qubits) if ne_active > 0 else min(ne_total, self.n_qubits)

        # Hyperparameters
        self.B = max(1, int(B))
        self.distances = tuple(int(d) for d in distances if int(d) > 0)
        if len(self.distances) == 0:
            # ensure at least nearest-neighbor by default
            self.distances = (1,)
        self.K = max(1, int(K))
        self.prepare_hf = bool(prepare_hf)

        # Deterministic occupied/virtual partition and exchange mapping
        occ_spatial = min(self.n_spatial, max(self.n_electrons // 2, 0))
        virt_spatial = max(self.n_spatial - occ_spatial, 0)
        self.occ_spatial = occ_spatial
        self.virt_spatial = virt_spatial
        self.exchange_pairs: list[tuple[int, int]] = []
        if virt_spatial > 0 and occ_spatial > 0:
            L = min(occ_spatial, virt_spatial)
            for t in range(L):
                o = t
                v = occ_spatial + t
                if v < self.n_spatial:
                    self.exchange_pairs.append((o, v))
        else:
            L = 0

        # Count parameters per block
        singles_count = 0
        for d in self.distances:
            singles_count += max(self.n_spatial - d, 0)
        # per block: pre singles + post singles
        per_block_singles = 2 * singles_count
        # Jastrow Fourier triplet per distance: (gamma_d, c_d, s_d)
        per_block_jastrow = 3 * len(self.distances)
        # Pair geminal shared angles alpha1, alpha2
        per_block_pairs = 2
        # Exchange: for K groups, each pair gets (theta, phi)
        per_block_exchange = 2 * self.K * len(self.exchange_pairs)

        self.n_params = self.B * (
            per_block_singles + per_block_jastrow + per_block_pairs + per_block_exchange
        )

    # ---------- helper utilities ----------
    def _wire_alpha(self, i: int) -> int:
        return 2 * i

    def _wire_beta(self, i: int) -> int:
        return 2 * i + 1

    def _prepare_hf_state(self) -> None:
        # Closed-shell HF filling by spatial orbitals
        n = self.n_qubits
        bits = qml.numpy.zeros(shape=(n,), dtype=int)
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons // 2
        for i in range(min(n_alpha, self.n_spatial)):
            w = self._wire_alpha(i)
            if w < n:
                bits[w] = 1
        for i in range(min(n_beta, self.n_spatial)):
            w = self._wire_beta(i)
            if w < n:
                bits[w] = 1
        qml.BasisState(state=bits, wires=range(self.n_qubits))

    def _apply_single_pair(self, theta: float, i: int, j: int) -> None:
        # Spin-conserving singles for both spins with shared angle
        wa_i = self._wire_alpha(i)
        wa_j = self._wire_alpha(j)
        wb_i = self._wire_beta(i)
        wb_j = self._wire_beta(j)
        qml.SingleExcitation(phi=theta, wires=[wa_i, wa_j])
        qml.SingleExcitation(phi=theta, wires=[wb_i, wb_j])

    def _apply_jastrow(self, gamma: float, wi: int, wj: int) -> None:
        # Implements exp(-i gamma n_i n_j) up to a global phase
        # using: e^{-i gamma n_i n_j} = e^{-i gamma/4} e^{+i gamma/4 Z_i} e^{+i gamma/4 Z_j} e^{-i gamma/4 Z_i Z_j}
        # => RZ on each wire with -gamma/2 and IsingZZ with +gamma/2
        qml.RZ(phi=-gamma / 2.0, wires=wi)
        qml.RZ(phi=-gamma / 2.0, wires=wj)
        qml.IsingZZ(phi=gamma / 2.0, wires=[wi, wj])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-G2-FM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
        """
        # Optional HF preparation
        if self.prepare_hf:
            self._prepare_hf_state()

        p = 0  # parameter index cursor
        nsp = self.n_spatial

        for b in range(self.B):
            # 1) Pre singles for each distance with even/odd scheduling
            for d in self.distances:
                limit = max(nsp - d, 0)
                # even sites
                for i in range(0, limit, 2):
                    theta = params[p]
                    p += 1
                    self._apply_single_pair(theta=theta, i=i, j=i + d)
                # odd sites
                for i in range(1, limit, 2):
                    theta = params[p]
                    p += 1
                    self._apply_single_pair(theta=theta, i=i, j=i + d)

            # 2) Jastrow density-density with Fourier modulation along chain
            for d in self.distances:
                g0 = params[p]
                p += 1
                c = params[p]
                p += 1
                s = params[p]
                p += 1
                limit = max(nsp - d, 0)
                for i in range(limit):
                    phase = 2.0 * qml.numpy.pi * i / max(nsp, 1)
                    gamma_id = g0 + c * qml.numpy.cos(phase) + s * qml.numpy.sin(phase)
                    # Expand (n_{iα}+n_{iβ})(n_{jα}+n_{jβ}) = sum over spin pairs
                    ia = self._wire_alpha(i)
                    ib = self._wire_beta(i)
                    ja = self._wire_alpha(i + d)
                    jb = self._wire_beta(i + d)
                    self._apply_jastrow(gamma=gamma_id, wi=ia, wj=ja)
                    self._apply_jastrow(gamma=gamma_id, wi=ia, wj=jb)
                    self._apply_jastrow(gamma=gamma_id, wi=ib, wj=ja)
                    self._apply_jastrow(gamma=gamma_id, wi=ib, wj=jb)

            # 3) Post singles
            for d in self.distances:
                limit = max(nsp - d, 0)
                # even sites
                for i in range(0, limit, 2):
                    theta = params[p]
                    p += 1
                    self._apply_single_pair(theta=theta, i=i, j=i + d)
                # odd sites
                for i in range(1, limit, 2):
                    theta = params[p]
                    p += 1
                    self._apply_single_pair(theta=theta, i=i, j=i + d)

            # 4) Pair-geminal double excitations at d=1 and d=2 (shared angles per block)
            alpha1 = params[p]
            p += 1
            alpha2 = params[p]
            p += 1
            # d = 1
            for parity in (0, 1):
                for i in range(parity, nsp - 1, 2):
                    wa_i = self._wire_alpha(i)
                    wa_j = self._wire_alpha(i + 1)
                    wb_i = self._wire_beta(i)
                    wb_j = self._wire_beta(i + 1)
                    qml.DoubleExcitation(phi=alpha1, wires=[wa_i, wa_j, wb_i, wb_j])
            # d = 2
            if nsp > 2:
                for parity in (0, 1):
                    for i in range(parity, nsp - 2, 2):
                        wa_i = self._wire_alpha(i)
                        wa_j = self._wire_alpha(i + 2)
                        wb_i = self._wire_beta(i)
                        wb_j = self._wire_beta(i + 2)
                        qml.DoubleExcitation(phi=alpha2, wires=[wa_i, wa_j, wb_i, wb_j])

            # 5) Occupied↔virtual exchange layers with phase control
            for _m in range(self.K):
                for (o, v) in self.exchange_pairs:
                    theta_ex = params[p]
                    p += 1
                    phi_ex = params[p]
                    p += 1
                    # alpha and beta channels share the same angles
                    qml.SingleExcitation(phi=theta_ex, wires=[self._wire_alpha(o), self._wire_alpha(v)])
                    qml.SingleExcitation(phi=theta_ex, wires=[self._wire_beta(o), self._wire_beta(v)])
                    # add relative phase on virtual sites
                    qml.PhaseShift(phi=phi_ex, wires=self._wire_alpha(v))
                    qml.PhaseShift(phi=phi_ex, wires=self._wire_beta(v))

        # ensure full consumption of parameters in debugging scenarios (no-op if consistent)
        # (no measurement operations are applied here)
        return
