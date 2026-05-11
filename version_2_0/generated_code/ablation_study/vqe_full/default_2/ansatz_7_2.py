from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMSGhybridFMv3Ansatz(BaseVQEAnsatz):
    """ASMS-Ghybrid-FM v3 (Operational Seniority Mode, Practical Hybrid Embedding & Scalable Selection Pipeline).

    Modes:
        - 'A' Seniority-zero only (default via auto for closed-shell): pair Jastrow + pair hops (NN + LR).
        - 'B' Symmetry-breaking: adds single-fermion hops and OV exchange mixers.
        - 'C' Hybrid reinterpretation: seniority-zero with an extra pair-rotation pass over OV frontier.

    Parameters per block (independent of system size except for the fixed list of distances):
        For len(distances_hop)=D:
        - Mode A: 3*D (Jastrow: g0,c,s) + 1 (alpha_nn) + 1 (alpha_lr) = 3D + 2
        - Mode B: 3*D (pre) + 3*D (Jastrow) + 1*D (post) + 1 (alpha_nn) + 1 (alpha_lr) + 2 (OV) = 7D + 4
        - Mode C: 3*D (Jastrow) + 1 (alpha_nn) + 1 (alpha_lr) + 1 (alpha_pg) = 3D + 3

    Args:
        device: device wrapper
        hamiltonian: molecular hamiltonian (only allowed getters are used)
        B (int): number of repeating blocks. Default: 2
        distances_hop (tuple[int,...]): distances for single-fermion hopping/Jastrow scheduling. Default: (1, 2)
        distances_lr (tuple[int,...]): spatial distances for long-range pair hops (excluding 1). Default: (2, 3)
        mode (str): 'auto', 'A', 'B', or 'C'. Default: 'auto'
        prepare_hf (bool): prepare Hartree-Fock reference. Default: True
        lr_scale_mode (str): scaling rule for LR pair strengths ('distance' or 'uniform'). Default: 'distance'
        even_odd (bool): use even/odd tiling for parallel-safe application. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        distances_hop: tuple[int, ...] = (1, 2),
        distances_lr: tuple[int, ...] = (2, 3),
        mode: str = "auto",
        prepare_hf: bool = True,
        lr_scale_mode: str = "distance",
        even_odd: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.n_qubits
        self.n_spatial = max(1, n_spin_orb // 2)

        ne_active = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        self.n_electrons = min(self.n_qubits, ne_active if ne_active > 0 else ne_total)

        # Hyperparameters
        self.B = max(1, int(B))
        self.distances_hop = tuple(int(d) for d in distances_hop if int(d) > 0)
        if len(self.distances_hop) == 0:
            self.distances_hop = (1,)
        # ensure lr distances exclude d=1 (handled by alpha_nn)
        self.distances_lr = tuple(sorted({int(d) for d in distances_lr if int(d) > 1}))
        if len(self.distances_lr) == 0:
            self.distances_lr = (2,)
        self.prepare_hf = bool(prepare_hf)
        self.lr_scale_mode = lr_scale_mode if lr_scale_mode in ("distance", "uniform") else "distance"
        self.even_odd = bool(even_odd)

        # Determine occupied/virtual split for OV frontier
        occ_spatial = min(self.n_spatial, max(self.n_electrons // 2, 0))
        virt_spatial = max(self.n_spatial - occ_spatial, 0)
        self.occ_spatial = occ_spatial
        self.virt_spatial = virt_spatial

        # Auto mode selection (cheap, conservative)
        if mode not in ("A", "B", "C"):
            if self.n_electrons % 2 == 0 and self.occ_spatial > 0 and self.virt_spatial > 0:
                self.mode = "A"  # closed-shell preference
            else:
                self.mode = "B"  # allow symmetry breaking if not clear closed-shell
        else:
            self.mode = mode

        # OV exchange pairs (deterministic nearest frontier mapping)
        self.exchange_pairs: list[tuple[int, int]] = []
        L = min(self.occ_spatial, self.virt_spatial)
        for t in range(L):
            o = t
            v = self.occ_spatial + t
            if v < self.n_spatial:
                self.exchange_pairs.append((o, v))

        # Precompute LR pair set and scale factors s_{pq}
        self.lr_pairs: list[tuple[int, int, float]] = []  # (p, q, scale)
        for d in self.distances_lr:
            for p in range(0, max(self.n_spatial - d, 0)):
                q = p + d
                if q < self.n_spatial:
                    if self.lr_scale_mode == "distance":
                        scale = 1.0 / float(d)
                    else:
                        scale = 1.0
                    self.lr_pairs.append((p, q, scale))

        # Count parameters
        D = len(self.distances_hop)
        if self.mode == "A":
            per_block = 3 * D + 2  # Jastrow + alpha_nn + alpha_lr
        elif self.mode == "B":
            per_block = 7 * D + 4  # pre(3D)+J(3D)+post(D)+alpha_nn+alpha_lr+theta_ov+phi_ov
        else:  # mode C
            per_block = 3 * D + 3  # Jastrow + alpha_nn + alpha_lr + alpha_pg
        self.n_params = self.B * per_block

    # ---- helpers ----
    def _w_alpha(self, i: int) -> int:
        return 2 * i

    def _w_beta(self, i: int) -> int:
        return 2 * i + 1

    def _prepare_hf(self) -> None:
        n = self.n_qubits
        bits = qml.numpy.zeros(shape=(n,), dtype=int)
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons // 2
        for i in range(min(n_alpha, self.n_spatial)):
            wa = self._w_alpha(i)
            if wa < n:
                bits[wa] = 1
        for i in range(min(n_beta, self.n_spatial)):
            wb = self._w_beta(i)
            if wb < n:
                bits[wb] = 1
        qml.BasisState(state=bits, wires=range(self.n_qubits))

    def _apply_spin_conserving_single(self, phi: float, i: int, j: int) -> None:
        qml.SingleExcitation(phi=phi, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.SingleExcitation(phi=phi, wires=[self._w_beta(i), self._w_beta(j)])

    def _apply_pair_hop(self, weight: float, p: int, q: int) -> None:
        # Pair-preserving double excitation between spatial orbitals p and q
        qml.FermionicDoubleExcitation(
            weight=weight,
            wires1=[self._w_alpha(p), self._w_beta(p)],
            wires2=[self._w_alpha(q), self._w_beta(q)],
        )

    def _apply_jastrow(self, gamma: float, wi: int, wj: int) -> None:
        # e^{-i gamma n_i n_j} up to global phase
        qml.RZ(phi=-gamma / 2.0, wires=wi)
        qml.RZ(phi=-gamma / 2.0, wires=wj)
        qml.IsingZZ(phi=gamma / 2.0, wires=[wi, wj])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-Ghybrid-FM v3 ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,)
        """
        if self.prepare_hf:
            self._prepare_hf()

        p = 0
        nsp = self.n_spatial
        D = len(self.distances_hop)

        for b in range(self.B):
            # Index helpers for this block
            # Layout by mode to align with n_params definition
            if self.mode == "B":
                # 1) Pre singles
                for d in self.distances_hop:
                    theta0 = params[p]; p += 1
                    a = params[p]; p += 1
                    c = params[p]; p += 1
                    limit = max(nsp - d, 0)
                    if self.even_odd:
                        # even sites first
                        for i in range(0, limit, 2):
                            phase = 2.0 * qml.numpy.pi * i / max(nsp, 1)
                            phi = theta0 + a * qml.numpy.cos(phase) + c * qml.numpy.sin(phase)
                            self._apply_spin_conserving_single(phi=phi, i=i, j=i + d)
                        # odd sites
                        for i in range(1, limit, 2):
                            phase = 2.0 * qml.numpy.pi * i / max(nsp, 1)
                            phi = theta0 + a * qml.numpy.cos(phase) + c * qml.numpy.sin(phase)
                            self._apply_spin_conserving_single(phi=phi, i=i, j=i + d)
                    else:
                        for i in range(limit):
                            phase = 2.0 * qml.numpy.pi * i / max(nsp, 1)
                            phi = theta0 + a * qml.numpy.cos(phase) + c * qml.numpy.sin(phase)
                            self._apply_spin_conserving_single(phi=phi, i=i, j=i + d)

            # 2) Jastrow density-density with Fourier modulation (applies in all modes)
            for d in self.distances_hop:
                g0 = params[p]; p += 1
                ac = params[p]; p += 1
                as_ = params[p]; p += 1
                limit = max(nsp - d, 0)
                for i in range(limit):
                    phase = 2.0 * qml.numpy.pi * i / max(nsp, 1)
                    gamma_id = g0 + ac * qml.numpy.cos(phase) + as_ * qml.numpy.sin(phase)
                    ia = self._w_alpha(i)
                    ib = self._w_beta(i)
                    ja = self._w_alpha(i + d)
                    jb = self._w_beta(i + d)
                    self._apply_jastrow(gamma=gamma_id, wi=ia, wj=ja)
                    self._apply_jastrow(gamma=gamma_id, wi=ia, wj=jb)
                    self._apply_jastrow(gamma=gamma_id, wi=ib, wj=ja)
                    self._apply_jastrow(gamma=gamma_id, wi=ib, wj=jb)

            if self.mode == "B":
                # 3) Post singles (global per distance)
                for d in self.distances_hop:
                    theta_post = params[p]; p += 1
                    limit = max(nsp - d, 0)
                    if self.even_odd:
                        for i in range(0, limit, 2):
                            self._apply_spin_conserving_single(phi=theta_post, i=i, j=i + d)
                        for i in range(1, limit, 2):
                            self._apply_spin_conserving_single(phi=theta_post, i=i, j=i + d)
                    else:
                        for i in range(limit):
                            self._apply_spin_conserving_single(phi=theta_post, i=i, j=i + d)

            # 4) Nearest-neighbor pair geminals (pair-preserving)
            alpha_nn = params[p]; p += 1
            if nsp > 1:
                # even-odd tiling
                for parity in (0, 1) if self.even_odd else (0,):
                    start = parity
                    stop = nsp - 1
                    step = 2 if self.even_odd else 1
                    for i in range(start, stop, step):
                        self._apply_pair_hop(weight=alpha_nn, p=i, q=i + 1)

            # 5) Long-range pair hops with scaled global amplitude
            alpha_lr = params[p]; p += 1
            for (pp, qq, scale) in self.lr_pairs:
                self._apply_pair_hop(weight=alpha_lr * scale, p=pp, q=qq)

            if self.mode == "B":
                # 6) Occupied-virtual exchange mixers (shared angles per block)
                theta_ov = params[p]; p += 1
                phi_ov = params[p]; p += 1
                for (o, v) in self.exchange_pairs:
                    qml.SingleExcitation(phi=theta_ov, wires=[self._w_alpha(o), self._w_alpha(v)])
                    qml.SingleExcitation(phi=theta_ov, wires=[self._w_beta(o), self._w_beta(v)])
                    qml.PhaseShift(phi=phi_ov, wires=self._w_alpha(v))
                    qml.PhaseShift(phi=phi_ov, wires=self._w_beta(v))

            if self.mode == "C":
                # Additional pair-Givens style rotations over OV frontier (seniority-zero)
                alpha_pg = params[p]; p += 1
                for (o, v) in self.exchange_pairs:
                    self._apply_pair_hop(weight=alpha_pg, p=o, q=v)

        return
