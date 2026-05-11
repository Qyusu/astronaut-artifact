from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMS_SU2_DualPost_FM(BaseVQEAnsatz):
    """ASMS‑SU2‑DualPost‑FM ansatz (final, optimizer‑aware & measurement/depth‑aware).

    Block structure per repetition b:
      - For d in distances: pre-exchange -> Jastrow -> post-exchange with gated harmonic modulation
      - SU(2) nearest-neighbor spin-summed exchange (Trotterized, n_t steps)
      - Pair hopping NN (alpha1), targeted d=2 (alpha2), targeted d=3 (alpha3)
      - Occupied-virtual exchange modulation matchings (K rounds)

    The circuit adapts to any number of qubits. All angles are trainable via the `params` vector.

    Args:
        device: backend device (wrapper)
        hamiltonian: MolecularHamiltonian (only allowed get_* methods are used)
        B (int, optional): number of repeated blocks. Default: 2
        distances (list[int] | None, optional): spatial distances for the mini-sandwich. If None, uses [1,2]. Default: None
        K (int, optional): number of OV matching rounds. Default: 1
        n_t (int, optional): SU(2) Trotter steps. Default: 2
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        distances: list[int] | None = None,
        K: int = 1,
        n_t: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System size (allowed API)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_spatial = max(1, self.n_qubits // 2)

        # Electron count (prefer active if available)
        ne = 0
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                ne = int(self.hamiltonian.get_electrons())
            except Exception:
                ne = 0
        self.n_elec = max(0, ne)

        # Hyperparameters
        self.B = max(1, int(B))
        self.K = max(0, int(K))
        self.n_t = max(1, int(n_t))

        if distances is None:
            D = [1, 2]
        else:
            D = sorted({int(d) for d in distances if int(d) >= 1})
        # Cap by geometry
        self.distances = [d for d in D if d <= max(1, self.n_spatial - 1)] or ([1] if self.n_spatial >= 2 else [])

        # Occupied / virtual split in spin-orbitals
        self.n_occ = max(0, min(self.n_qubits, self.n_elec))
        self.n_virt = max(0, self.n_qubits - self.n_occ)
        self.ov_L = 0 if self.K == 0 else min(self.n_occ, self.n_virt)

        # Parameter count per block
        # per block: |D| (theta_pre) + |D| (gamma) + 3|D| (theta_post, a_d, b_d) + 1 (g) + 4 (beta1, alpha1, alpha2, alpha3) + 2*K*L (OV exch)
        per_block = 5 * len(self.distances) + 5 + (2 * self.K * self.ov_L)
        self._n_params_per_block = per_block
        self.n_params = self.B * self._n_params_per_block

    # ---------- helpers ----------
    def _hf_state(self):
        occ = self.n_occ
        state = qml.numpy.zeros(self.n_qubits, dtype=int)
        if occ > 0:
            state[:occ] = 1
        return state

    def _sp_orb(self, i: int) -> tuple[int, int]:
        # interleaved ordering (i_alpha, i_beta)
        return 2 * i, 2 * i + 1

    def _apply_exchange_single(self, angle: float, p: int, q: int) -> None:
        qml.FermionicSingleExcitation(weight=angle, wires=[p, q])

    def _apply_pair_hop(self, angle: float, i: int, j: int) -> None:
        ia, ib = self._sp_orb(i)
        ja, jb = self._sp_orb(j)
        qml.FermionicDoubleExcitation(weight=angle, wires1=[ia, ib], wires2=[ja, jb])

    def _apply_jastrow(self, gamma: float, i: int, j: int) -> None:
        ia, ib = self._sp_orb(i)
        ja, jb = self._sp_orb(j)
        for p, q in [(ia, ja), (ia, jb), (ib, ja), (ib, jb)]:
            # exp{-i gamma/4 (I - Z_p - Z_q + Z_p Z_q)} up to global phase
            qml.RZ(phi=-gamma / 2.0, wires=p)
            qml.RZ(phi=-gamma / 2.0, wires=q)
            qml.IsingZZ(phi=gamma / 2.0, wires=[p, q])

    def _su2_trot_layer(self, beta: float) -> None:
        # Spin-summed nearest-neighbor exchange (alpha+beta channels tied)
        Nsp = self.n_spatial
        for i in range(0, max(0, Nsp - 1)):
            a0, b0 = 2 * i, 2 * (i + 1)
            a1, b1 = 2 * i + 1, 2 * (i + 1) + 1
            self._apply_exchange_single(angle=beta, p=a0, q=b0)
            self._apply_exchange_single(angle=beta, p=a1, q=b1)

    def _ov_matchings(self) -> list[list[tuple[int, int]]]:
        if self.K == 0 or self.ov_L == 0:
            return []
        occ = list(range(self.n_occ))
        virt = list(range(self.n_occ, self.n_qubits))
        msets: list[list[tuple[int, int]]] = []
        for m in range(self.K):
            pairs = []
            for t in range(self.ov_L):
                o = occ[t]
                v = virt[(t + m) % len(virt)]
                pairs.append((o, v))
            msets.append(pairs)
        return msets

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS‑SU2‑DualPost‑FM ansatz.

        params layout per block b:
          [ theta_pre[d]*|D|, gamma[d]*|D|, (theta_post[d], a_d, b_d)*|D|, g, beta1, alpha1, alpha2, alpha3, (theta_ov, phi_ov)*K*L ]
        """
        # Prepare HF reference
        qml.BasisState(state=self._hf_state(), wires=range(self.n_qubits))

        Nsp = self.n_spatial
        D = self.distances
        matchings = self._ov_matchings()

        idx = 0
        for _ in range(self.B):
            # 1) Pre-exchange per distance
            theta_pre = {}
            for d in D:
                if Nsp - d <= 0:
                    theta_pre[d] = 0.0
                    idx += 1
                    continue
                t = params[idx]
                theta_pre[d] = t
                idx += 1
                for i in range(0, Nsp - d):
                    p, q = 2 * i, 2 * (i + d)
                    self._apply_exchange_single(angle=t, p=p, q=q)
                    p, q = 2 * i + 1, 2 * (i + d) + 1
                    self._apply_exchange_single(angle=t, p=p, q=q)

            # 2) Jastrow per distance
            for d in D:
                gmd = params[idx]
                idx += 1
                for i in range(0, max(0, Nsp - d)):
                    self._apply_jastrow(gamma=gmd, i=i, j=i + d)

            # 3) Post-exchange with gated harmonic modulation
            post_pack = {}
            for d in D:
                th = params[idx]
                a_d = params[idx + 1]
                b_d = params[idx + 2]
                post_pack[d] = (th, a_d, b_d)
                idx += 3
            g_gate = params[idx]
            idx += 1
            for d in D:
                base, a_d, b_d = post_pack[d]
                # phase offset: even d -> 0.5, odd d -> 0.0 (default gating pattern)
                delta = 0.5 if (d % 2 == 0) else 0.0
                for i in range(0, max(0, Nsp - d)):
                    phase = 2.0 * qml.numpy.pi * ((i + delta) / max(1, Nsp))
                    mod = a_d * qml.numpy.cos(phase) + b_d * qml.numpy.sin(phase)
                    angle = base + g_gate * mod
                    # alpha and beta channels
                    p, q = 2 * i, 2 * (i + d)
                    self._apply_exchange_single(angle=angle, p=p, q=q)
                    p, q = 2 * i + 1, 2 * (i + d) + 1
                    self._apply_exchange_single(angle=angle, p=p, q=q)

            # 4) SU(2) spin-summed NN exchange (Trotterized)
            beta1 = params[idx]
            idx += 1
            step = beta1 / float(self.n_t)
            for _t in range(self.n_t):
                self._su2_trot_layer(beta=step)

            # 5) NN pair hopping
            alpha1 = params[idx]
            idx += 1
            for i in range(0, max(0, Nsp - 1)):
                self._apply_pair_hop(angle=alpha1, i=i, j=i + 1)

            # 6) Targeted pair transport d=2 and d=3
            alpha2 = params[idx]
            idx += 1
            if Nsp >= 3:
                for i in range(0, Nsp - 2):
                    self._apply_pair_hop(angle=alpha2, i=i, j=i + 2)
            alpha3 = params[idx]
            idx += 1
            if Nsp >= 4:
                for i in range(0, Nsp - 3):
                    self._apply_pair_hop(angle=alpha3, i=i, j=i + 3)

            # 7) OV exchange modulation (K rounds, L pairs each)
            if len(matchings) > 0:
                for pairs in matchings:
                    for (o, v) in pairs:
                        theta_ov = params[idx]
                        phi_ov = params[idx + 1]
                        idx += 2
                        qml.RZ(phi=phi_ov, wires=o)
                        qml.RZ(phi=-phi_ov, wires=v)
                        qml.FermionicSingleExcitation(weight=theta_ov, wires=[o, v])

        # No measurements here