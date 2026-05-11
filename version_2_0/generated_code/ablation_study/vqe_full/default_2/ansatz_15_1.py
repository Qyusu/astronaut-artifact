from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class ASMS_SU2_kTgt_PostFM_CorePlus(BaseVQEAnsatz):
    """ASMS-SU2-κTgt-PostFM Core+ (spin-safe, graph-selected).

    This ansatz implements the Round-2 ASMS mini-sandwich core with:
      - spin-summed exchange layers at selected spatial distances d∈D (pre/post),
      - Jastrow density couplings across distances,
      - a nearest-neighbor SU(2)-scalar orbital rotation layer,
      - seniority-zero pair transport (d=1 dimerized and targeted d=2,3),
      - a sparse occupied-virtual (OV) mixer.

    All hyperparameters have deterministic defaults derived from the Hamiltonian.
    The circuit is qubit-count agnostic and adapts to the provided Hamiltonian.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (use only its get_* methods)
        blocks (int, optional): number of macro blocks B. Default 2
        distances (Optional[List[int]]): spatial distance set D. Default [1, 2, 3]
        k_edge (int, optional): OV edges per occupied spatial orbital. Default 3
        f_fill (Optional[float]): approximate occupied spatial fraction in [0,1].
            If None (default), computed from electrons/(2*N_sp).
        use_active_space (bool): if True, use active-electron/orbital counts when available.
            Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        distances: Optional[List[int]] = None,
        k_edge: int = 3,
        f_fill: Optional[float] = None,
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # qubit and orbital counts
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        spin_orb_all = self.hamiltonian.get_active_spin_orbitals() if use_active_space else 0
        if not isinstance(spin_orb_all, int) or spin_orb_all <= 0:
            spin_orb_all = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orb: int = int(spin_orb_all)
        # fallback consistency with device: trust n_qubits for actual wire count
        if self.n_spin_orb != self.n_qubits:
            self.n_spin_orb = self.n_qubits
        self.n_sp: int = max(1, self.n_spin_orb // 2)  # spatial orbitals

        # electrons
        ne_act = self.hamiltonian.get_active_electrons() if use_active_space else 0
        if not isinstance(ne_act, int) or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_elec: int = int(ne_act)

        # hyperparameters
        self.blocks: int = max(1, int(blocks))
        D_default = [1, 2, 3]
        D_in = D_default if distances is None else list(distances)
        # keep valid distances only
        self.D: List[int] = sorted({d for d in D_in if isinstance(d, int) and 1 <= d <= max(1, self.n_sp - 1)})
        if len(self.D) == 0:
            self.D = [1] if self.n_sp > 1 else [1]
        self.mods_D: List[int] = sorted(set(self.D).intersection({1, 2}))

        self.k_edge: int = max(0, int(k_edge))
        if f_fill is None:
            # closed-shell proxy from Hamiltonian
            denom = max(1, 2 * self.n_sp)
            f_auto = float(self.n_elec) / float(denom)
            f_auto = min(1.0, max(0.0, f_auto))
            self.f_fill: float = f_auto
        else:
            self.f_fill = float(min(1.0, max(0.0, f_fill)))

        # occupied count (spatial)
        self.n_occ_sp: int = int(round(self.f_fill * self.n_sp))
        self.n_occ_sp = min(self.n_sp, max(0, self.n_occ_sp))
        self.n_virt_sp: int = max(0, self.n_sp - self.n_occ_sp)

        # deterministic OV edge set
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges(
            n_occ=self.n_occ_sp, n_virt=self.n_virt_sp, k_edge=self.k_edge
        )
        self.E_OV: int = len(self.ov_edges)

        # targeted pair sets for d=2 and d=3 (graph-selected, sparse, deterministic)
        self.S2: List[Tuple[int, int]] = [(i, i + 2) for i in range(0, max(0, self.n_sp - 2), 2)]
        self.S3: List[Tuple[int, int]] = [(i, i + 3) for i in range(0, max(0, self.n_sp - 3), 3)]

        # total parameter count per block and overall
        # M_block = 3|D| (pre, jastrow, post) + 2|mods_D| (a_d,b_d) + 1 (SU2) + 4 (pair) + 2E_OV
        self.M_block: int = 3 * len(self.D) + 2 * len(self.mods_D) + 1 + 4 + 2 * self.E_OV
        self.n_params: int = self.blocks * self.M_block

    # -------------------- helper utilities --------------------
    def _a(self, i_sp: int) -> int:
        """Alpha wire for spatial orbital index."""
        return 2 * i_sp

    def _b(self, i_sp: int) -> int:
        """Beta wire for spatial orbital index."""
        return 2 * i_sp + 1

    def _pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        return [(i, i + d) for i in range(0, max(0, self.n_sp - d))]

    def _build_ov_edges(self, n_occ: int, n_virt: int, k_edge: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n_occ <= 0 or n_virt <= 0 or k_edge <= 0:
            return edges
        # occupied indices [0, n_occ-1], virtual indices [n_occ, n_sp-1]
        # deterministic mapping: for each occupied o, connect to k_edge virtuals in a round-robin pattern
        for o in range(n_occ):
            for t in range(k_edge):
                v_local = (o * k_edge + t) % n_virt
                v = n_occ + v_local
                edges.append((o, v))
        # deduplicate just in case
        edges = sorted(list({(min(o, v), max(o, v)) for (o, v) in edges}))
        return edges

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-SU2-κTgt-PostFM Core+ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): 1-D tensor of shape (n_params,)
        """
        qnp = qml.numpy
        # Hartree-Fock reference state (deterministic interleaved alpha-beta JW ordering)
        # Fill first n_elec spin orbitals.
        n_fill = int(min(self.n_elec, self.n_qubits))
        hf_bits = qnp.zeros(self.n_qubits, dtype=int)
        if n_fill > 0:
            hf_bits = hf_bits.at[:n_fill].set(1) if hasattr(hf_bits, "at") else qnp.array([1] * n_fill + [0] * (self.n_qubits - n_fill))
        qml.BasisState(state=hf_bits, wires=range(self.n_qubits))

        idx = 0
        two_pi_over_N = (2.0 * math.pi) / float(max(1, self.n_sp))

        for b in range(self.blocks):
            # 1) exchange pre per distance
            theta_pre = {}
            for d in self.D:
                theta_pre[d] = params[idx]
                idx += 1

            # 2) jastrow per distance
            gamma = {}
            for d in self.D:
                gamma[d] = params[idx]
                idx += 1

            # 3) exchange post base per distance
            theta_post_base = {}
            for d in self.D:
                theta_post_base[d] = params[idx]
                idx += 1

            # 4) post Fourier modulation parameters (only for d in {1,2} ∩ D)
            a_d = {}
            b_d = {}
            for d in self.mods_D:
                a_d[d] = params[idx]
                idx += 1
            for d in self.mods_D:
                b_d[d] = params[idx]
                idx += 1

            # 5) SU(2) scalar nearest-neighbor orbital rotation param
            beta = params[idx]
            idx += 1

            # 6) seniority-zero pair params
            alpha1_e = params[idx]
            alpha1_o = params[idx + 1]
            alpha2 = params[idx + 2]
            kappa = params[idx + 3]
            idx += 4

            # 7) OV mixer params (two per edge)
            ov_theta: List[float] = []
            ov_phi: List[float] = []
            for _ in range(self.E_OV):
                ov_theta.append(params[idx])
                ov_phi.append(params[idx + 1])
                idx += 2

            # ---- apply layers in the ASMS mini-sandwich order ----
            # distance-sliced pre-exchange, jastrow, post-exchange
            for d in self.D:
                pairs = self._pairs_at_distance(d)
                tpre = theta_pre[d]
                g = gamma[d]
                tpost_base = theta_post_base[d]
                use_mod = d in self.mods_D
                a_param = a_d[d] if use_mod else 0.0
                b_param = b_d[d] if use_mod else 0.0

                for (i, j) in pairs:
                    ia, ib = self._a(i), self._b(i)
                    ja, jb = self._a(j), self._b(j)

                    # pre exchange: exp(-i tpre (XX+YY)/2) per spin channel
                    # Trotterized as PauliRot(XX, tpre) then PauliRot(YY, tpre)
                    for (p, q) in ((ia, ja), (ib, jb)):
                        qml.PauliRot(theta=tpre, pauli_word="XX", wires=[p, q])
                        qml.PauliRot(theta=tpre, pauli_word="YY", wires=[p, q])

                    # Jastrow: exp(-i g n_i n_j) with n_i = n_{iα}+n_{iβ}, n_j likewise
                    # Factorizes into four commuting two-qubit number-number terms
                    for p in (ia, ib):
                        for q in (ja, jb):
                            # exp(i g/4 Z) -> RZ(-g/2)
                            qml.RZ(phi=-0.5 * g, wires=p)
                            qml.RZ(phi=-0.5 * g, wires=q)
                            # exp(-i g/4 ZZ)
                            qml.PauliRot(theta=0.5 * g, pauli_word="ZZ", wires=[p, q])

                    # post exchange with Fourier modulation on index i if enabled
                    tpost = tpost_base
                    if use_mod:
                        c = math.cos(two_pi_over_N * i)
                        s = math.sin(two_pi_over_N * i)
                        tpost = tpost_base + a_param * c + b_param * s

                    for (p, q) in ((ia, ja), (ib, jb)):
                        qml.PauliRot(theta=tpost, pauli_word="XX", wires=[p, q])
                        qml.PauliRot(theta=tpost, pauli_word="YY", wires=[p, q])

            # SU(2)-scalar nearest-neighbor orbital rotation layer
            for i in range(0, max(0, self.n_sp - 1)):
                wires4 = [self._a(i), self._b(i), self._a(i + 1), self._b(i + 1)]
                qml.OrbitalRotation(phi=beta, wires=wires4)

            # seniority-zero pair transport
            # d=1 dimerized (even and odd bonds get different angles)
            for i in range(0, max(0, self.n_sp - 1), 2):
                wires4 = [self._a(i), self._b(i), self._a(i + 1), self._b(i + 1)]
                qml.DoubleExcitation(phi=alpha1_e, wires=wires4)
            for i in range(1, max(0, self.n_sp - 1), 2):
                wires4 = [self._a(i), self._b(i), self._a(i + 1), self._b(i + 1)]
                qml.DoubleExcitation(phi=alpha1_o, wires=wires4)

            # targeted pairs d=2 and d=3
            for (i, j) in self.S2:
                wires4 = [self._a(i), self._b(i), self._a(j), self._b(j)]
                qml.DoubleExcitation(phi=alpha2, wires=wires4)
            for (i, j) in self.S3:
                wires4 = [self._a(i), self._b(i), self._a(j), self._b(j)]
                qml.DoubleExcitation(phi=kappa * alpha2, wires=wires4)

            # sparse OV mixer (spin-summed single-excitation with Z-phase modulation)
            for e_idx, (o, v) in enumerate(self.ov_edges):
                th = ov_theta[e_idx] if e_idx < len(ov_theta) else 0.0
                ph = ov_phi[e_idx] if e_idx < len(ov_phi) else 0.0
                # single-excitation on both spin channels
                qml.SingleExcitation(phi=th, wires=[self._a(o), self._a(v)])
                qml.SingleExcitation(phi=th, wires=[self._b(o), self._b(v)])
                # diagonal Z-bias: +phi on virtuals, -phi on occupieds (both spins)
                qml.RZ(phi=ph, wires=self._a(v))
                qml.RZ(phi=ph, wires=self._b(v))
                qml.RZ(phi=-ph, wires=self._a(o))
                qml.RZ(phi=-ph, wires=self._b(o))

        # end of circuit
        return None
