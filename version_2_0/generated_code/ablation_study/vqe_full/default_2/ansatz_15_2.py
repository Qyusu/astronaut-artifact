from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Suppress NumPy 2.0 deprecation warning originating from upstream array wrappers
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class ASMS_SU2_PostFM_kTgt_Lite_Production(BaseVQEAnsatz):
    """ASMS-SU2-PostFM-κTgt Lite — Production-ready.

    Spin-safe, distance-sliced exchange + Jastrow + SU(2) template, with
    Fourier-modulated post-exchange, targeted seniority-zero pairs (κ-scaled),
    and a sparse OV mixer. Circuit adapts automatically to the Hamiltonian size.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        blocks (int): number of macro blocks B. Default 2
        distances (Optional[List[int]]): spatial distances D for exchange/Jastrow. Default [1, 2, 3]
        k_edge (int): OV edges per occupied spatial orbital (sparse mixer). Default 3
        f_fill (Optional[float]): approximate occupied spatial fraction. Default None
            (auto from electrons/(2*N_sp)). Clipped to [0,1].
        kappa_scale (float): κ factor for targeted d=3 pair transport. Default 0.75
        use_active_space (bool): prefer active-space counts when available. Default True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        distances: Optional[List[int]] = None,
        k_edge: int = 3,
        f_fill: Optional[float] = None,
        kappa_scale: float = 0.75,
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # wires/qubits/spatial orbitals
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_so = self.hamiltonian.get_active_spin_orbitals() if use_active_space else 0
        if not isinstance(n_so, int) or n_so <= 0:
            n_so = int(self.hamiltonian.get_spin_orbitals())
        if n_so != self.n_qubits:
            n_so = self.n_qubits
        self.n_spin_orb: int = int(n_so)
        self.n_sp: int = max(1, self.n_spin_orb // 2)

        # electrons and filling
        ne = self.hamiltonian.get_active_electrons() if use_active_space else 0
        if not isinstance(ne, int) or ne <= 0:
            ne = int(self.hamiltonian.get_electrons())
        self.n_elec: int = int(ne)

        self.blocks: int = max(1, int(blocks))

        D_default = [1, 2, 3]
        D_in = D_default if distances is None else list(distances)
        self.D: List[int] = sorted({d for d in D_in if isinstance(d, int) and 1 <= d <= max(1, self.n_sp - 1)})
        if len(self.D) == 0:
            self.D = [1] if self.n_sp > 1 else [1]
        self.mods_D: List[int] = sorted(set(self.D).intersection({1, 2}))

        self.k_edge: int = max(0, int(k_edge))
        self.kappa_scale: float = float(kappa_scale)

        if f_fill is None:
            denom = max(1, 2 * self.n_sp)
            f_auto = float(self.n_elec) / float(denom)
            self.f_fill: float = float(min(1.0, max(0.0, f_auto)))
        else:
            self.f_fill = float(min(1.0, max(0.0, f_fill)))

        # occupied / virtual spatial counts
        self.n_occ_sp: int = int(round(self.f_fill * self.n_sp))
        self.n_occ_sp = min(self.n_sp, max(0, self.n_occ_sp))
        self.n_virt_sp: int = max(0, self.n_sp - self.n_occ_sp)

        # build sparse OV edges deterministically (round-robin to top-k virtuals per occupied)
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges(
            n_occ=self.n_occ_sp, n_virt=self.n_virt_sp, k_edge=self.k_edge
        )
        self.E_OV: int = len(self.ov_edges)

        # targeted pair sets (sparse) for d=2 and d=3
        self.S2: List[Tuple[int, int]] = [(i, i + 2) for i in range(0, max(0, self.n_sp - 2), 2)]
        self.S3: List[Tuple[int, int]] = [(i, i + 3) for i in range(0, max(0, self.n_sp - 3), 3)]

        # parameter count per block (Lite):
        # pre: |D|, jastrow: |D|, post base: |D|, PostFM mods: 2*|mods_D|, SU2: 1, pair scalar: 1, OV: E_OV
        self.M_block: int = 3 * len(self.D) + 2 * len(self.mods_D) + 1 + 1 + self.E_OV
        self.n_params: int = self.blocks * self.M_block

    # ------------ helpers ------------
    def _a(self, i_sp: int) -> int:
        return 2 * i_sp

    def _b(self, i_sp: int) -> int:
        return 2 * i_sp + 1

    def _pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        return [(i, i + d) for i in range(0, max(0, self.n_sp - d))]

    def _build_ov_edges(self, n_occ: int, n_virt: int, k_edge: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n_occ <= 0 or n_virt <= 0 or k_edge <= 0:
            return edges
        for o in range(n_occ):
            for t in range(k_edge):
                v_local = (o * k_edge + t) % n_virt
                v = n_occ + v_local
                edges.append((o, v))
        edges = sorted(list({(min(o, v), max(o, v)) for (o, v) in edges}))
        return edges

    # ------------ circuit ------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """ASMS-SU2-PostFM-κTgt Lite circuit.

        Args:
            params: 1-D array of length self.n_params
        """
        # Prepare Hartree-Fock state with interleaved alpha-beta JW ordering
        n_fill = int(min(self.n_elec, self.n_qubits))
        hf_list = [1] * n_fill + [0] * (self.n_qubits - n_fill)
        qml.BasisState(state=qml.numpy.array(hf_list, dtype=int), wires=range(self.n_qubits))

        idx = 0
        two_pi_over_N = (2.0 * math.pi) / float(max(1, self.n_sp))

        for _b in range(self.blocks):
            # parameters per block
            theta_pre = {}
            for d in self.D:
                theta_pre[d] = params[idx]
                idx += 1
            gamma = {}
            for d in self.D:
                gamma[d] = params[idx]
                idx += 1
            theta_post_base = {}
            for d in self.D:
                theta_post_base[d] = params[idx]
                idx += 1
            a_d = {}
            b_d = {}
            for d in self.mods_D:
                a_d[d] = params[idx]
                idx += 1
            for d in self.mods_D:
                b_d[d] = params[idx]
                idx += 1
            beta1 = params[idx]
            idx += 1
            alpha_pairs = params[idx]
            idx += 1
            ov_theta: List[float] = []
            for _ in range(self.E_OV):
                ov_theta.append(params[idx])
                idx += 1

            # distance-sliced sandwich: pre-exchange, jastrow, post-exchange (with PostFM)
            for d in self.D:
                pairs = self._pairs_at_distance(d)
                tpre = theta_pre[d]
                g = gamma[d]
                tpost_base = theta_post_base[d]
                use_mod = d in self.mods_D
                a_par = a_d[d] if use_mod else 0.0
                b_par = b_d[d] if use_mod else 0.0

                for (i, j) in pairs:
                    ia, ib = self._a(i), self._b(i)
                    ja, jb = self._a(j), self._b(j)

                    # pre exchange (spin-summed; apply to α and β separately)
                    for (p, q) in ((ia, ja), (ib, jb)):
                        qml.PauliRot(tpre, wires=[p, q], pauli_word="XX")
                        qml.PauliRot(tpre, wires=[p, q], pauli_word="YY")

                    # Jastrow: exp(-i g n_i n_j) using ZZ + Z terms on all spin pairs
                    for p in (ia, ib):
                        for q in (ja, jb):
                            qml.RZ(-0.5 * g, wires=p)
                            qml.RZ(-0.5 * g, wires=q)
                            qml.PauliRot(0.5 * g, wires=[p, q], pauli_word="ZZ")

                    # post exchange with Fourier modulation on site i
                    tpost = tpost_base
                    if use_mod:
                        c = qml.numpy.cos(two_pi_over_N * float(i))
                        s = qml.numpy.sin(two_pi_over_N * float(i))
                        tpost = tpost_base + a_par * c + b_par * s
                    for (p, q) in ((ia, ja), (ib, jb)):
                        qml.PauliRot(tpost, wires=[p, q], pauli_word="XX")
                        qml.PauliRot(tpost, wires=[p, q], pauli_word="YY")

            # SU(2) template layer on nearest neighbors via OrbitalRotation (exact spin-adapted)
            for i in range(0, max(0, self.n_sp - 1)):
                qml.OrbitalRotation(beta1, wires=[self._a(i), self._b(i), self._a(i + 1), self._b(i + 1)])

            # Seniority-zero pair transport: d=2 with alpha_pairs, d=3 with κ * alpha_pairs
            for (i, j) in self.S2:
                qml.DoubleExcitation(alpha_pairs, wires=[self._a(i), self._b(i), self._a(j), self._b(j)])
            for (i, j) in self.S3:
                qml.DoubleExcitation(
                    self.kappa_scale * alpha_pairs,
                    wires=[self._a(i), self._b(i), self._a(j), self._b(j)],
                )

            # Sparse OV mixer: spin-summed single-excitation per retained edge
            for e_idx, (o, v) in enumerate(self.ov_edges):
                th = ov_theta[e_idx] if e_idx < len(ov_theta) else 0.0
                qml.SingleExcitation(th, wires=[self._a(o), self._a(v)])
                qml.SingleExcitation(th, wires=[self._b(o), self._b(v)])

        return None
