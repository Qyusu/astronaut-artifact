from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PD_CAS_iSAG_R2_LRJ(BaseVQEAnsatz):
    """PD-CAS-iSAG-R2-LRJ ansatz (resource-hardened, LR-adaptive & mapping-explicit).

    This implementation follows the idea's structure while keeping the circuit independent
    of the number of qubits. It prepares the HF state, applies a CAS(2,2) micro-block
    around HOMO/LUMO, spin-adapted Gaussian local and range-2 matchgates, a pair-double
    primitive, an LR-adaptive low-rank Jastrow block with partial variational mixing,
    and a residual nearest-neighbor Jastrow edge set.

    Hyperparameters are set with conservative, accuracy-oriented defaults. No measurement
    operations are included; only state preparation and parametrized unitaries are defined.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        lr_tau_F (float, optional): target retained Frobenius norm fraction for LR block. Default 0.95.
        lr_r_max (int, optional): maximum LR rank. Default 3.
        lr_rank (Optional[int], optional): if provided, override adaptive policy and use this rank.
        lr_degree (int, optional): pruning control d_J; pairs per mode ~ min(ceil(M*d_J/2), 4M). Default 3.
        partially_variational_lr (bool, optional): enable mixing angles for LR vectors. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        lr_tau_F: float = 0.95,
        lr_r_max: int = 3,
        lr_rank: Optional[int] = None,
        lr_degree: int = 3,
        partially_variational_lr: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # electrons (prefer active when available)
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        self.nelec = max(0, min(nelec, self.n_qubits))

        # spatial orbitals count assumption (interleaved spin ordering)
        self.M = max(1, self.n_qubits // 2)

        # LR-adaptive policy (no integral access -> heuristic policy consistent with the idea):
        # Use r determined to meet typical retained fractions: r=1 ~0.85, r=2 ~0.96, r>=3 ~0.98.
        if lr_rank is not None:
            self.lr_r = int(max(1, min(lr_rank, max(1, lr_r_max))))
        else:
            if lr_tau_F <= 0.85:
                self.lr_r = 1
            elif lr_tau_F <= 0.96:
                self.lr_r = min(2, lr_r_max)
            else:
                self.lr_r = min(3, lr_r_max)
        self.lr_tau_F = float(lr_tau_F)
        self.lr_r_max = int(lr_r_max)
        self.lr_degree = int(max(1, lr_degree))
        self.partially_variational_lr = bool(partially_variational_lr)

        # Construct LR base and auxiliary vectors and pruning masks
        self.lr_base_vecs, self.lr_alt_vecs = self._init_lr_vectors()
        self.lr_pair_lists = self._build_lr_pair_pruning(self.lr_base_vecs)

        # Parameter count layout:
        # [eta] + [theta, phi, zeta] + [kappa_local, lambda_local] + [kappa_r2] + [delta_res]
        # + for each LR mode k: [a_k, alpha_k]
        self.fixed_param_count = 1 + 3 + 2 + 1 + 1  # 8
        lr_params_per_mode = 2 if self.partially_variational_lr else 1
        self.n_params = self.fixed_param_count + self.lr_r * lr_params_per_mode

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PD-CAS-iSAG-R2-LRJ ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign this object.
        """
        qnp = qml.numpy

        # 1) Prepare Hartree-Fock (fill first nelec spin-orbitals)
        occ = qnp.zeros(shape=(self.n_qubits,), dtype=int)
        if self.nelec > 0:
            occ = occ.at[: self.nelec].set(1) if hasattr(occ, "at") else qnp.array([1] * self.nelec + [0] * (self.n_qubits - self.nelec))
        qml.BasisState(state=occ, wires=range(self.n_qubits))

        # Unpack parameters with the fixed layout
        idx = 0
        eta = params[idx]; idx += 1
        theta = params[idx]; idx += 1
        phi = params[idx]; idx += 1
        zeta = params[idx]; idx += 1
        kappa_local = params[idx]; idx += 1
        lambda_local = params[idx]; idx += 1
        kappa_r2 = params[idx]; idx += 1
        delta_res = params[idx]; idx += 1

        # Helper lambdas for wire mapping (assume interleaved spins per spatial orbital)
        def up(i: int) -> int:
            return 2 * i

        def dn(i: int) -> int:
            return 2 * i + 1

        def apply_xy(w1: int, w2: int, angle: float) -> None:
            # Matchgate-like XY = exp[-i angle/2 (XX + YY)] via two Ising blocks
            qml.IsingXX(phi=angle, wires=(w1, w2))
            qml.IsingYY(phi=angle, wires=(w1, w2))

        # 2) CAS(2,2) micro-block around HOMO-LUMO if well-defined
        n_alpha = max(0, self.nelec // 2)
        homo = max(0, min(self.M - 1, n_alpha - 1))
        lumo = max(0, min(self.M - 1, n_alpha))
        if self.M >= 1 and homo != lumo:
            # Up/down same-spin Givens between HOMO and LUMO
            apply_xy(up(homo), up(lumo), angle=theta)
            apply_xy(dn(homo), dn(lumo), angle=theta)
            # Simple phase shaping
            qml.RZ(phi=phi, wires=up(lumo))
            qml.RZ(phi=phi, wires=dn(lumo))
            # On-site spin-pair ZZ phases for both spatial orbitals
            qml.IsingZZ(phi=zeta, wires=(up(homo), dn(homo)))
            qml.IsingZZ(phi=zeta, wires=(up(lumo), dn(lumo)))

        # 3) Spin-adapted local Gaussian exchange per spatial orbital (on-site XY) and ZZ
        for i in range(self.M):
            # XY across spins at same site i
            if up(i) < self.n_qubits and dn(i) < self.n_qubits:
                apply_xy(up(i), dn(i), angle=kappa_local)
                qml.IsingZZ(phi=lambda_local, wires=(up(i), dn(i)))

        # 4) Range-2 spin-adapted edges (neighboring spatial orbitals, same spin)
        for i in range(self.M - 1):
            if up(i + 1) < self.n_qubits:
                apply_xy(up(i), up(i + 1), angle=kappa_r2)
            if dn(i + 1) < self.n_qubits:
                apply_xy(dn(i), dn(i + 1), angle=kappa_r2)

        # 5) Pair-double primitive between HOMO-LUMO (same spin channels)
        if self.M >= 1 and homo != lumo:
            apply_xy(up(homo), up(lumo), angle=eta)
            apply_xy(dn(homo), dn(lumo), angle=eta)

        # 6) Low-Rank Jastrow block U_J^{LR-r} with partial variational mixing
        #    Implemented exactly in Z/ZZ (diagonal) form with pair pruning per mode.
        for k in range(self.lr_r):
            a_k = params[idx]; idx += 1
            if self.partially_variational_lr:
                alpha_k = params[idx]; idx += 1
            else:
                alpha_k = 0.0

            v_base = self.lr_base_vecs[k]
            v_alt = self.lr_alt_vecs[k]
            # Mixed mode vector u = cos(alpha) * v_base + sin(alpha) * v_alt
            c = qml.numpy.cos(alpha_k)
            s = qml.numpy.sin(alpha_k)
            u = c * v_base + s * v_alt

            # Singles: RZ on each p with angle phi_p = -a_k * u_p * sum_q u_q
            s_tot = qml.numpy.sum(u)
            for p in range(self.n_qubits):
                phi_p = -a_k * u[p] * s_tot
                qml.RZ(phi=phi_p, wires=p)

            # Pruned ZZ pairs with angle = a_k * u_p * u_q
            for (p, q) in self.lr_pair_lists[k]:
                if p < self.n_qubits and q < self.n_qubits:
                    ang = a_k * (u[p] * u[q])
                    qml.IsingZZ(phi=ang, wires=(p, q))

        # 7) Residual Jastrow edges: nearest-neighbor same-spin ZZ (range-1)
        for i in range(self.M - 1):
            if up(i + 1) < self.n_qubits:
                qml.IsingZZ(phi=delta_res, wires=(up(i), up(i + 1)))
            if dn(i + 1) < self.n_qubits:
                qml.IsingZZ(phi=delta_res, wires=(dn(i), dn(i + 1)))

    # -----------------
    # Helper builders
    # -----------------
    def _init_lr_vectors(self) -> Tuple[qml.numpy.ndarray, qml.numpy.ndarray]:
        """Initialize base and auxiliary LR mode vectors (length n_qubits) for r modes.
        Heuristics:
          - Mode 1: occupied vs virtual contrast (captures density inhomogeneity)
          - Mode 2: spatial ramp/alternating pattern (captures long-range/oscillatory weight)
          - Mode >=3: higher-frequency alternation
        Auxiliary vectors are smoothed variants to enable partial-variational adaptation.
        """
        qnp = qml.numpy
        N = self.n_qubits
        M = self.M

        def normalize(v: qml.numpy.ndarray) -> qml.numpy.ndarray:
            nrm = qnp.linalg.norm(v) + 1e-12
            return v / nrm

        # Occupation mask (HF guess): 1 for occupied, 0 for virtual
        occ_mask = qnp.zeros((N,), dtype=float)
        if self.nelec > 0:
            occ_mask = occ_mask.at[: self.nelec].set(1.0) if hasattr(occ_mask, "at") else qnp.array([1.0] * self.nelec + [0.0] * (N - self.nelec))

        # Mode 1 base: +1 on virtual, -1 on occupied, normalized
        v1 = (1.0 - 2.0 * occ_mask)
        v1 = normalize(v1)

        # Mode 2 base: spatial ramp separately for up/down then interleave
        if M > 1:
            ramp = qnp.linspace(-1.0, 1.0, M)
        else:
            ramp = qnp.array([0.0])
        v2 = qnp.zeros((N,), dtype=float)
        for i in range(M):
            iu = 2 * i
            idn = 2 * i + 1
            if iu < N:
                v2 = v2.at[iu].set(ramp[i]) if hasattr(v2, "at") else self._array_set(v2, iu, ramp[i])
            if idn < N:
                v2 = v2.at[idn].set(ramp[i]) if hasattr(v2, "at") else self._array_set(v2, idn, ramp[i])
        v2 = normalize(v2)

        # Mode 3 base (if needed): alternating (+1,-1,...) over wires
        v3 = qnp.array([1.0 if (i % 2 == 0) else -1.0 for i in range(N)], dtype=float)
        v3 = normalize(v3)

        base_list: List[qml.numpy.ndarray] = []
        if self.lr_r >= 1:
            base_list.append(v1)
        if self.lr_r >= 2:
            base_list.append(v2)
        if self.lr_r >= 3:
            base_list.append(v3)
        # If r>3, recycle higher-frequency alternations
        while len(base_list) < self.lr_r:
            freq = len(base_list) + 1
            v = qnp.array([1.0 if ((i // max(1, (freq % 3))) % 2 == 0) else -1.0 for i in range(N)], dtype=float)
            base_list.append(normalize(v))

        # Auxiliary vectors: smoothed versions of base (1D convolution-like)
        alt_list: List[qml.numpy.ndarray] = []
        for vb in base_list:
            va = qnp.copy(vb)
            # simple smoothing: average with neighbors in spin-interleaved layout
            for i in range(N):
                acc = vb[i]
                cnt = 1
                if i - 2 >= 0:
                    acc += vb[i - 2]; cnt += 1
                if i + 2 < N:
                    acc += vb[i + 2]; cnt += 1
                va = va.at[i].set(acc / cnt) if hasattr(va, "at") else self._array_set(va, i, acc / cnt)
            alt_list.append(normalize(va))

        return qnp.stack(base_list, axis=0), qnp.stack(alt_list, axis=0)

    def _build_lr_pair_pruning(self, base_vecs: qml.numpy.ndarray) -> List[List[Tuple[int, int]]]:
        """Build pruned pair lists per LR mode based on base vectors and degree policy."""
        N = self.n_qubits
        M = self.M
        # pairs per mode as in idea: s_pairs = min(ceil(M*d_J/2), 4M)
        import math

        s_pairs = max(1, min(int(math.ceil(M * self.lr_degree / 2.0)), int(4 * M)))
        pruned: List[List[Tuple[int, int]]] = []
        for k in range(self.lr_r):
            v = base_vecs[k]
            scored: List[Tuple[float, int, int]] = []
            for p in range(N - 1):
                vp = float(v[p])
                for q in range(p + 1, N):
                    score = abs(vp * float(v[q]))
                    scored.append((score, p, q))
            scored.sort(key=lambda x: x[0], reverse=True)
            pairs = [(p, q) for (_, p, q) in scored[:s_pairs]]
            pruned.append(pairs)
        return pruned

    @staticmethod
    def _array_set(arr: qml.numpy.ndarray, idx: int, val: float) -> qml.numpy.ndarray:
        """Fallback setter when autograd-style `.at` is not available."""
        out = qml.numpy.array(arr, dtype=float)
        out[idx] = val
        return out
