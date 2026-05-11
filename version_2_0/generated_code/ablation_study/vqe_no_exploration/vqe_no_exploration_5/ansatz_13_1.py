from typing import List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JPGExact2DirLRPTLRMix(BaseVQEAnsatz):
    """S2-BE-2J-PG-Exact2Dir-LRPT+LRMix (Hardened + Opscale)

    A seniority-zero, spin-scalar, pair-conserving ansatz with two exact Jastrow layers
    (direct ZZ compilation), paired Givens mixers (even/odd, skip-one, and a long-range stripe),
    and a two-round pair-transfer echo around J1. J2 is applied in a paired rotated basis (twist).

    The ansatz adapts automatically to the number of qubits (n_qubits = active spin orbitals)
    exposed by the provided MolecularHamiltonian.

    Args:
        device: backend device
        hamiltonian: MolecularHamiltonian (only get_* methods are accessed)
        L (int, optional): number of layers. Defaults to 2.
        lambda_scale (float, optional): echo scale for second PT round. Defaults to 0.66.
        trainable_lambda (bool, optional): if True, lambda is learned as a single global param. Defaults to False.
        use_direct_zz (bool, optional): compile Jastrow exactly to direct ZZ. Defaults to True.
        u1 (Optional[Sequence[float]], optional): weights for J1; if None set to uniform over spatial orbitals. Defaults to None.
        u2 (Optional[Sequence[float]], optional): weights for J2; if None set to uniform over spatial orbitals. Defaults to None.
        long_range_stride (Optional[int], optional): long-range stripe stride; if None set to max(2, n_orb//3). Defaults to None.
        init_hf (bool, optional): prepare Hartree-Fock reference. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        lambda_scale: float = 0.66,
        trainable_lambda: bool = False,
        use_direct_zz: bool = True,
        u1: Optional[Sequence[float]] = None,
        u2: Optional[Sequence[float]] = None,
        long_range_stride: Optional[int] = None,
        init_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes strictly via allowed accessors
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb is None or n_spin_orb <= 0:
            # fall back safely if active spin-orbitals are not configured
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb <= 0:
            n_spin_orb = self.n_qubits
        # ensure consistency with device qubits
        self.n_qubits = int(n_spin_orb)

        # electrons strictly via allowed accessors
        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(ne_act)

        # spatial orbitals assumed as pairs (alpha, beta) ordered [2p, 2p+1]
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # hyperparameters
        self.L: int = int(max(1, L))
        self.lambda_scale_init: float = float(lambda_scale)
        self.trainable_lambda: bool = bool(trainable_lambda)
        self.use_direct_zz: bool = bool(use_direct_zz)
        self.init_hf: bool = bool(init_hf)

        # default long-range stride
        if long_range_stride is None:
            lr_s = max(2, self.n_spatial // 3)
        else:
            lr_s = max(1, int(long_range_stride))
        self.long_range_stride: int = lr_s

        # build connectivity patterns (unique, sorted)
        self.edges_A: List[Tuple[int, int]] = self._build_edges_A()
        self.edges_B: List[Tuple[int, int]] = self._build_edges_B()
        # PT is biased to long-range + even-odd for robustness
        self.edges_PT: List[Tuple[int, int]] = self._unique_sorted(
            self._even_odd_edges() + self._long_range_edges(offset=0)
        )
        # twist uses ring neighbors (including closing edge when n_spatial > 2)
        self.edges_twist: List[Tuple[int, int]] = self._ring_edges()

        # prepare u-vectors for J1 and J2 (uniform and normalized by default)
        self.u1_vec = self._prepare_u_vector(u1)
        self.u2_vec = self._prepare_u_vector(u2)

        # parameter counting: per layer
        nA = len(self.edges_A)
        nPT = len(self.edges_PT)
        nB = len(self.edges_B)
        # per-layer parameters: β^A (nA) + κ (nPT) + θ1 (1) + β^B (nB) + ζ (1) + s (1) + θ2 (1)
        per_layer = nA + nPT + 1 + nB + 1 + 1 + 1
        total = self.L * per_layer + (1 if self.trainable_lambda else 0)
        self.n_params: int = int(total)

    # --------------------------- helper: geometry and vectors ---------------------------
    def _wires_of_spatial(self, p: int) -> Tuple[int, int]:
        return (2 * p, 2 * p + 1)

    def _unique_sorted(self, edges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        s = set()
        for (i, j) in edges:
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            s.add((a, b))
        return sorted(list(s))

    def _even_odd_edges(self) -> List[Tuple[int, int]]:
        edges = []
        for p in range(0, self.n_spatial - 1, 2):
            edges.append((p, p + 1))
        return edges

    def _odd_even_edges(self) -> List[Tuple[int, int]]:
        edges = []
        for p in range(1, self.n_spatial - 1, 2):
            edges.append((p, p + 1))
        return edges

    def _skip_one_edges(self, start: int) -> List[Tuple[int, int]]:
        edges = []
        for p in range(start, self.n_spatial - 2, 2):
            edges.append((p, p + 2))
        return edges

    def _long_range_edges(self, offset: int = 0) -> List[Tuple[int, int]]:
        s = self.long_range_stride
        edges = []
        for p in range(offset, self.n_spatial - s):
            edges.append((p, p + s))
        return edges

    def _ring_edges(self) -> List[Tuple[int, int]]:
        edges = []
        if self.n_spatial <= 1:
            return edges
        for p in range(self.n_spatial - 1):
            edges.append((p, p + 1))
        if self.n_spatial > 2:
            edges.append((self.n_spatial - 1, 0))
        return self._unique_sorted(edges)

    def _build_edges_A(self) -> List[Tuple[int, int]]:
        edges = []
        edges += self._even_odd_edges()
        edges += self._skip_one_edges(start=0)
        edges += self._long_range_edges(offset=0)
        return self._unique_sorted(edges)

    def _build_edges_B(self) -> List[Tuple[int, int]]:
        edges = []
        edges += self._odd_even_edges()
        edges += self._skip_one_edges(start=1)
        edges += self._long_range_edges(offset=1 if self.n_spatial > 1 else 0)
        return self._unique_sorted(edges)

    def _prepare_u_vector(self, u: Optional[Sequence[float]]):
        import pennylane.numpy as qnp

        if u is None or len(u) == 0:
            vec = qnp.ones((self.n_spatial,), dtype=float)
        else:
            vec = qnp.array(u, dtype=float)
            # pad/trim to match spatial dimension
            if vec.shape[0] < self.n_spatial:
                pad = self.n_spatial - vec.shape[0]
                vec = qnp.concatenate([vec, qnp.ones((pad,), dtype=float)])
            elif vec.shape[0] > self.n_spatial:
                vec = vec[: self.n_spatial]
        # normalize l2 for stable default scaling
        norm = qnp.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    # --------------------------- helper: building blocks ---------------------------
    def _apply_pair_mixer(self, betas: Sequence[float], edges: Sequence[Tuple[int, int]]) -> None:
        # paired, spin-scalar Givens via DoubleExcitation on (p_alpha,p_beta,q_alpha,q_beta)
        for angle, (p, q) in zip(betas, edges):
            pa, pb = self._wires_of_spatial(p)
            qa, qb = self._wires_of_spatial(q)
            qml.DoubleExcitation(phi=angle, wires=[pa, pb, qa, qb])

    def _apply_pair_transfer(self, kappas: Sequence[float], edges: Sequence[Tuple[int, int]]) -> None:
        for kappa, (p, q) in zip(kappas, edges):
            pa, pb = self._wires_of_spatial(p)
            qa, qb = self._wires_of_spatial(q)
            qml.DoubleExcitation(phi=kappa, wires=[pa, pb, qa, qb])

    def _apply_pair_transfer_scaled(self, kappas: Sequence[float], edges: Sequence[Tuple[int, int]], scale: float) -> None:
        for kappa, (p, q) in zip(kappas, edges):
            pa, pb = self._wires_of_spatial(p)
            qa, qb = self._wires_of_spatial(q)
            qml.DoubleExcitation(phi=scale * kappa, wires=[pa, pb, qa, qb])

    def _apply_twist(self, s_angle: float) -> None:
        # forward twist
        for (p, q) in self.edges_twist:
            pa, pb = self._wires_of_spatial(p)
            qa, qb = self._wires_of_spatial(q)
            qml.DoubleExcitation(phi=s_angle, wires=[pa, pb, qa, qb])

    def _apply_twist_dagger(self, s_angle: float) -> None:
        # inverse twist (reverse order recommended)
        for (p, q) in reversed(self.edges_twist):
            pa, pb = self._wires_of_spatial(p)
            qa, qb = self._wires_of_spatial(q)
            qml.DoubleExcitation(phi=-s_angle, wires=[pa, pb, qa, qb])

    def _apply_local_penalty(self, zeta: float) -> None:
        # exp(-i zeta sum_p (N_p - 1)^2) = prod_p exp(-i zeta/2 Z_pa Z_pb) up to global phase
        # Using IsingZZ(phi) implements exp(-i phi/2 Z Z), so choose phi = zeta
        for p in range(self.n_spatial):
            pa, pb = self._wires_of_spatial(p)
            qml.IsingZZ(phi=zeta, wires=[pa, pb])

    def _apply_jastrow_direct(self, theta: float, u_vec) -> None:
        # Implements exp(-i theta (sum_p u_p N_p)^2) exactly with Z and ZZ terms
        # Mapping to PL gates:
        #   - Single-qubit: RZ(phi_i) with phi_i = -2 * theta * A * u_p(i), A = sum_p u_p
        #   - Two-qubit: IsingZZ(phi_ij) with phi_ij = theta * 0.5 * u_p(i) * u_p(j)
        import pennylane.numpy as qnp

        if self.n_spatial <= 0:
            return
        A = qnp.sum(u_vec)
        # single-qubit Z rotations for each spin orbital
        for p in range(self.n_spatial):
            pa, pb = self._wires_of_spatial(p)
            phi_single = -2.0 * theta * A * u_vec[p]
            qml.RZ(phi=phi_single, wires=pa)
            qml.RZ(phi=phi_single, wires=pb)
        # spin-orbital view for ZZ construction
        spin_wires: List[int] = []
        u_so: List = []
        for p in range(self.n_spatial):
            pa, pb = self._wires_of_spatial(p)
            spin_wires.extend([pa, pb])
            u_so.extend([u_vec[p], u_vec[p]])
        n_so = len(spin_wires)
        for i in range(n_so - 1):
            wi = spin_wires[i]
            ui = u_so[i]
            for j in range(i + 1, n_so):
                wj = spin_wires[j]
                uj = u_so[j]
                phi_zz = theta * 0.5 * ui * uj
                qml.IsingZZ(phi=phi_zz, wires=[wi, wj])

    # --------------------------- circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
                The "params" array is provided by the optimizer; do not reassign it.
        """
        import pennylane.numpy as qnp

        # optional HF reference state preparation
        if self.init_hf:
            occ = qnp.zeros((self.n_qubits,), dtype=int)
            fill = int(min(max(0, self.n_electrons), self.n_qubits))
            if fill > 0:
                occ[:fill] = 1
            qml.BasisState(state=occ, wires=range(self.n_qubits))

        # extract global lambda if trainable
        idx = 0
        if self.trainable_lambda:
            # map raw real -> (0.01, 0.99) for stability
            raw = params[idx]
            idx += 1
            sig = 1.0 / (1.0 + qnp.exp(-raw))
            lam = 0.01 + 0.98 * sig
        else:
            lam = float(self.lambda_scale_init)

        nA = len(self.edges_A)
        nPT = len(self.edges_PT)
        nB = len(self.edges_B)

        # layers
        for _ in range(self.L):
            # U_mixA
            betas_A = [params[idx + k] for k in range(nA)]
            idx += nA
            self._apply_pair_mixer(betas=betas_A, edges=self.edges_A)

            # U_PT^(1)
            kappas = [params[idx + k] for k in range(nPT)]
            idx += nPT
            self._apply_pair_transfer(kappas=kappas, edges=self.edges_PT)

            # exact J1
            theta1 = params[idx]
            idx += 1
            if self.use_direct_zz:
                self._apply_jastrow_direct(theta=theta1, u_vec=self.u1_vec)
            else:
                # default fallback: still use direct ZZ for robustness
                self._apply_jastrow_direct(theta=theta1, u_vec=self.u1_vec)

            # U_PT^(2) with scaled angles (-lambda * kappa)
            self._apply_pair_transfer_scaled(kappas=kappas, edges=self.edges_PT, scale=-lam)

            # U_mixB
            betas_B = [params[idx + k] for k in range(nB)]
            idx += nB
            self._apply_pair_mixer(betas=betas_B, edges=self.edges_B)

            # Local pairing penalty
            zeta = params[idx]
            idx += 1
            self._apply_local_penalty(zeta=zeta)

            # Twist, J2, Twist^dagger
            s_angle = params[idx]
            idx += 1
            self._apply_twist(s_angle=s_angle)

            theta2 = params[idx]
            idx += 1
            if self.use_direct_zz:
                self._apply_jastrow_direct(theta=theta2, u_vec=self.u2_vec)
            else:
                self._apply_jastrow_direct(theta=theta2, u_vec=self.u2_vec)

            self._apply_twist_dagger(s_angle=s_angle)

        # end of circuit
        return None
