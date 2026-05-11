from typing import List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress deprecation warnings related to __array_wrap__ from numpy/autograd interplay
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar",
    category=DeprecationWarning,
)


class S2BE2JPGExact2DirKicker(BaseVQEAnsatz):
    """S2-BE-2J-PG-Exact2Dir+Kicker (final)

    SU(2) biased-echo double-Jastrow ansatz with paired (spin-scalar) Givens mixers,
    an exact-direct ZZ compilation for all Jastrow directions, and a mapping-aware
    sparsified kicker microcycle built from singlet-pair (DoubleExcitation) generators.

    The ansatz adapts automatically to the number of qubits provided by the MolecularHamiltonian
    (spin-orbitals). Parameters are organized per layer and are independent of qubit count.

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian
        L (int): number of layers. Default: 2
        K (int): number of Jastrow directions per layer (K>=2 recommended). Default: 2
        lambda_scale (float): echo scale for second PT round (global). Default: 0.66
        trainable_lambda (bool): if True, lambda is learned as a single global parameter. Default: False
        kicker_enabled (bool): enable the BCH kicker microcycle. Default: True
        kicker_stride (int): sparsify kicker by taking every 'kicker_stride'-th PT edge. Default: 2
        long_range_stride (Optional[int]): stride for long-range stripe in mixers/PT. Default: None -> max(2, n_orb//3)
        u_list (Optional[Sequence[Sequence[float]]]): list of K spatial weight vectors for Jastrow directions.
            If None, defaults are auto-generated: u1 uniform; others low-frequency cosine modes. Default: None
        init_hf (bool): prepare Hartree-Fock reference state (fill lowest spin-orbitals). Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        K: int = 2,
        lambda_scale: float = 0.66,
        trainable_lambda: bool = False,
        kicker_enabled: bool = True,
        kicker_stride: int = 2,
        long_range_stride: Optional[int] = None,
        u_list: Optional[Sequence[Sequence[float]]] = None,
        init_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes via allowed accessors only
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        n_so = self.hamiltonian.get_active_spin_orbitals()
        if not n_so or n_so <= 0:
            n_so = self.hamiltonian.get_spin_orbitals()
        if not n_so or n_so <= 0:
            n_so = self.n_qubits
        self.n_qubits = int(n_so)

        ne_act = self.hamiltonian.get_active_electrons()
        if not ne_act or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons = int(ne_act) if ne_act is not None else 0

        # spatial orbitals paired as (2p, 2p+1)
        self.n_spatial = max(1, self.n_qubits // 2)

        # hyperparameters
        self.L = int(max(1, L))
        self.K = int(max(2, K))
        self.lambda_scale_init = float(lambda_scale)
        self.trainable_lambda = bool(trainable_lambda)
        self.kicker_enabled = bool(kicker_enabled)
        self.kicker_stride = max(1, int(kicker_stride))
        self.init_hf = bool(init_hf)

        # connectivity defaults
        if long_range_stride is None:
            lr_s = max(2, self.n_spatial // 3)
        else:
            lr_s = max(1, int(long_range_stride))
        self.long_range_stride = lr_s

        # edges for mixers and PT
        self.edges_A = self._build_edges_A()
        self.edges_B = self._build_edges_B()
        self.edges_PT = self._build_edges_PT()
        self.edges_kick = self._build_edges_kick()

        # prepare Jastrow u-vectors (length = n_spatial), then expanded per spin in circuit
        self.u_list = self._prepare_u_list(u_list)

        # parameter counting per layer
        nA = len(self.edges_A)
        nPT = len(self.edges_PT)
        nB = len(self.edges_B)
        per_layer = nA + (1 if self.kicker_enabled else 0) + nPT + 1 + nB + (self.K - 1)
        self.n_params = int(self.L * per_layer + (1 if self.trainable_lambda else 0))

    # --------------------------- helpers: topology ---------------------------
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
        return [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]

    def _odd_even_edges(self) -> List[Tuple[int, int]]:
        return [(p, p + 1) for p in range(1, self.n_spatial - 1, 2)]

    def _skip_one_edges(self, start: int) -> List[Tuple[int, int]]:
        return [(p, p + 2) for p in range(start, self.n_spatial - 2, 2)]

    def _long_range_edges(self, offset: int = 0) -> List[Tuple[int, int]]:
        s = self.long_range_stride
        return [(p, p + s) for p in range(offset, max(0, self.n_spatial - s))]

    def _ring_edges(self) -> List[Tuple[int, int]]:
        if self.n_spatial <= 1:
            return []
        edges = [(p, p + 1) for p in range(self.n_spatial - 1)]
        if self.n_spatial > 2:
            edges.append((self.n_spatial - 1, 0))
        return self._unique_sorted(edges)

    def _build_edges_A(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        edges += self._even_odd_edges()
        edges += self._skip_one_edges(start=0)
        edges += self._long_range_edges(offset=0)
        return self._unique_sorted(edges)

    def _build_edges_B(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        edges += self._odd_even_edges()
        edges += self._skip_one_edges(start=1)
        edges += self._long_range_edges(offset=1 if self.n_spatial > 1 else 0)
        return self._unique_sorted(edges)

    def _build_edges_PT(self) -> List[Tuple[int, int]]:
        # conservative: ring neighbors + long-range stripe
        edges: List[Tuple[int, int]] = []
        edges += self._ring_edges()
        edges += self._long_range_edges(offset=0)
        return self._unique_sorted(edges)

    def _build_edges_kick(self) -> List[Tuple[int, int]]:
        # sparsify PT edges by stride to keep kicker O(N)
        if not self.edges_PT:
            return []
        return [e for i, e in enumerate(self.edges_PT) if i % self.kicker_stride == 0]

    # --------------------------- helpers: u-vectors ---------------------------
    def _prepare_u_list(self, u_list: Optional[Sequence[Sequence[float]]]) -> List["qml.numpy.ndarray"]:
        import pennylane.numpy as qnp

        if u_list is not None and len(u_list) >= self.K:
            u_raw = [qnp.array(u_list[k], dtype=float) for k in range(self.K)]
        else:
            # defaults: u1 uniform; others low-frequency cosine modes for coverage
            u_raw: List["qml.numpy.ndarray"] = []
            u1 = qnp.ones((self.n_spatial,), dtype=float)
            u_raw.append(u1)
            for k in range(2, self.K + 1):
                p = qnp.arange(self.n_spatial, dtype=float)
                vec = qnp.cos(qnp.pi * k * (p + 0.5) / float(self.n_spatial))
                u_raw.append(vec)
        # normalize and size-match
        u_normed: List["qml.numpy.ndarray"] = []
        for u in u_raw[: self.K]:
            v = u
            if v.shape[0] < self.n_spatial:
                pad = self.n_spatial - v.shape[0]
                v = qnp.concatenate([v, qnp.ones((pad,), dtype=float)])
            elif v.shape[0] > self.n_spatial:
                v = v[: self.n_spatial]
            nrm = qnp.sqrt(qnp.sum(v ** 2))
            if nrm > 0:
                v = v / nrm
            u_normed.append(v)
        return u_normed

    # --------------------------- helpers: primitive blocks ---------------------------
    def _apply_pair_mixer(self, betas: Sequence[float], edges: Sequence[Tuple[int, int]]) -> None:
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

    def _apply_jastrow_direct(self, theta: float, u_spatial: "qml.numpy.ndarray") -> None:
        # Implements e^{-i theta (sum_p u_p N_p)^2} with direct ZZ and Z terms
        # Expand to spin-orbital wires: assign same u_p to alpha/beta
        import pennylane.numpy as qnp

        spin_wires: List[int] = []
        u_so_list: List["qml.numpy.ndarray"] = []
        for p in range(self.n_spatial):
            pa, pb = self._wires_of_spatial(p)
            spin_wires.extend([pa, pb])
            up = u_spatial[p]
            u_so_list.extend([up, up])
        if not spin_wires:
            return
        u_so = qnp.array(u_so_list)
        A = qnp.sum(u_so)
        # single-qubit Z rotations: RZ(phi_single) for exp(-i c Z) with c = -theta * (1/2) u_i * A => phi = 2c = -theta * u_i * A
        for wi, ui in zip(spin_wires, u_so):
            phi_single = -theta * ui * A
            qml.RZ(phi=phi_single, wires=wi)
        # pairwise ZZ terms: IsingZZ(phi_zz) implements exp(-i phi/2 Z_i Z_j). Need phi_zz = 2 * c_ij with c_ij = theta * (1/2) u_i u_j => phi_zz = theta * u_i u_j
        n_so = len(spin_wires)
        for i in range(n_so - 1):
            wi = spin_wires[i]
            ui = u_so[i]
            for j in range(i + 1, n_so):
                wj = spin_wires[j]
                uj = u_so[j]
                phi_zz = theta * ui * uj
                qml.IsingZZ(phi=phi_zz, wires=[wi, wj])

    def _apply_kicker(self, eps: float, kappas: Sequence[float]) -> None:
        # A^{spar}: use sparsified subset of PT edges with same kappa weights
        if not self.edges_kick:
            return
        kick_set = set(self.edges_kick)
        # exp(-i eps A)
        for (kappa, (p, q)) in zip(kappas, self.edges_PT):
            # only apply if this edge is selected for the kicker
            if (p, q) not in kick_set:
                continue
            pa, pb = self._wires_of_spatial(p)
            qa, qb = self._wires_of_spatial(q)
            qml.DoubleExcitation(phi=eps * kappa, wires=[pa, pb, qa, qb])
        # exp(-i eps B1)
        self._apply_jastrow_direct(theta=eps, u_spatial=self.u_list[0])
        # exp(+i eps A)
        for (kappa, (p, q)) in reversed(list(zip(kappas, self.edges_PT))):
            if (p, q) not in kick_set:
                continue
            pa, pb = self._wires_of_spatial(p)
            qa, qb = self._wires_of_spatial(q)
            qml.DoubleExcitation(phi=-eps * kappa, wires=[pa, pb, qa, qb])
        # exp(+i eps B1)
        self._apply_jastrow_direct(theta=-eps, u_spatial=self.u_list[0])

    # --------------------------- circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the variational circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        import pennylane.numpy as qnp

        # HF reference
        if self.init_hf:
            occ = qnp.zeros((self.n_qubits,), dtype=int)
            fill = int(min(max(0, self.n_electrons), self.n_qubits))
            if fill > 0:
                occ[:fill] = 1
            qml.BasisState(state=occ, wires=range(self.n_qubits))

        # optional global trainable lambda (0.01, 0.99) via sigmoid map of raw param
        idx = 0
        if self.trainable_lambda:
            raw = params[idx]
            idx += 1
            sig = 1.0 / (1.0 + qnp.exp(-raw))
            lam = 0.01 + 0.98 * sig
        else:
            lam = float(self.lambda_scale_init)

        nA = len(self.edges_A)
        nPT = len(self.edges_PT)
        nB = len(self.edges_B)

        for _ in range(self.L):
            # U_mixA
            betas_A = [params[idx + k] for k in range(nA)]
            idx += nA
            self._apply_pair_mixer(betas=betas_A, edges=self.edges_A)

            # kicker epsilon (if enabled)
            if self.kicker_enabled:
                eps = params[idx]
                idx += 1
            else:
                eps = 0.0

            # PT kappas (used both in kicker generator A^{spar} and in PT blocks)
            kappas = [params[idx + k] for k in range(nPT)]
            idx += nPT

            # Kicker microcycle
            apply_kicker = self.kicker_enabled and (not qnp.allclose(eps, 0.0))
            if apply_kicker:
                self._apply_kicker(eps=eps, kappas=kappas)

            # First PT
            self._apply_pair_transfer(kappas=kappas, edges=self.edges_PT)

            # Exact J1: B^{(1)}
            theta1 = params[idx]
            idx += 1
            self._apply_jastrow_direct(theta=theta1, u_spatial=self.u_list[0])

            # Second PT with -lambda scaling (echo)
            self._apply_pair_transfer_scaled(kappas=kappas, edges=self.edges_PT, scale=-lam)

            # U_mixB
            betas_B = [params[idx + k] for k in range(nB)]
            idx += nB
            self._apply_pair_mixer(betas=betas_B, edges=self.edges_B)

            # Additional Jastrow directions k=2..K
            for k in range(1, self.K):
                theta_k = params[idx]
                idx += 1
                self._apply_jastrow_direct(theta=theta_k, u_spatial=self.u_list[k])

        return None
