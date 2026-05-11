from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings from upstream libraries
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class DCGSAJPEXpairZV3(BaseVQEAnsatz):
    """DCG-SA-JPEX-pairZ v3 (Orthonormalized Low-Rank, Amortized Routing, Shot-Aware Symmetry).

    Circuit structure (per layer):
      U_PEX^grp({kappa_ell^(d)}) -> U_J^{S,grp}({eta_ell^(d)}, alpha, A) -> U_pairZ({zeta_ell,p}) -> U_G^SA({theta, phi})
    with an optional initial delocalizer U_deloc^SA applied once before the stacked layers.

    Spin-adapted Givens blocks tie alpha/beta parameters. Jastrow terms are spin-summed number-number
    interactions compiled to ZZ gates. Pair-exchange uses DoubleExcitation blocks on (pα,pβ,qα,qβ).

    The ansatz infers spatial orbitals from the Hamiltonian and scales independently of the number of qubits.

    Args:
        device (BaseDevice): backend device wrapper (kept for API compatibility).
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper (accessed via get_* methods only).
        layers (int, optional): number of macro layers L. Default: 3.
        kappa_J (int, optional): target scaling for total Jastrow edges per layer (|E_J| ≈ kappa_J*M). Default: 2.
        kappa_P (int, optional): target scaling for total PEX edges per layer (|E_PEX| ≈ kappa_P*M). Default: 1.
        delta_J (int, optional): degree cap per orbital for Jastrow graph. Default: 3.
        delta_P (int, optional): degree cap per orbital for PEX graph. Default: 2.
        dj_shells (int, optional): number of distance shells for Jastrow grouping. Default: 3.
        dp_shells (int, optional): number of distance shells for PEX grouping. Default: 2.
        rank_r (int, optional): low-rank rank r for Jastrow offsets. Default: 1.
        basis_P (int, optional): projected basis columns P for u = S alpha. Default: 3.
        deloc_depth (int, optional): per-layer delocalizer depth (even+odd per stage). Default: 1.
        init_deloc_depth (int, optional): initial delocalizer depth applied once before layers. Default: 1.
        ring_connectivity (bool, optional): if True, distance on a ring; else open chain. Default: True.
        initialize_hf (bool, optional): prepare HF reference state. Default: True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        kappa_J: int = 2,
        kappa_P: int = 1,
        delta_J: int = 3,
        delta_P: int = 2,
        dj_shells: int = 3,
        dp_shells: int = 2,
        rank_r: int = 1,
        basis_P: int = 3,
        deloc_depth: int = 1,
        init_deloc_depth: int = 1,
        ring_connectivity: bool = True,
        initialize_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # problem sizes
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        # spatial orbitals; ensure we never reference wires beyond the device's wire set
        self.M = max(1, min(self.n_qubits // 2, n_spin_orb // 2))

        # electrons (for HF ref and PEX occ/virt partition)
        ne_act = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_elec = max(0, ne_act)
        self.n_alpha = (self.n_elec + 1) // 2
        self.n_beta = self.n_elec // 2
        self.n_occ_spatial = min(self.M, self.n_beta)  # closed-shell assumption by default

        # hyperparameters
        self.layers = int(layers)
        self.kappa_J = int(max(0, kappa_J))
        self.kappa_P = int(max(0, kappa_P))
        self.delta_J = int(max(0, delta_J))
        self.delta_P = int(max(0, delta_P))
        self.dj_shells = int(max(1, dj_shells))
        self.dp_shells = int(max(1, dp_shells))
        self.rank_r = int(max(1, rank_r))
        self.basis_P = int(max(1, basis_P))
        self.deloc_depth = int(max(0, deloc_depth))
        self.init_deloc_depth = int(max(0, init_deloc_depth))
        self.ring_connectivity = bool(ring_connectivity)
        self.initialize_hf = bool(initialize_hf)

        # spin-interleaved wire mapping helpers
        # spatial p -> (2p: alpha, 2p+1: beta)

        # precompute NN pairings for delocalizers
        self._pairs_even: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.M - 1, 2)]
        self._pairs_odd: List[Tuple[int, int]] = [(p, p + 1) for p in range(1, self.M - 1, 2)]

        # shell partition boundaries based on distance
        self._max_d = max(1, (self.M - 1) // 1)  # integer max distance on chain
        self._dj = min(self.dj_shells, self._max_d)
        self._dp = min(self.dp_shells, self._max_d)

        # build candidate edges and select by degree/budget for Jastrow and PEX
        self.J_shells: List[List[Tuple[int, int]]] = self._build_grouped_edges(
            total_target=min(self.kappa_J * self.M, self.M * (self.M - 1) // 2),
            degree_cap=self.delta_J,
            shells=self._dj,
            cross_occvirt=False,
        )
        self.PEX_shells: List[List[Tuple[int, int]]] = self._build_grouped_edges(
            total_target=min(self.kappa_P * self.M, self.M * (self.M - 1) // 2),
            degree_cap=self.delta_P,
            shells=self._dp,
            cross_occvirt=True,
        )

        # Precompute mean-centered orthonormal basis S^{(d)} for each Jastrow shell
        # Use simple deterministic Fourier-like columns over spatial index p
        self.S_bases: List[qml.numpy.ndarray] = []
        for _ in range(self._dj):
            S = self._build_spatial_basis(self.M, self.basis_P)
            self.S_bases.append(S)

        # parameter counting
        # Global parameters (layer-invariant):
        #  - initial delocalizer: init_deloc_depth * (M-1) * 2 (theta, phi)
        #  - For each J-shell: alpha^{(d)} (P*r) + A^{(d)} (r(r-1)/2)
        self._n_params_init_deloc = self.init_deloc_depth * max(0, self.M - 1) * 2
        self._n_params_alpha = self._dj * (self.basis_P * self.rank_r)
        self._n_params_A = self._dj * (self.rank_r * (self.rank_r - 1) // 2)
        self._n_params_global = self._n_params_init_deloc + self._n_params_alpha + self._n_params_A

        # Per-layer parameters:
        #  - PEX shell amplitudes: dp shells
        #  - Jastrow shell base amplitudes: dj shells
        #  - pairZ per orbital: M
        #  - delocalizer depth per layer: deloc_depth * (M-1) * 2
        self._n_params_per_layer = (
            self._dp + self._dj + self.M + self.deloc_depth * max(0, self.M - 1) * 2
        )

        self.n_params = self._n_params_global + self.layers * self._n_params_per_layer

    # --------------------------------- helpers --------------------------------- #

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _distance(self, p: int, q: int) -> int:
        d = abs(p - q)
        if self.ring_connectivity:
            d = min(d, self.M - d)
        return d

    def _build_spatial_basis(self, M: int, P: int) -> qml.numpy.ndarray:
        # Deterministic, mean-centered, orthonormal columns
        x = qml.numpy.arange(M, dtype=float)
        cols: List[qml.numpy.ndarray] = []
        k = 1
        while len(cols) < P:
            col_c = qml.numpy.cos(2.0 * qml.numpy.pi * k * (x + 0.5) / max(1, M))
            col_s = qml.numpy.sin(2.0 * qml.numpy.pi * k * (x + 0.5) / max(1, M))
            for col in (col_c, col_s):
                c = col - qml.numpy.mean(col)
                # Gram-Schmidt orthonormalize against previous
                for prev in cols:
                    c = c - qml.numpy.dot(prev, c) * prev
                nrm = qml.numpy.linalg.norm(c) + 1e-12
                c = c / nrm
                cols.append(c)
                if len(cols) >= P:
                    break
            k += 1
        S = qml.numpy.stack(cols, axis=0).T  # shape (M, P)
        return S

    def _partition_by_distance(self, shells: int) -> List[List[int]]:
        # distance values are integers from 1..max_d
        dvals = list(range(1, self._max_d + 1))
        if shells <= 1 or len(dvals) == 0:
            return [dvals]
        chunk = (len(dvals) + shells - 1) // shells
        parts = [dvals[i : i + chunk] for i in range(0, len(dvals), chunk)]
        if len(parts) < shells:
            parts += [[] for _ in range(shells - len(parts))]
        return parts[:shells]

    def _build_grouped_edges(
        self, total_target: int, degree_cap: int, shells: int, cross_occvirt: bool
    ) -> List[List[Tuple[int, int]]]:
        if self.M <= 1 or total_target <= 0:
            return [[] for _ in range(max(1, shells))]

        parts = self._partition_by_distance(shells)
        # Build candidate pairs per shell by increasing distance and apply filters
        cand_per_shell: List[List[Tuple[int, int]]] = [[] for _ in range(len(parts))]
        occ = set(range(self.n_occ_spatial))
        virt = set(range(self.n_occ_spatial, self.M))
        for p in range(self.M):
            for q in range(p + 1, self.M):
                d = self._distance(p, q)
                # find shell index for distance d
                s_idx = 0
                for i, ds in enumerate(parts):
                    if d in ds:
                        s_idx = i
                        break
                if cross_occvirt:
                    if not ((p in occ and q in virt) or (q in occ and p in virt)):
                        continue
                cand_per_shell[s_idx].append((p, q))

        # degree-capped greedy fill honoring shell order, with global degree caps
        deg = [0] * self.M
        E_total = 0
        selected: List[List[Tuple[int, int]]] = [[] for _ in range(len(parts))]
        # prefer short distances first within each shell
        for s_idx, cands in enumerate(cand_per_shell):
            cands.sort(key=lambda e: self._distance(e[0], e[1]))
            for (p, q) in cands:
                if E_total >= total_target:
                    break
                if deg[p] >= degree_cap or deg[q] >= degree_cap:
                    continue
                selected[s_idx].append((p, q))
                deg[p] += 1
                deg[q] += 1
                E_total += 1
            if E_total >= total_target:
                break
        # pad to number of shells requested
        if len(selected) < shells:
            selected += [[] for _ in range(shells - len(selected))]
        return selected[:shells]

    def _apply_spin_adapted_deloc_pair(
        self, theta: float, phi: float, p: int, q: int
    ) -> None:
        # alpha network
        ia, ja = self._alpha(p), self._alpha(q)
        qml.RZ(phi=phi, wires=ia)
        qml.RZ(phi=-phi, wires=ja)
        qml.SingleExcitation(phi=theta, wires=(ia, ja))
        qml.RZ(phi=-phi, wires=ia)
        qml.RZ(phi=phi, wires=ja)
        # beta network (tied parameters)
        ib, jb = self._beta(p), self._beta(q)
        qml.RZ(phi=phi, wires=ib)
        qml.RZ(phi=-phi, wires=jb)
        qml.SingleExcitation(phi=theta, wires=(ib, jb))
        qml.RZ(phi=-phi, wires=ib)
        qml.RZ(phi=phi, wires=jb)

    def _prepare_hf(self) -> None:
        if not self.initialize_hf:
            return
        occ = [0] * self.n_qubits
        # fill alpha then beta in interleaved ordering
        for k in range(min(self.n_alpha, self.M)):
            occ[self._alpha(k)] = 1
        for k in range(min(self.n_beta, self.M)):
            occ[self._beta(k)] = 1
        qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=range(self.n_qubits))

    # --------------------------------- circuit --------------------------------- #

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the DCG-SA-JPEX-pairZ v3 ansatz.

        Parameter vector layout:
          Global (layer-invariant):
            - Initial delocalizer (if init_deloc_depth>0): for each stage, even pairs then odd pairs;
              per pair (p,q): [theta, phi]  -> total init_deloc_depth*(M-1)*2
            - For each J-shell d in [0..dj-1]: alpha^{(d)} of shape (P*r,) then A^{(d)} of shape (r(r-1)/2,)
          Per-layer (repeated L times):
            - PEX shell amplitudes: kappa_ell^{(d)} for d in [0..dp-1]
            - Jastrow shell base amplitudes: eta_ell^{(d)} for d in [0..dj-1]
            - pairZ on-site angles: zeta_{ell,p} for p in [0..M-1]
            - Delocalizer stages (deloc_depth): even then odd pairs; per pair [theta, phi]
        """
        self._prepare_hf()

        idx = 0
        M = self.M
        r = self.rank_r
        Pdim = self.basis_P

        # Optional initial delocalizer
        for _stage in range(self.init_deloc_depth):
            for (p, q) in self._pairs_even:
                theta0 = params[idx]
                phi0 = params[idx + 1]
                idx += 2
                self._apply_spin_adapted_deloc_pair(theta=theta0, phi=phi0, p=p, q=q)
            for (p, q) in self._pairs_odd:
                theta0 = params[idx]
                phi0 = params[idx + 1]
                idx += 2
                self._apply_spin_adapted_deloc_pair(theta=theta0, phi=phi0, p=p, q=q)

        # Low-rank global structures per J-shell
        # For each shell d: alpha_d (P x r) and v_d from Cayley(A_d) first column
        alphas: List[qml.numpy.ndarray] = []  # each (P, r)
        v_list: List[qml.numpy.ndarray] = []  # each (r,)
        for d in range(self._dj):
            # alpha^{(d)}
            if Pdim * r > 0:
                alpha_flat = params[idx : idx + (Pdim * r)]
                idx += Pdim * r
                alpha_d = qml.numpy.reshape(alpha_flat, (Pdim, r))
            else:
                alpha_d = qml.numpy.zeros((Pdim, r))
            # A^{(d)} -> skew matrix r x r
            a_len = r * (r - 1) // 2
            if a_len > 0:
                avec = params[idx : idx + a_len]
                idx += a_len
                A = qml.numpy.zeros((r, r))
                k = 0
                for i in range(r):
                    for j in range(i + 1, r):
                        A[i, j] = avec[k]
                        A[j, i] = -avec[k]
                        k += 1
                I = qml.numpy.eye(r)
                # Cayley transform Q = (I - A)^{-1} (I + A)
                Q = qml.numpy.linalg.solve(I - A, I + A)
                v = Q[:, 0]
            else:
                v = qml.numpy.ones((1,))  # r==1 -> v=[1]
            alphas.append(alpha_d)
            v_list.append(v)

        # Precompute u^{(d)} = S^{(d)} @ alpha^{(d)}  -> (M, r)
        u_by_shell: List[qml.numpy.ndarray] = []
        for d in range(self._dj):
            if Pdim * r > 0:
                Sd = self.S_bases[d]  # (M,P)
                u = qml.numpy.dot(Sd, alphas[d])  # (M,r)
            else:
                u = qml.numpy.zeros((M, r))
            u_by_shell.append(u)

        # Layered unitary
        for _layer in range(self.layers):
            # U_PEX grouped by distance shells
            for d in range(self._dp):
                if d >= len(self.PEX_shells):
                    continue
                kappa = params[idx]
                idx += 1
                for (p, q) in self.PEX_shells[d]:
                    w = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
                    qml.DoubleExcitation(phi=kappa, wires=w)

            # U_J^{S,grp} with low-rank offsets
            for d in range(self._dj):
                if d >= len(self.J_shells):
                    continue
                eta_d = params[idx]
                idx += 1
                u = u_by_shell[d]  # (M,r)
                v = v_list[d]  # (r,)
                for (p, q) in self.J_shells[d]:
                    # eta_{pq} = eta_d + (u_p + u_q) . v
                    if self.rank_r > 1:
                        up = u[p, :]
                        uq = u[q, :]
                        corr = qml.numpy.dot(up + uq, v)
                    else:
                        corr = u[p, 0] + u[q, 0]
                    eta_pq = eta_d + corr
                    phi = eta_pq / 2.0  # IsingZZ implements exp(-i phi/2 Z.Z)
                    qml.IsingZZ(phi=phi, wires=(self._alpha(p), self._alpha(q)))
                    qml.IsingZZ(phi=phi, wires=(self._alpha(p), self._beta(q)))
                    qml.IsingZZ(phi=phi, wires=(self._beta(p), self._alpha(q)))
                    qml.IsingZZ(phi=phi, wires=(self._beta(p), self._beta(q)))

            # U_pairZ on-site
            for p in range(M):
                zeta = params[idx]
                idx += 1
                qml.IsingZZ(phi=zeta, wires=(self._alpha(p), self._beta(p)))

            # Per-layer delocalizer
            for _stage in range(self.deloc_depth):
                for (p, q) in self._pairs_even:
                    theta = params[idx]
                    phi = params[idx + 1]
                    idx += 2
                    self._apply_spin_adapted_deloc_pair(theta=theta, phi=phi, p=p, q=q)
                for (p, q) in self._pairs_odd:
                    theta = params[idx]
                    phi = params[idx + 1]
                    idx += 2
                    self._apply_spin_adapted_deloc_pair(theta=theta, phi=phi, p=p, q=q)

        return
