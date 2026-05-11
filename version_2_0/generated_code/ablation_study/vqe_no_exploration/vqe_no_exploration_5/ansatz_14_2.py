from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JPGExact2DirXCurvLiteV3(BaseVQEAnsatz):
    """S2-BE-2J-PG-Exact2Dir-XCurvLite-v3 ansatz.

    Implements the v3 layer with:
      - Two mixers per layer (U_mixA, U_mixB)
      - Pair-twist U_PT with strength kappa and inverse scaled by lambda_pt
      - Quadratic diagonal phases for modes u^(1), u^(2) using direct ZZ on Top-K subset
      - Optional u^(3) enabled automatically if 1-eta2 > rank3_threshold via sparsified orthogonalization
      - Local penalty U_loc^{⊥,s} and cross J_cross^{⊥,s} banks (diagonal, sparsified)
      - Lightweight twist U_twist(s) sandwiching u^(2) block

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of layers L. Defaults to 4.
        top_k (int | None, optional): number of dominant spatial orbitals for direct-ZZ. If None, set to min(3, n_spatial).
        lambda_pt (float, optional): scaling for inverse pair-twist. Defaults to 0.65.
        ring_entanglement (bool, optional): use ring entanglement pattern in mixers. Defaults to True.
        sparsify_eps (float, optional): coefficient threshold for sparsified orthogonalization. Defaults to 1e-3.
        rank3_threshold (float, optional): enable u^(3) if 1-eta2 > threshold. Defaults to 0.012.
        force_rank (int | None, optional): if 2 or 3, force rank; otherwise auto. Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 4,
        top_k: int | None = None,
        lambda_pt: float = 0.65,
        ring_entanglement: bool = True,
        sparsify_eps: float = 1e-3,
        rank3_threshold: float = 0.012,
        force_rank: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # spatial orbitals and electrons
        self.n_spatial = max(1, self.n_qubits // 2)
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne_act = 0
        if ne_act is None or ne_act <= 0:
            try:
                ne_act = int(self.hamiltonian.get_electrons())
            except Exception:
                ne_act = 0
        self.nelec = max(0, min(self.n_qubits, ne_act))

        # Top-K for direct ZZ
        self.top_k = int(min(self.n_spatial, 3)) if top_k is None else int(max(1, min(self.n_spatial, top_k)))

        # defaults and flags
        self.layers = int(max(1, layers))
        self.lambda_pt = float(lambda_pt)
        self.ring_ent = bool(ring_entanglement)
        self.sparsify_eps = float(sparsify_eps)
        self.rank3_threshold = float(rank3_threshold)
        self.force_rank = force_rank if (force_rank in (2, 3)) else None

        # construct default u-modes and sparsified orthogonal residual
        self.u1, self.u2, u3_cand = self._default_umodes()

        # sparsified GS inside union of top-K supports of u1,u2
        union_top = self._union_support(self.u1, self.u2, self.top_k)
        self.u3_resid, resid_norm = self._sparsified_gs(u_candidate=u3_cand, bases=[self.u1, self.u2], support=union_top, eps=self.sparsify_eps)
        eta2 = 1.0 - resid_norm**2

        # rank policy
        if self.force_rank == 2:
            self.include_third_mode = False
        elif self.force_rank == 3:
            self.include_third_mode = True
        else:
            self.include_third_mode = bool((1.0 - eta2) > self.rank3_threshold and resid_norm > 1e-12)

        # precompute supports and cross edges for sparsified banks
        self.top_idx_u1 = self._top_k_indices(self.u1, self.top_k)
        self.top_idx_u2 = self._top_k_indices(self.u2, self.top_k)
        self.union_top_indices = sorted({int(x) for x in self.top_idx_u1}.union({int(x) for x in self.top_idx_u2}))
        self.E_cross = self._cross_edge_list(self.top_idx_u1, self.top_idx_u2)

        # param count per layer
        # order: mixA_gamma, mixA_phi, kappa, theta1, mixB_gamma, mixB_phi, zeta, chi, s, theta2, (theta3)
        per_layer = 10 + (1 if self.include_third_mode else 0)
        self.n_params = self.layers * per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define your ansatz here.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Prepare Hartree-Fock-like reference by occupying first nelec spin orbitals
        for w in range(self.nelec):
            qml.X(wires=w)

        # helpers
        def apply_mixer(gamma: float, phi: float) -> None:
            for w in range(self.n_qubits):
                qml.RY(phi=gamma, wires=w)
            last = self.n_qubits - 1
            for i in range(self.n_qubits - 1):
                qml.IsingXX(phi=phi, wires=[i, i + 1])
            if self.ring_ent and self.n_qubits > 2:
                qml.IsingXX(phi=phi, wires=[last, 0])

        def apply_PT(kappa: float) -> None:
            # pair-twist over Top-K of u1 (same-spin ZZ)
            idx = self.top_idx_u1
            for a in range(len(idx)):
                p = int(idx[a])
                for b in range(a + 1, len(idx)):
                    q = int(idx[b])
                    w_pa, w_pb = 2 * p, 2 * p + 1
                    w_qa, w_qb = 2 * q, 2 * q + 1
                    weight = kappa * float(self.u1[p]) * float(self.u1[q])
                    if w_pa < self.n_qubits and w_qa < self.n_qubits:
                        qml.IsingZZ(phi=weight, wires=[w_pa, w_qa])
                    if w_pb < self.n_qubits and w_qb < self.n_qubits:
                        qml.IsingZZ(phi=weight, wires=[w_pb, w_qb])

        def apply_quadratic(theta: float, u_vec: qml.numpy.ndarray, top_idx: qml.numpy.ndarray) -> None:
            # exp(-i theta (sum_p u_p N_p)^2) via direct ZZ on Top-K spin wires mapped from spatial indices
            wires_in = []
            for p in top_idx:
                p = int(p)
                wa, wb = 2 * p, 2 * p + 1
                if wa < self.n_qubits:
                    wires_in.append(wa)
                if wb < self.n_qubits:
                    wires_in.append(wb)
            wires_in = sorted(set(wires_in))
            # pairwise ZZ with phi = theta * c_i * c_j (ignore constants/singles)
            def coeff_for(w: int) -> float:
                return float(u_vec[w // 2])
            for i in range(len(wires_in) - 1):
                wi = wires_in[i]
                ci = coeff_for(wi)
                for j in range(i + 1, len(wires_in)):
                    wj = wires_in[j]
                    cj = coeff_for(wj)
                    qml.IsingZZ(phi=theta * ci * cj, wires=[wi, wj])

        def apply_penalty_loc(zeta: float) -> None:
            # U_loc^{⊥,s}: on-site alpha-beta ZZ within union Top-K; add small RZs as local curvature
            for p in self.union_top_indices:
                wa, wb = 2 * p, 2 * p + 1
                if wa < self.n_qubits:
                    qml.RZ(phi=0.5 * zeta, wires=wa)
                if wb < self.n_qubits:
                    qml.RZ(phi=0.5 * zeta, wires=wb)
                if wa < self.n_qubits and wb < self.n_qubits:
                    qml.IsingZZ(phi=zeta, wires=[wa, wb])

        def apply_cross_sparse(chi: float) -> None:
            # J_cross^{⊥,s}: cross-terms between Top-K(u1) and Top-K(u2)
            for (p, q) in self.E_cross:
                wp = [2 * p, 2 * p + 1]
                wq = [2 * q, 2 * q + 1]
                coeff = float(self.u1[p]) * float(self.u2[q]) + float(self.u2[p]) * float(self.u1[q])
                phi = 0.5 * chi * coeff
                for a in range(2):
                    for b in range(2):
                        w1, w2 = wp[a], wq[b]
                        if w1 < self.n_qubits and w2 < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[w1, w2])

        def apply_twist(s: float) -> None:
            for w in range(self.n_qubits):
                qml.RX(phi=s, wires=w)

        # layer loop
        t = 0
        for _ in range(self.layers):
            # Mix A
            mixA_gamma = params[t]; t += 1
            mixA_phi = params[t]; t += 1
            apply_mixer(gamma=mixA_gamma, phi=mixA_phi)

            # Pair-twist and inverse
            kappa = params[t]; t += 1
            apply_PT(kappa=kappa)

            theta1 = params[t]; t += 1
            apply_quadratic(theta=theta1, u_vec=self.u1, top_idx=self.top_idx_u1)

            apply_PT(kappa=-(self.lambda_pt * kappa))

            # Mix B
            mixB_gamma = params[t]; t += 1
            mixB_phi = params[t]; t += 1
            apply_mixer(gamma=mixB_gamma, phi=mixB_phi)

            # Local penalty and cross sparse
            zeta = params[t]; t += 1
            apply_penalty_loc(zeta=zeta)

            chi = params[t]; t += 1
            apply_cross_sparse(chi=chi)

            # Twist sandwich around J2
            s = params[t]; t += 1
            apply_twist(s=s)
            theta2 = params[t]; t += 1
            apply_quadratic(theta=theta2, u_vec=self.u2, top_idx=self.top_idx_u2)

            # Optional rank-3 block
            if self.include_third_mode:
                theta3 = params[t]; t += 1
                # third mode support: use union Top-K to keep it sparse
                apply_quadratic(theta=theta3, u_vec=self.u3_resid, top_idx=qml.numpy.array(self.union_top_indices))

            apply_twist(s=-s)

    # -------------------------- utilities --------------------------
    def _default_umodes(self) -> tuple[qml.numpy.ndarray, qml.numpy.ndarray, qml.numpy.ndarray]:
        # Construct three candidate spatial modes (length = n_spatial), normalized
        n = self.n_spatial
        idx = qml.numpy.arange(n)
        half_occ = max(0, self.nelec // 2)
        center = 0.5 * (half_occ - 1 + half_occ) if half_occ > 0 else 0.25 * n

        # u1: Gaussian around HOMO/LUMO boundary
        sigma1 = max(1.0, 0.18 * n)
        u1 = qml.numpy.exp(-0.5 * ((idx - center) / sigma1) ** 2)
        u1 = u1 / (qml.numpy.linalg.norm(u1) + 1e-12)

        # u2: broader, alternating sign
        sigma2 = max(1.0, 0.28 * n)
        alt = qml.numpy.where((idx % 2) == 0, 1.0, -1.0)
        u2 = alt * qml.numpy.exp(-0.5 * ((idx - center) / sigma2) ** 2)
        u2 = u2 / (qml.numpy.linalg.norm(u2) + 1e-12)

        # u3 candidate: two-lobe tails
        left_c = max(0.0, center - 1.4 * sigma1)
        right_c = min(float(n - 1), center + 1.4 * sigma1)
        width = 0.20 * n + 1e-9
        u3 = qml.numpy.exp(-0.5 * ((idx - left_c) / width) ** 2) + qml.numpy.exp(-0.5 * ((idx - right_c) / width) ** 2)
        u3 = u3 / (qml.numpy.linalg.norm(u3) + 1e-12)
        return u1, u2, u3

    def _top_k_indices(self, u_vec: qml.numpy.ndarray, k: int) -> qml.numpy.ndarray:
        k_eff = int(max(1, min(self.n_spatial, k)))
        order = qml.numpy.argsort(qml.numpy.abs(u_vec))[::-1]
        return order[:k_eff]

    def _union_support(self, u1: qml.numpy.ndarray, u2: qml.numpy.ndarray, k: int) -> qml.numpy.ndarray:
        A = set(int(x) for x in self._top_k_indices(u1, k))
        B = set(int(x) for x in self._top_k_indices(u2, k))
        return qml.numpy.array(sorted(A.union(B)))

    def _sparsified_gs(
        self,
        u_candidate: qml.numpy.ndarray,
        bases: list[qml.numpy.ndarray],
        support: qml.numpy.ndarray,
        eps: float,
    ) -> tuple[qml.numpy.ndarray, float]:
        # Project only inside support, keep zeros outside; threshold small coefficients; renormalize
        n = self.n_spatial
        mask = qml.numpy.zeros(n, dtype=bool)
        for p in support:
            mask[int(p)] = True
        r = qml.numpy.where(mask, u_candidate, 0.0)
        # GS inside support
        for b in bases:
            proj = qml.numpy.dot(r[mask], b[mask])
            r = r - qml.numpy.where(mask, proj * b, 0.0)
        # threshold
        r = qml.numpy.where(qml.numpy.abs(r) < eps, 0.0, r)
        norm = qml.numpy.linalg.norm(r)
        if norm > 0:
            r = r / norm
        return r, float(norm)

    def _cross_edge_list(self, A: qml.numpy.ndarray, B: qml.numpy.ndarray) -> list[tuple[int, int]]:
        setA = set(int(x) for x in A)
        setB = set(int(x) for x in B)
        edges = []
        for p in setA:
            for q in setB:
                if p == q:
                    continue
                a, b = (p, q) if p < q else (q, p)
                edges.append((a, b))
        edges = list({(x, y) for (x, y) in edges})
        return sorted(edges)
