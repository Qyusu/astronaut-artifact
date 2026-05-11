from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JPGExact2DirXCurvJ3(BaseVQEAnsatz):
    """S2-BE-2J-PG-Exact2Dir-XCurv+J3 ansatz with hybrid direct-ZZ splitting and twists.

    This class implements the layered ansatz structure described in the idea, with:
      - Two mixing blocks per layer (U_mixA, U_mixB)
      - A pair-twist unitary U_PT with scalar strength per layer and an adjoint scaled by lambda_pt
      - Quadratic diagonal phases e^{-i theta (sum_p u_p N_p)^2} implemented via direct ZZ on top-K orbitals
      - Curvature twist U_twist(s) sandwiching one quadratic block
      - Penalty e^{-i zeta sum_p (N_p-1)^2}
      - Cross-block coupling e^{-i chi sum_{(p,q) in E_cross} (...) N_p N_q}

    Default hyperparameters are data-aware (using electron count and number of spatial orbitals) and
    aim for high accuracy while remaining hardware-agnostic.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of ansatz layers L. Defaults to 2.
        top_k (int | None, optional): number of dominant spatial orbitals for direct-ZZ splitting.
            If None, set automatically to min(8, n_spatial). Defaults to None.
        include_third_mode (bool, optional): include the third quadratic block with u^(3).
            Defaults to True.
        lambda_pt (float, optional): scalar for the inverse pair-twist U_PT(-lambda_pt * kappa).
            Defaults to 0.7.
        ring_entanglement (bool, optional): if True, use periodic ring entanglement in mixers; else chain.
            Defaults to True.
        u_modes (list[qml.numpy.ndarray] | None, optional): predefined [u1, u2, u3] on spatial orbitals.
            If None, sensible defaults are generated from electron count and orbital index. Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        top_k: int | None = None,
        include_third_mode: bool = True,
        lambda_pt: float = 0.7,
        ring_entanglement: bool = True,
        u_modes: list[qml.numpy.ndarray] | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # spatial orbitals and spin mapping
        self.n_spatial = max(1, self.n_qubits // 2)

        # choose electrons for HF preparation (active if available; fallback to total)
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

        # auto top-K selection (hybrid direct-ZZ split)
        self.top_k = int(min(self.n_spatial, 8)) if top_k is None else int(max(1, min(self.n_spatial, top_k)))

        # default u-modes (length n_spatial), normalized
        if u_modes is None or len(u_modes) == 0:
            self.u1, self.u2, self.u3 = self._default_umodes()
        else:
            # pad/trim and normalize
            um = []
            for u in u_modes[:3]:
                u_vec = qml.numpy.array(u, dtype=float)
                if u_vec.shape[0] != self.n_spatial:
                    # adjust length if needed
                    n = min(self.n_spatial, u_vec.shape[0])
                    new_u = qml.numpy.zeros(self.n_spatial)
                    new_u[:n] = u_vec[:n]
                else:
                    new_u = u_vec
                norm = qml.numpy.linalg.norm(new_u)
                if norm > 0:
                    new_u = new_u / norm
                um.append(new_u)
            # ensure 3 modes
            while len(um) < 3:
                um.append(qml.numpy.zeros(self.n_spatial))
            self.u1, self.u2, self.u3 = um[0], um[1], um[2]

        # store other hyperparameters
        self.layers = int(max(1, layers))
        self.include_third_mode = bool(include_third_mode)
        self.lambda_pt = float(lambda_pt)
        self.ring_ent = bool(ring_entanglement)

        # precompute top-K sets and cross edges E_cross from u1 and u2
        self.top_idx_u1 = self._top_k_indices(self.u1, self.top_k)
        self.top_idx_u2 = self._top_k_indices(self.u2, self.top_k)
        self.E_cross = self._cross_edge_list(self.top_idx_u1, self.top_idx_u2)

        # per-layer parameterization
        # order per layer: [mixA_gamma, mixA_phi, kappa, theta1, mixB_gamma, mixB_phi, zeta, chi, s, theta2, (theta3)]
        per_layer = 10 + (1 if self.include_third_mode else 0)
        self.n_params = self.layers * per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the layered ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized (shape: (n_params,)).
        """
        # Hartree-Fock-like reference state on the first 'nelec' spin orbitals
        for w in range(self.nelec):
            qml.X(wires=w)

        # helpers
        def apply_mixer(gamma, phi) -> None:
            # single-qubit mixing then XX entanglement (chain or ring)
            for w in range(self.n_qubits):
                qml.RY(phi=gamma, wires=w)
            last = self.n_qubits - 1
            for i in range(self.n_qubits - 1):
                qml.IsingXX(phi=phi, wires=[i, i + 1])
            if self.ring_ent and self.n_qubits > 2:
                qml.IsingXX(phi=phi, wires=[last, 0])

        def apply_PT(kappa) -> None:
            # pair-twist over top-K dominant spatial orbitals (same-spin ZZ couplings)
            idx = self.top_idx_u1
            for a in range(len(idx)):
                p = int(idx[a])
                for b in range(a + 1, len(idx)):
                    q = int(idx[b])
                    weight = kappa * float(self.u1[p]) * float(self.u1[q])
                    # alpha-alpha and beta-beta couplings
                    w_pa, w_pb = 2 * p, 2 * p + 1
                    w_qa, w_qb = 2 * q, 2 * q + 1
                    if w_pa < self.n_qubits and w_qa < self.n_qubits:
                        qml.IsingZZ(phi=weight, wires=[w_pa, w_qa])
                    if w_pb < self.n_qubits and w_qb < self.n_qubits:
                        qml.IsingZZ(phi=weight, wires=[w_pb, w_qb])

        def apply_quadratic(theta, u_vec: qml.numpy.ndarray) -> None:
            # Implements exp(-i theta (sum_p u_p N_p)^2) up to global phase,
            # restricted to direct-ZZ pairs among top-K spatial orbitals.
            # Map spatial coefficients to spin wires: c_j = u_{spatial(j)}
            top_set = set(int(x) for x in self._top_k_indices(u_vec, self.top_k))
            # boolean mask per wire: belongs to top-K spatial set
            in_top = [False] * self.n_qubits
            for p in top_set:
                w0, w1 = 2 * p, 2 * p + 1
                if w0 < self.n_qubits:
                    in_top[w0] = True
                if w1 < self.n_qubits:
                    in_top[w1] = True
            def coeff_for_wire(w: int) -> float:
                p = w // 2
                return float(u_vec[p])
            # pairwise ZZ with phi = theta * c_i * c_j
            for i in range(self.n_qubits - 1):
                if not in_top[i]:
                    continue
                ci = coeff_for_wire(i)
                for j in range(i + 1, self.n_qubits):
                    if not in_top[j]:
                        continue
                    cj = coeff_for_wire(j)
                    phi_ij = theta * ci * cj
                    qml.IsingZZ(phi=phi_ij, wires=[i, j])

        def apply_penalty_zeta(zeta) -> None:
            # e^{-i zeta sum_p (N_p - 1)^2} = [single-qubit RZ terms] * [alpha-beta ZZ with phi=zeta] up to global
            for p in range(self.n_spatial):
                w_a, w_b = 2 * p, 2 * p + 1
                if w_a < self.n_qubits:
                    qml.RZ(phi=zeta, wires=w_a)  # implements e^{+i zeta n} up to global phase
                if w_b < self.n_qubits:
                    qml.RZ(phi=zeta, wires=w_b)
                if w_a < self.n_qubits and w_b < self.n_qubits:
                    qml.IsingZZ(phi=zeta, wires=[w_a, w_b])  # corresponds to -i*2*zeta n_a n_b part

        def apply_cross_coupling(chi) -> None:
            # e^{-i chi sum_{(p,q) in E_cross} (u1_p u2_q + u2_p u1_q) N_p N_q}
            for (p, q) in self.E_cross:
                coeff = float(self.u1[p]) * float(self.u2[q]) + float(self.u2[p]) * float(self.u1[q])
                phi_pair = 0.5 * chi * coeff
                wp = [2 * p, 2 * p + 1]
                wq = [2 * q, 2 * q + 1]
                for a in range(2):
                    for b in range(2):
                        w1, w2 = wp[a], wq[b]
                        if w1 < self.n_qubits and w2 < self.n_qubits:
                            qml.IsingZZ(phi=phi_pair, wires=[w1, w2])

        def apply_twist(s) -> None:
            for w in range(self.n_qubits):
                qml.RX(phi=s, wires=w)

        # iterate layers and apply blocks
        t = 0
        for _ in range(self.layers):
            # mixA
            mixA_gamma = params[t]; t += 1
            mixA_phi = params[t]; t += 1
            apply_mixer(gamma=mixA_gamma, phi=mixA_phi)

            # U_PT(kappa)
            kappa = params[t]; t += 1
            apply_PT(kappa=kappa)

            # first quadratic with u1
            theta1 = params[t]; t += 1
            apply_quadratic(theta=theta1, u_vec=self.u1)

            # U_PT(-lambda_pt * kappa)
            apply_PT(kappa=-(self.lambda_pt * kappa))

            # mixB
            mixB_gamma = params[t]; t += 1
            mixB_phi = params[t]; t += 1
            apply_mixer(gamma=mixB_gamma, phi=mixB_phi)

            # penalty and cross
            zeta = params[t]; t += 1
            apply_penalty_zeta(zeta=zeta)

            chi = params[t]; t += 1
            apply_cross_coupling(chi=chi)

            # twist sandwich around quadratic with u2
            s = params[t]; t += 1
            apply_twist(s=s)
            theta2 = params[t]; t += 1
            apply_quadratic(theta=theta2, u_vec=self.u2)
            apply_twist(s=-s)

            # optional third quadratic with u3
            if self.include_third_mode:
                theta3 = params[t]; t += 1
                apply_quadratic(theta=theta3, u_vec=self.u3)

    # --------------------------
    # internal utilities
    # --------------------------
    def _default_umodes(self) -> tuple[qml.numpy.ndarray, qml.numpy.ndarray, qml.numpy.ndarray]:
        import math

        n = self.n_spatial
        idx = qml.numpy.arange(n)
        # center near HOMO/LUMO boundary
        half_occ = max(0, self.nelec // 2)
        center = 0.5 * (half_occ - 1 + half_occ) if half_occ > 0 else 0.25 * n

        # u1: localized Gaussian around boundary (moderate sigma)
        sigma1 = max(1.0, 0.18 * n)
        u1 = qml.numpy.exp(-0.5 * ((idx - center) / sigma1) ** 2)
        u1 = u1 / (qml.numpy.linalg.norm(u1) + 1e-12)

        # u2: alternating-sign broader mode (capturing cross structure)
        sigma2 = max(1.0, 0.28 * n)
        alt = qml.numpy.where((idx % 2) == 0, 1.0, -1.0)
        u2 = alt * qml.numpy.exp(-0.5 * ((idx - center) / sigma2) ** 2)
        u2 = u2 / (qml.numpy.linalg.norm(u2) + 1e-12)

        # u3: two-lobe mode to capture tails (mixture of Gaussians)
        left_c = max(0.0, center - 1.5 * sigma1)
        right_c = min(float(n - 1), center + 1.5 * sigma1)
        u3 = qml.numpy.exp(-0.5 * ((idx - left_c) / (0.22 * n + 1e-9)) ** 2) \
            + qml.numpy.exp(-0.5 * ((idx - right_c) / (0.22 * n + 1e-9)) ** 2)
        u3 = u3 / (qml.numpy.linalg.norm(u3) + 1e-12)

        return u1, u2, u3

    def _top_k_indices(self, u_vec: qml.numpy.ndarray, k: int) -> qml.numpy.ndarray:
        # return top-k spatial indices by |u|
        k_eff = int(max(1, min(self.n_spatial, k)))
        order = qml.numpy.argsort(qml.numpy.abs(u_vec))[::-1]
        return order[:k_eff]

    def _cross_edge_list(self, A: qml.numpy.ndarray, B: qml.numpy.ndarray) -> list[tuple[int, int]]:
        # all unique unordered pairs between sets A and B (p != q)
        setA = set(int(x) for x in A)
        setB = set(int(x) for x in B)
        edges: list[tuple[int, int]] = []
        for p in setA:
            for q in setB:
                if p == q:
                    continue
                if p < q:
                    edges.append((p, q))
                else:
                    edges.append((q, p))
        # deduplicate
        edges = list({(min(p, q), max(p, q)) for (p, q) in edges})
        return sorted(edges)
