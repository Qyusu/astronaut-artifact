from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPD_perp_CAS_iSAG_R2_LRJ(BaseVQEAnsatz):
    """TwinPD⊥-CAS-iSAG-R2-LRJ (Stable-SVD, Spin-Safe, Topology-Aware).

    Generator sequence (independent of qubit count N):
      U_PD^(1) -> U_CAS -> U_G^{SA,loc} -> U_PD^(2) -> U_G^{SA,R2} -> U_J^{LR1} -> U_J^{res}

    Spin symmetry is preserved by construction via spin-paired pruning: all spatial edges
    are applied to both spin sectors with identical angles, and Jastrow terms act on
    (n_{pα}+n_{pβ}). Mapping/topology awareness is handled in preprocessing (edge selection),
    while the circuit uses native PennyLane Ising and rotation primitives.

    Hyperparameters choose accurate yet bounded resource defaults, scaling ~O(N·d).

    Args:
        device: target device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        k_max (Optional[int]): cap for PD candidate count per stage. Default None -> min(8, ceil(N/4)).
        use_bk (bool): planning flag for mapping choice (BK preferred). Not used in circuit. Default True.
        tau_sv (float): Stable-SVD threshold proxy (not used without integrals). Default 1e-6.
        lr_mixing (bool): enable partial-variational mixing in LR1 (adds 1 parameter alpha). Default True.
        lr_s (int): LR1 sparsity degree s (pairs per mode ~ min(M*s, 4M)). Default 5.
        pd_sigma (float): Gaussian distance falloff for PD edge weights. Default 1.0.
        bonds (Optional[int]): number of CAS bonds around HOMO-LUMO. Default None -> ceil(M/6).
        residual_range (int): J_res range in spatial sites (1 means nearest neighbors). Default 1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        k_max: Optional[int] = None,
        use_bk: bool = True,
        tau_sv: float = 1e-6,
        lr_mixing: bool = True,
        lr_s: int = 5,
        pd_sigma: float = 1.0,
        bonds: Optional[int] = None,
        residual_range: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # electrons and spatial orbitals
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        self.nelec = max(0, min(nelec, self.n_qubits))
        self.M = max(1, self.n_qubits // 2)  # spatial orbitals (assume spin-interleaved wires)

        # defaults derived from N
        N = self.n_qubits
        if k_max is None:
            k_max = max(1, min(8, (N + 3) // 4))
        self.k_max = int(k_max)
        self.use_bk = bool(use_bk)
        self.tau_sv = float(tau_sv)
        self.lr_mixing = bool(lr_mixing)
        self.lr_s = int(max(1, lr_s))
        self.pd_sigma = float(max(1e-8, pd_sigma))
        self.residual_range = int(max(1, residual_range))

        # Determine HOMO/LUMO and CAS bond count
        n_alpha = max(0, self.nelec // 2)
        self.homo = max(0, min(self.M - 1, n_alpha - 1))
        self.lumo = max(0, min(self.M - 1, n_alpha))
        if bonds is None:
            bonds = max(1, (self.M + 5) // 6)
        self.bonds = int(max(1, bonds))

        # Build edge sets and weights
        self.pd1_pairs, self.pd1_weights = self._build_pd_stage(stage=1)
        self.pd2_pairs, self.pd2_weights = self._build_pd_stage(stage=2, used=set(self.pd1_pairs))
        self.K1 = len(self.pd1_pairs) if self.pd1_pairs else 0
        self.K2 = len(self.pd2_pairs) if self.pd2_pairs else 0

        self.cas_bonds = self._build_cas_bonds()
        self.loc_pairs = self._build_local_edges()
        self.r2_pairs = self._build_r2_edges()

        # LR1 stable vector (spin-symmetric): base and alternative (for mixing)
        self.lr_base_vec, self.lr_alt_vec = self._init_lr1_vectors()
        self.lr_pairs = self._build_lr_pairs()

        # Residual Jastrow spatial pairs
        self.res_pairs = self._build_residual_pairs()

        # Parameter count
        mix_extra = 1 if self.lr_mixing else 0
        # Order: [PD1:K1] + [CAS:3] + [G_loc:2] + [PD2:K2] + [G_R2:1] + [LR1:1+mix] + [J_res:1]
        self.n_params = self.K1 + 3 + 2 + self.K2 + 1 + (1 + mix_extra) + 1

    # -----------------
    # Circuit
    # -----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply TwinPD⊥-CAS-iSAG-R2-LRJ ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters with shape (n_params,).
        """
        qnp = qml.numpy

        # Prepare Hartree-Fock state (occupation of first nelec spin orbitals)
        occ = qnp.zeros((self.n_qubits,), dtype=int)
        if self.nelec > 0:
            for i in range(self.nelec):
                occ[i] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

        # wire helpers (spin-interleaved)
        def w_up(p: int) -> int:
            return 2 * p

        def w_dn(p: int) -> int:
            return 2 * p + 1

        def apply_xy(w1: int, w2: int, angle: float) -> None:
            # Spin-adapted matchgate: exp[-i angle/2 (XX+YY)] via XX and YY
            if w1 < self.n_qubits and w2 < self.n_qubits:
                qml.IsingXX(phi=angle, wires=(w1, w2))
                qml.IsingYY(phi=angle, wires=(w1, w2))

        def apply_density_pair(p: int, q: int, angle: float) -> None:
            # Implement ZZ gadgets for (n_p_total)(n_q_total) with spin-safe pairs.
            # Use four ZZ terms to act on both spins (coefficient absorbed into angle).
            uu = (w_up(p), w_up(q))
            ud = (w_up(p), w_dn(q))
            du = (w_dn(p), w_up(q))
            dd = (w_dn(p), w_dn(q))
            if uu[0] < self.n_qubits and uu[1] < self.n_qubits:
                qml.IsingZZ(phi=angle, wires=uu)
            if ud[0] < self.n_qubits and ud[1] < self.n_qubits:
                qml.IsingZZ(phi=angle, wires=ud)
            if du[0] < self.n_qubits and du[1] < self.n_qubits:
                qml.IsingZZ(phi=angle, wires=du)
            if dd[0] < self.n_qubits and dd[1] < self.n_qubits:
                qml.IsingZZ(phi=angle, wires=dd)

        idx = 0

        # U_PD^(1)
        for r in range(self.K1):
            eta_r = params[idx]; idx += 1
            (p, q) = self.pd1_pairs[r]
            w = self.pd1_weights[r]
            ang = eta_r * w
            apply_xy(w_up(p), w_up(q), angle=ang)
            apply_xy(w_dn(p), w_dn(q), angle=ang)

        # U_CAS: bonds around HOMO/LUMO, global angles (theta, phi, zeta)
        theta = params[idx]; idx += 1
        phi = params[idx]; idx += 1
        zeta = params[idx]; idx += 1
        for (p, q) in self.cas_bonds:
            apply_xy(w_up(p), w_up(q), angle=theta)
            apply_xy(w_dn(p), w_dn(q), angle=theta)
            # number difference phases (apply +phi on p, -phi on q, both spins)
            qml.RZ(phi=phi, wires=w_up(p))
            qml.RZ(phi=phi, wires=w_dn(p))
            qml.RZ(phi=-phi, wires=w_up(q))
            qml.RZ(phi=-phi, wires=w_dn(q))
            # density-density coupling (spin-safe across total densities)
            apply_density_pair(p, q, angle=zeta)

        # U_G^{SA,loc}: nearest-neighbor spatial edges (same-spin matchgates) + uniform on-site Z phases
        kappa_loc = params[idx]; idx += 1
        lambda_loc = params[idx]; idx += 1
        for (p, q) in self.loc_pairs:
            apply_xy(w_up(p), w_up(q), angle=kappa_loc)
            apply_xy(w_dn(p), w_dn(q), angle=kappa_loc)
        for p in range(self.M):
            qml.RZ(phi=lambda_loc, wires=w_up(p))
            qml.RZ(phi=lambda_loc, wires=w_dn(p))

        # U_PD^(2)
        for r in range(self.K2):
            eta_r2 = params[idx]; idx += 1
            (p, q) = self.pd2_pairs[r]
            w = self.pd2_weights[r]
            ang = eta_r2 * w
            apply_xy(w_up(p), w_up(q), angle=ang)
            apply_xy(w_dn(p), w_dn(q), angle=ang)

        # U_G^{SA,R2}: range-2 edges (same-spin)
        kappa_r2 = params[idx]; idx += 1
        for (p, q) in self.r2_pairs:
            apply_xy(w_up(p), w_up(q), angle=kappa_r2)
            apply_xy(w_dn(p), w_dn(q), angle=kappa_r2)

        # U_J^{LR1}: stable vector (with optional mixing) + sparsified ZZ over spatial pairs
        a = params[idx]; idx += 1
        if self.lr_mixing:
            alpha = params[idx]; idx += 1
        else:
            alpha = 0.0
        c = qnp.cos(alpha)
        s = qnp.sin(alpha)
        v = c * self.lr_base_vec + s * self.lr_alt_vec  # length M, spin-symmetric
        v_sum = qnp.sum(v)
        # single-qubit phases (both spins): proportional to v_p * sum(v)
        for p in range(self.M):
            angle_p = -a * v[p] * v_sum
            qml.RZ(phi=angle_p, wires=w_up(p))
            qml.RZ(phi=angle_p, wires=w_dn(p))
        # pruned ZZ over spatial pairs with four spin-combos each
        for (p, q) in self.lr_pairs:
            ang_pq = a * (v[p] * v[q])
            apply_density_pair(p, q, angle=ang_pq)

        # U_J^{res}: residual edges up to the specified range (spin-symmetric total-density coupling)
        delta = params[idx]; idx += 1
        # expand to all four spin-combos per spatial edge plus balancing single-Z phases for endpoints
        for (p, q) in self.res_pairs:
            apply_density_pair(p, q, angle=delta)

    # -----------------
    # Helper builders
    # -----------------
    def _build_pd_stage(self, stage: int, used: Optional[set] = None) -> Tuple[List[Tuple[int, int]], List[float]]:
        """Build PD stage spatial pairs and weights near HOMO-LUMO with Gaussian decay.
        Returns a list of spatial pairs (p<q) and corresponding weights.
        """
        if used is None:
            used = set()
        M = self.M
        homo, lumo = self.homo, self.lumo
        pairs: List[Tuple[int, int]] = []
        weights: List[float] = []

        # seed with HOMO-LUMO if distinct
        def add_pair(p: int, q: int) -> None:
            if p == q:
                return
            if p > q:
                p, q = q, p
            if p < 0 or q >= M:
                return
            key = (p, q)
            if key in used:
                return
            if key in pairs:
                return
            import math
            dist = float(abs(q - p))
            w = math.exp(-0.5 * (dist / max(1e-9, self.pd_sigma)) ** 2)
            pairs.append(key)
            weights.append(float(w))

        if M >= 2 and homo != lumo:
            add_pair(homo, lumo)

        # fill remaining up to k_max by exploring neighbors around HOMO/LUMO
        r = 1
        while len(pairs) < self.k_max and r < 2 * M:
            # alternate expanding on occupied and virtual sides
            add_pair(max(0, homo - r), min(M - 1, lumo + r))
            add_pair(max(0, homo - r), max(0, homo - r + 1))  # occ-Occ
            add_pair(min(M - 1, lumo + r), min(M - 1, lumo + r - 1))  # virt-Virt
            r += 1

        # Stage-2 orthogonalization proxy: drop pairs already used by stage-1
        if stage == 2:
            filtered_pairs: List[Tuple[int, int]] = []
            filtered_weights: List[float] = []
            for (pq, w) in zip(pairs, weights):
                if pq not in used:
                    filtered_pairs.append(pq)
                    filtered_weights.append(w)
            pairs, weights = filtered_pairs, filtered_weights

        # Truncate to at least 1 pair if available
        if len(pairs) > self.k_max:
            pairs = pairs[: self.k_max]
            weights = weights[: self.k_max]
        return pairs, weights

    def _build_cas_bonds(self) -> List[Tuple[int, int]]:
        """CAS(2,2)-like bonds around HOMO/LUMO (size = bonds)."""
        M = self.M
        homo, lumo = self.homo, self.lumo
        B: List[Tuple[int, int]] = []
        if M < 2:
            return B
        # always include HOMO-LUMO if distinct
        if homo != lumo:
            B.append((min(homo, lumo), max(homo, lumo)))
        # add symmetric neighbors
        r = 1
        while len(B) < self.bonds and r < M:
            p = max(0, homo - r)
            q = min(M - 1, lumo + r)
            if p != q and (p, q) not in B:
                B.append((min(p, q), max(p, q)))
            r += 1
        return B

    def _build_local_edges(self) -> List[Tuple[int, int]]:
        """Local spin-adapted edges (nearest neighbors in spatial index)."""
        M = self.M
        edges: List[Tuple[int, int]] = []
        for i in range(M - 1):
            edges.append((i, i + 1))
        return edges

    def _build_r2_edges(self) -> List[Tuple[int, int]]:
        """Range-2 spin-adapted edges (distance two)."""
        M = self.M
        edges: List[Tuple[int, int]] = []
        for i in range(M - 2):
            edges.append((i, i + 2))
        return edges

    def _init_lr1_vectors(self) -> Tuple[qml.numpy.ndarray, qml.numpy.ndarray]:
        """Stable LR1 vectors on spatial orbitals (length M):
           base: occupied vs virtual contrast; alt: smooth ramp.
        """
        qnp = qml.numpy
        M = self.M
        # occupied mask from HF
        occ_spatial = qnp.zeros((M,), dtype=float)
        n_alpha = max(0, self.nelec // 2)
        if n_alpha > 0:
            for i in range(min(M, n_alpha)):
                occ_spatial[i] = 1.0
        v_base = 1.0 - 2.0 * occ_spatial
        # normalize
        nb = float(qnp.linalg.norm(v_base) + 1e-12)
        v_base = v_base / nb
        # alt ramp
        if M > 1:
            ramp = qnp.linspace(-1.0, 1.0, M)
        else:
            ramp = qnp.array([0.0])
        na = float(qnp.linalg.norm(ramp) + 1e-12)
        v_alt = ramp / na
        return v_base, v_alt

    def _build_lr_pairs(self) -> List[Tuple[int, int]]:
        """Pruned LR1 spatial pairs based on |v_p v_q| score with cap ~ min(M*s, 4M)."""
        import math

        M = self.M
        v = self.lr_base_vec
        scored: List[Tuple[float, int, int]] = []
        for p in range(M - 1):
            vp = float(v[p])
            for q in range(p + 1, M):
                scored.append((abs(vp * float(v[q])), p, q))
        scored.sort(key=lambda x: x[0], reverse=True)
        s_pairs = max(1, min(M * self.lr_s, 4 * M))
        pairs = [(p, q) for (_, p, q) in scored[: s_pairs]]
        return pairs

    def _build_residual_pairs(self) -> List[Tuple[int, int]]:
        """Residual Jastrow spatial edges up to provided range (spin-symmetric)."""
        M = self.M
        R = self.residual_range
        pairs: List[Tuple[int, int]] = []
        for d in range(1, R + 1):
            for p in range(M - d):
                q = p + d
                pairs.append((p, q))
        return pairs
