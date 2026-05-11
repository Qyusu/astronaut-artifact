from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMSFMkG3MinV3(BaseVQEAnsatz):
    """ASMS-FM-κG3-Min-v3 ansatz (asymmetric sandwich, harmonics up to k=2, κ-tying with δ, OV exchange).

    Number of trainable parameters is independent of the number of qubits.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        blocks (int, optional): number of ASMS blocks B. Default 3.
        distances (list[int] | None, optional): spatial distances D for exchange/Jastrow layers. Default [1, 2].
        n_harmonics (int, optional): number of spatial harmonics k per distance (1 or 2 recommended). Default 2.
        include_su2 (bool, optional): include a small SU(2)-aware orbital-rotation sublayer per block. Default True.
        n_trotter_su2 (int, optional): Trotter steps in the SU(2) sublayer. Default 2.
        include_cross_spin_jastrow (bool, optional): include cross-spin ZZ Jastrow terms. Default True.
        include_ov_exchange (bool, optional): include occupied-virtual (OV) exchange mixer per block. Default True.
        max_ov_edges (int | None, optional): maximum number of OV edges to include. If None, use min(n_occ, n_virt). Default None.
        kappa_mode (str, optional): 'signed' uses κ = κ_max * tanh(κ_raw); 'positive' uses κ = κ_max * sigmoid(κ_raw). Default 'signed'.
        kappa_max (float, optional): maximum |κ| after squashing. Default 5.0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 3,
        distances: list[int] | None = None,
        n_harmonics: int = 2,
        include_su2: bool = True,
        n_trotter_su2: int = 2,
        include_cross_spin_jastrow: bool = True,
        include_ov_exchange: bool = True,
        max_ov_edges: int | None = None,
        kappa_mode: str = "signed",
        kappa_max: float = 5.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (only via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        so_act = self.hamiltonian.get_active_spin_orbitals()
        so_all = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals: int = so_act if (isinstance(so_act, int) and so_act > 0) else so_all
        if not isinstance(self.n_spin_orbitals, int) or self.n_spin_orbitals <= 0:
            self.n_spin_orbitals = self.n_qubits
        self.n_spatial_orbitals: int = max(0, self.n_spin_orbitals // 2)

        e_act = self.hamiltonian.get_active_electrons()
        e_all = self.hamiltonian.get_electrons()
        self.n_electrons: int = e_act if (isinstance(e_act, int) and e_act > 0) else e_all
        if not isinstance(self.n_electrons, int) or self.n_electrons < 0:
            self.n_electrons = 0

        # Hyperparameters
        self.blocks: int = max(1, int(blocks))
        self.distances: list[int] = distances if distances is not None else [1, 2]
        self.n_harmonics: int = max(1, int(n_harmonics))
        self.include_su2: bool = bool(include_su2)
        self.n_trotter_su2: int = max(1, int(n_trotter_su2))
        self.include_cross_spin_jastrow: bool = bool(include_cross_spin_jastrow)
        self.include_ov_exchange: bool = bool(include_ov_exchange)
        self.max_ov_edges: int | None = max_ov_edges if (max_ov_edges is None) else max(0, int(max_ov_edges))
        self.kappa_mode: str = str(kappa_mode)
        self.kappa_max: float = float(kappa_max)

        # Effective distances for current number of spatial orbitals
        self._eff_distances: list[int] = [
            d for d in self.distances if isinstance(d, int) and d > 0 and d < max(1, self.n_spatial_orbitals)
        ]

        # Deterministic OV edges selection (shared angles across edges; no extra params with more edges)
        n_occ_sp = max(0, min(self.n_spatial_orbitals, self.n_electrons // 2))
        n_virt_sp = max(0, self.n_spatial_orbitals - n_occ_sp)
        max_edges = (
            min(n_occ_sp, n_virt_sp) if self.max_ov_edges is None else min(self.max_ov_edges, n_occ_sp, n_virt_sp)
        )
        self.ov_edges: list[tuple[int, int]] = []
        if max_edges > 0:
            for o in range(max_edges):
                v = n_occ_sp + (o % max(1, n_virt_sp))
                if v < self.n_spatial_orbitals:
                    self.ov_edges.append((o, v))

        # Parameter counting per block (independent of n_qubits)
        # For each distance d: pre + jastrow + post; each is [base] + for each harmonic k: (a_k, b_k, phi_k)
        per_layer = 1 + 3 * self.n_harmonics
        per_distance = 3 * per_layer
        pair_params = 4  # alpha1, alpha2, kappa_raw, delta
        su2_params = 1 if self.include_su2 else 0
        ov_params = 2 if (self.include_ov_exchange and len(self.ov_edges) > 0) else 0
        per_block = len(self._eff_distances) * per_distance + pair_params + su2_params + ov_params
        self.n_params = self.blocks * per_block

    # Wire helpers for interleaved (alpha,beta) ordering
    def _alpha(self, i: int) -> int:
        return 2 * i

    def _beta(self, i: int) -> int:
        return 2 * i + 1

    def _path(self, a: int, b: int) -> list[int]:
        if a <= b:
            return list(range(a, b + 1))
        return list(range(a, b - 1, -1))

    def _prepare_hf(self) -> None:
        # Closed-shell HF reference: fill lowest n_electrons spin orbitals
        occ = max(0, min(self.n_electrons, self.n_qubits))
        bitstr = [1] * occ + [0] * max(0, self.n_qubits - occ)
        if len(bitstr) > 0:
            qml.BasisState(state=qml.numpy.array(bitstr, dtype=int), wires=range(self.n_qubits))

    def _squash_kappa(self, kappa_raw: qml.numpy.ndarray) -> qml.numpy.ndarray:
        if self.kappa_mode.lower() == "positive":
            return self.kappa_max * (1.0 / (1.0 + qml.numpy.exp(-kappa_raw)))
        return self.kappa_max * qml.numpy.tanh(kappa_raw)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-FM-κG3-Min-v3 ansatz circuit.

        Parameter order per block b:
          For each distance d in effective distances (ascending):
            - Pre E layer:  [theta0_pre_d] + for k=1..n_harm: [a_pre_{d,k}, b_pre_{d,k}, phi_pre_{d,k}]
            - Jastrow ZZ:  [gamma0_d]     + for k=1..n_harm: [c_{d,k}, d_{d,k}, phi_gam_{d,k}]
            - Post E layer:[theta0_post_d]+ for k=1..n_harm: [a_post_{d,k}, b_post_{d,k}, phi_post_{d,k}]
          - (optional) SU2: [beta1]
          - Pair transport: [alpha1, alpha2, kappa_raw, delta]
          - (optional) OV:  [theta_exch, phi_exch]
        """
        self._prepare_hf()

        N_sp = self.n_spatial_orbitals
        if N_sp <= 0:
            return

        p = 0
        two_pi_over_N = (2.0 * qml.numpy.pi) / max(1, N_sp)

        for _b in range(self.blocks):
            # Distance-resolved asymmetric mini-sandwich with harmonics up to k=n_harmonics
            for d in self._eff_distances:
                # Pre parameters
                theta0_pre = params[p]; p += 1
                a_pre = []
                b_pre = []
                phi_pre = []
                for _k in range(self.n_harmonics):
                    a_pre.append(params[p]); p += 1
                    b_pre.append(params[p]); p += 1
                    phi_pre.append(params[p]); p += 1

                # Jastrow parameters
                gamma0 = params[p]; p += 1
                c_gam = []
                d_gam = []
                phi_gam = []
                for _k in range(self.n_harmonics):
                    c_gam.append(params[p]); p += 1
                    d_gam.append(params[p]); p += 1
                    phi_gam.append(params[p]); p += 1

                # Post parameters
                theta0_post = params[p]; p += 1
                a_post = []
                b_post = []
                phi_post = []
                for _k in range(self.n_harmonics):
                    a_post.append(params[p]); p += 1
                    b_post.append(params[p]); p += 1
                    phi_post.append(params[p]); p += 1

                for i in range(0, max(0, N_sp - d)):
                    # Harmonic modulation
                    theta_pre_i = theta0_pre
                    gamma_i = gamma0
                    theta_post_i = theta0_post
                    for k in range(1, self.n_harmonics + 1):
                        ang = two_pi_over_N * k * i
                        cp = qml.numpy.cos(ang + phi_pre[k - 1])
                        sp = qml.numpy.sin(ang + phi_pre[k - 1])
                        theta_pre_i = theta_pre_i + a_pre[k - 1] * cp + b_pre[k - 1] * sp

                        cg = qml.numpy.cos(ang + phi_gam[k - 1])
                        sg = qml.numpy.sin(ang + phi_gam[k - 1])
                        gamma_i = gamma_i + c_gam[k - 1] * cg + d_gam[k - 1] * sg

                        cpo = qml.numpy.cos(ang + phi_post[k - 1])
                        spo = qml.numpy.sin(ang + phi_post[k - 1])
                        theta_post_i = theta_post_i + a_post[k - 1] * cpo + b_post[k - 1] * spo

                    # Pre E-layer: spin-tied single-excitation (XY-like) on alpha and beta
                    wa = self._alpha(i)
                    wb = self._alpha(i + d)
                    path_a = self._path(wa, wb)
                    qml.FermionicSingleExcitation(weight=theta_pre_i, wires=path_a)

                    wa = self._beta(i)
                    wb = self._beta(i + d)
                    path_b = self._path(wa, wb)
                    qml.FermionicSingleExcitation(weight=theta_pre_i, wires=path_b)

                    # Jastrow ZZ couplings (same-spin + optional cross-spin)
                    qml.IsingZZ(phi=gamma_i, wires=[self._alpha(i), self._alpha(i + d)])
                    qml.IsingZZ(phi=gamma_i, wires=[self._beta(i), self._beta(i + d)])
                    if self.include_cross_spin_jastrow:
                        qml.IsingZZ(phi=0.5 * gamma_i, wires=[self._alpha(i), self._beta(i + d)])
                        qml.IsingZZ(phi=0.5 * gamma_i, wires=[self._beta(i), self._alpha(i + d)])

                    # Post E-layer
                    wa = self._alpha(i)
                    wb = self._alpha(i + d)
                    path_a = self._path(wa, wb)
                    qml.FermionicSingleExcitation(weight=theta_post_i, wires=path_a)

                    wa = self._beta(i)
                    wb = self._beta(i + d)
                    path_b = self._path(wa, wb)
                    qml.FermionicSingleExcitation(weight=theta_post_i, wires=path_b)

            # Optional SU(2)-aware orbital rotations (nearest-neighbour)
            if self.include_su2:
                beta1 = params[p]; p += 1
                if N_sp >= 2:
                    step = beta1 / float(self.n_trotter_su2)
                    for _ in range(self.n_trotter_su2):
                        for i in range(N_sp - 1):
                            qml.OrbitalRotation(
                                phi=step,
                                wires=[self._alpha(i), self._beta(i), self._alpha(i + 1), self._beta(i + 1)],
                            )

            # Pair transport (d=1,2,3) with bounded κ and additive δ for d=3
            alpha1 = params[p]; p += 1
            alpha2 = params[p]; p += 1
            kappa_raw = params[p]; p += 1
            delta = params[p]; p += 1
            kappa = self._squash_kappa(kappa_raw)
            eff_alpha3 = kappa * alpha2 + delta

            if N_sp >= 2:
                for i in range(N_sp - 1):
                    qml.FermionicDoubleExcitation(
                        weight=alpha1,
                        wires1=[self._alpha(i), self._beta(i)],
                        wires2=[self._alpha(i + 1), self._beta(i + 1)],
                    )
            if N_sp >= 3:
                for i in range(N_sp - 2):
                    qml.FermionicDoubleExcitation(
                        weight=alpha2,
                        wires1=[self._alpha(i), self._beta(i)],
                        wires2=[self._alpha(i + 2), self._beta(i + 2)],
                    )
            if N_sp >= 4:
                for i in range(N_sp - 3):
                    qml.FermionicDoubleExcitation(
                        weight=eff_alpha3,
                        wires1=[self._alpha(i), self._beta(i)],
                        wires2=[self._alpha(i + 3), self._beta(i + 3)],
                    )

            # OV exchange mixer with shared parameters across selected edges
            if self.include_ov_exchange and len(self.ov_edges) > 0:
                theta_exch = params[p]; p += 1
                phi_exch = params[p]; p += 1
                for (o, v) in self.ov_edges:
                    if abs(phi_exch) > 0.0:
                        qml.RZ(phi=phi_exch / 2.0, wires=self._alpha(v))
                        qml.RZ(phi=phi_exch / 2.0, wires=self._beta(v))
                        qml.RZ(phi=-phi_exch / 2.0, wires=self._alpha(o))
                        qml.RZ(phi=-phi_exch / 2.0, wires=self._beta(o))
                    qml.OrbitalRotation(
                        phi=theta_exch,
                        wires=[self._alpha(o), self._beta(o), self._alpha(v), self._beta(v)],
                    )

        # No measurements; external cost handles expectations/penalties
