from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMSFMkG3CT(BaseVQEAnsatz):
    """ASMS-FM-κG3-CT ansatz (asymmetric sandwich with harmonic modulation, SU(2) block, and κ-tied pair transport).

    Design highlights:
      - Number of trainable parameters independent of system size (qubit count).
      - Pre/Jastrow/Post asymmetric mini-sandwich with spatial harmonic modulation.
      - SU(2)-aware orbital-rotation Trotter block.
      - Pair transport for distances 1, 2, and 3 with optional κ-tying (α3 = κ * α2).
      - Optional OV exchange layer with a shared angle and phase across selected OV edges.

    Defaults are chosen to be robust and accurate across small/medium active spaces while
    remaining device-agnostic.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        blocks (int, optional): number of ASMS blocks B. Default is 3.
        distances (list[int], optional): set of spatial distances D used in exchange/Jastrow
            mini-sandwich layers. Default is [1, 2]. Distances that exceed the number of
            available spatial orbitals are ignored gracefully.
        n_trotter_su2 (int, optional): number of Trotter steps in the SU(2) orbital-rotation
            sub-block. Default is 2.
        tie_kappa (bool, optional): whether to tie α3 = κ * α2 (no extra parameter).
            Default True.
        kappa_value (float, optional): κ value when tie_kappa is True. Default 0.6.
        include_ov_exchange (bool, optional): include OV exchange mixer per block.
            Default True.
        max_ov_edges (int | None, optional): max number of OV edges to include. If None,
            uses min(N_occ, N_virt). Default None.
        include_cross_spin_jastrow (bool, optional): include cross-spin (α-β) Jastrow terms
            in addition to αα and ββ pairs. Default False (keeps cost low and symmetry-tied).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 3,
        distances: list[int] | None = None,
        n_trotter_su2: int = 2,
        tie_kappa: bool = True,
        kappa_value: float = 0.6,
        include_ov_exchange: bool = True,
        max_ov_edges: int | None = None,
        include_cross_spin_jastrow: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes (use only allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Prefer active counts if available, else fall back
        so_act = self.hamiltonian.get_active_spin_orbitals()
        so_all = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals: int = so_act if (isinstance(so_act, int) and so_act > 0) else so_all
        if not isinstance(self.n_spin_orbitals, int) or self.n_spin_orbitals <= 0:
            # Fallback to n_qubits if spin-orbital count is unavailable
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
        self.n_trotter_su2: int = max(1, int(n_trotter_su2))
        self.tie_kappa: bool = bool(tie_kappa)
        self.kappa_value: float = float(kappa_value)
        self.include_ov_exchange: bool = bool(include_ov_exchange)
        self.max_ov_edges: int | None = max_ov_edges if (max_ov_edges is None) else max(0, int(max_ov_edges))
        self.include_cross_spin_jastrow: bool = bool(include_cross_spin_jastrow)

        # Effective distances allowed by current spatial orbital count
        self._eff_distances: list[int] = [
            d for d in self.distances if isinstance(d, int) and d > 0 and d < max(1, self.n_spatial_orbitals)
        ]

        # OV edges: construct a simple, deterministic occupied-virtual pairing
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

        # Parameter counting (independent of n_qubits; only depends on hyperparameters and availability)
        per_d_params = 9 * len(self._eff_distances)  # pre(3) + jastrow(3) + post(3)
        pair_params = 2 + (0 if self.tie_kappa else 1)  # alpha1, alpha2, (alpha3 if untied)
        su2_params = 1
        ov_params = 2 if (self.include_ov_exchange and len(self.ov_edges) > 0) else 0
        per_block = per_d_params + pair_params + su2_params + ov_params
        self.n_params = self.blocks * per_block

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
            qml.BasisState(state=bitstr, wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-FM-κG3-CT ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of shape (n_params,).
                Ordering per block b:
                  - For each d in effective distances:
                      pre:  [theta_pre_base_d, a_pre_d, b_pre_d]
                      jas:  [gamma_base_d, c_gamma_d, d_gamma_d]
                      post: [theta_post_base_d, a_post_d, b_post_d]
                  - SU2:  [beta1]
                  - Pair: [alpha1, alpha2, (alpha3 if untied)]
                  - OV:   [theta_exch, phi_exch] if OV edges exist and enabled
        """
        # Prepare reference state
        self._prepare_hf()

        N_sp = self.n_spatial_orbitals
        if N_sp <= 0:
            return

        p = 0
        two_pi_over_N = (2.0 * qml.numpy.pi) / max(1, N_sp)

        for b in range(self.blocks):
            # Asymmetric mini-sandwich with harmonic modulation
            for d in self._eff_distances:
                # Parameters for this distance in this block
                theta_pre_base = params[p]; p += 1
                a_pre = params[p]; p += 1
                b_pre = params[p]; p += 1

                gamma_base = params[p]; p += 1
                c_gamma = params[p]; p += 1
                d_gamma = params[p]; p += 1

                theta_post_base = params[p]; p += 1
                a_post = params[p]; p += 1
                b_post = params[p]; p += 1

                # Sweep across spatial orbitals
                for i in range(0, max(0, N_sp - d)):
                    phase = two_pi_over_N * i
                    cph = qml.numpy.cos(phase)
                    sph = qml.numpy.sin(phase)

                    theta_pre_i = theta_pre_base + a_pre * cph + b_pre * sph
                    gamma_i = gamma_base + c_gamma * cph + d_gamma * sph
                    theta_post_i = theta_post_base + a_post * cph + b_post * sph

                    # Pre: spin-tied single-excitation (Givens/XY) on alpha and beta channels
                    wa = self._alpha(i)
                    wb = self._alpha(i + d)
                    path_a = self._path(wa, wb)
                    qml.FermionicSingleExcitation(weight=theta_pre_i, wires=path_a)

                    wa = self._beta(i)
                    wb = self._beta(i + d)
                    path_b = self._path(wa, wb)
                    qml.FermionicSingleExcitation(weight=theta_pre_i, wires=path_b)

                    # Jastrow (number-number) approximated by ZZ couplings on same-spin channels
                    qml.IsingZZ(phi=gamma_i, wires=[self._alpha(i), self._alpha(i + d)])
                    qml.IsingZZ(phi=gamma_i, wires=[self._beta(i), self._beta(i + d)])
                    if self.include_cross_spin_jastrow:
                        qml.IsingZZ(phi=gamma_i * 0.5, wires=[self._alpha(i), self._beta(i + d)])
                        qml.IsingZZ(phi=gamma_i * 0.5, wires=[self._beta(i), self._alpha(i + d)])

                    # Post: spin-tied single-excitation again
                    wa = self._alpha(i)
                    wb = self._alpha(i + d)
                    path_a = self._path(wa, wb)
                    qml.FermionicSingleExcitation(weight=theta_post_i, wires=path_a)

                    wa = self._beta(i)
                    wb = self._beta(i + d)
                    path_b = self._path(wa, wb)
                    qml.FermionicSingleExcitation(weight=theta_post_i, wires=path_b)

            # SU(2)-aware orbital-rotation Trotter block (nearest-neighbor orbitals)
            beta1 = params[p]; p += 1
            if N_sp >= 2:
                step = beta1 / float(self.n_trotter_su2)
                for _ in range(self.n_trotter_su2):
                    for i in range(N_sp - 1):
                        qml.OrbitalRotation(
                            phi=step,
                            wires=[self._alpha(i), self._beta(i), self._alpha(i + 1), self._beta(i + 1)],
                        )

            # Pair transport (double-excitation) for d=1,2,3 with κ-tying option
            alpha1 = params[p]; p += 1
            alpha2 = params[p]; p += 1
            if self.tie_kappa:
                alpha3 = self.kappa_value * alpha2
            else:
                alpha3 = params[p]; p += 1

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
                        weight=alpha3,
                        wires1=[self._alpha(i), self._beta(i)],
                        wires2=[self._alpha(i + 3), self._beta(i + 3)],
                    )

            # OV exchange mixer (shared angle/phase across selected edges)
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

        # No measurements here; measurement handled by external cost construction
