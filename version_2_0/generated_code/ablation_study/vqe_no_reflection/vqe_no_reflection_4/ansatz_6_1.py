from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EchoMinBDOVAnsatz(BaseVQEAnsatz):
    """EchoMin: Identity‑Preserving Echo with Pre‑UA Bond Dimer and OV‑Constrained First Diagonals (EchoMin‑BD‑OV)

    A device-agnostic, identity-preserving echo ansatz featuring:
      - Seed geminal over top occupied–virtual pairs
      - UB/UA exchange layers with two disjoint matchings per spin (angles tied across spins)
      - Distance-binned spin-summed Jastrow, OV-only on layer 1
      - CAS paired-XY composite with two shells per layer
      - CAS–environment bridges with normalized weights (OV-only ZZ in layer 1)
      - Bond-local dimers shared across layers, inserted before UA

    Defaults are chosen to be accurate yet stable across small molecules.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (JW/parity)
        L (int, optional): number of macro-layers. Defaults to 3.
        BJ (int, optional): number of Jastrow distance bins. Defaults to 3.
        kbridge (int, optional): number of environment neighbors per CAS orbital. Defaults to 3.
        Kref (int, optional): number of reference O–V geminal pairs. Defaults to 2.
        max_bonds (int, optional): maximum number of bond dimers to include. Defaults to 3.
        use_permutation (bool, optional): use nontrivial UA permutation via fSWAP echo. Defaults to True.
        weight_sigma (float, optional): decay for bridge weights. Defaults to 1.5.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        kbridge: int = 3,
        Kref: int = 2,
        max_bonds: int = 3,
        use_permutation: bool = True,
        weight_sigma: float = 1.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb <= 0:
            # fallback to n_qubits if spin-orbital count not available
            n_spin_orb = n_qubits
        else:
            # Do not exceed the Hamiltonian's qubit count
            n_spin_orb = min(n_spin_orb, n_qubits)

        # Ensure compatibility with the underlying device wire count to avoid WireError
        dev_num_wires = self._infer_device_num_wires()
        if isinstance(dev_num_wires, int) and dev_num_wires > 0:
            n_spin_orb = min(n_spin_orb, dev_num_wires)

        self.n_qubits = n_spin_orb
        self.m_spatial = self.n_qubits // 2
        self.nelec = self.hamiltonian.get_electrons()

        # Occupied/virtual classification (RHF closed-shell by index)
        self.n_occ_spatial = min(max(self.nelec // 2, 0), self.m_spatial)
        self.O_spatial = list(range(self.n_occ_spatial))
        self.V_spatial = list(range(self.n_occ_spatial, self.m_spatial))

        # Active space (CAS) selection: contiguous window around Fermi
        # Default: at least 4 spatial or all if smaller; capped at m/2 when possible
        if self.m_spatial <= 4:
            mCAS = self.m_spatial
        else:
            mCAS = max(4, self.m_spatial // 2)
        mCAS = min(mCAS, self.m_spatial)
        start = max(0, min(self.n_occ_spatial - mCAS // 2, self.m_spatial - mCAS))
        self.cas_indices: List[int] = list(range(start, start + mCAS))
        cas_set = set(self.cas_indices)
        self.env_indices: List[int] = [i for i in range(self.m_spatial) if i not in cas_set]

        # Exchange matchings on spatial chain (two disjoint matchings):
        # matching0: (0,1),(2,3),...; matching1: (1,2),(3,4),
        self.ex_pairs: List[Tuple[int, int]] = []
        if self.m_spatial >= 2:
            self.ex_pairs += [(i, i + 1) for i in range(0, self.m_spatial - 1, 2)]
            self.ex_pairs += [(i, i + 1) for i in range(1, self.m_spatial - 1, 2)]
        self.ex_pairs_count = len(self.ex_pairs)

        # Jastrow binning by distance |i-j|
        self.BJ = max(1, int(BJ))
        self.max_dist = max(0, self.m_spatial - 1)
        self.bin_step = 1 if self.BJ <= 1 else max(1, (self.max_dist + self.BJ - 1) // self.BJ)

        # Bond dimers: pair top |O| with top |V| greedy by index
        nb_possible = min(len(self.O_spatial), len(self.V_spatial))
        self.bonds: List[Tuple[int, int]] = []
        nb_select = min(max_bonds, nb_possible)
        for k in range(nb_select):
            b = self.O_spatial[-(k + 1)]
            a = self.V_spatial[k]
            self.bonds.append((b, a))

        # Reference geminal pairs: top Kref O–V by index
        self.kref_eff = min(Kref, nb_possible)
        self.gem_pairs: List[Tuple[int, int]] = []
        for k in range(self.kref_eff):
            o = self.O_spatial[-(k + 1)]
            v = self.V_spatial[k]
            self.gem_pairs.append((o, v))

        # Paired-XY shells over CAS (two disjoint shell matchings by default)
        cas = self.cas_indices
        self.shell1_pairs: List[Tuple[int, int]] = [(cas[i], cas[i + 1]) for i in range(0, max(0, len(cas) - 1), 2)]
        self.shell2_pairs: List[Tuple[int, int]] = [(cas[i], cas[i + 1]) for i in range(1, max(0, len(cas) - 1), 2)]

        # Bridge neighbors per CAS orbital with normalized weights
        self.kbridge = max(0, int(kbridge))
        self.weight_sigma = float(weight_sigma) if weight_sigma is not None else 1.5
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_indices:
            candidates = []
            for Q in self.env_indices:
                d = abs(P - Q)
                w = 1.0 / (d + 1.0) + 0.3 * qml.numpy.exp(-d / self.weight_sigma)
                candidates.append((Q, float(w)))
            candidates.sort(key=lambda x: x[1], reverse=True)
            sel = candidates[: self.kbridge] if self.kbridge > 0 else []
            s = sum(w for _, w in sel) if sel else 1.0
            self.bridge_neighbors[P] = [(Q, (w / s) if s != 0 else 0.0) for (Q, w) in sel]

        # Hyperparameters
        self.L = max(1, int(L))
        self.use_perm = bool(use_permutation)
        self.Kref = int(Kref)
        self.max_bonds = int(max_bonds)

        # Parameter count
        n_params = 0
        # Geminal
        n_params += 2 * self.kref_eff
        # Dimers (shared across layers)
        n_params += 2 * len(self.bonds)
        # Bridges (shared across layers): per CAS orbital P, {Theta_P, Lambda_P}
        n_params += 2 * len(self.cas_indices)
        # Jastrow bins (shared across layers)
        n_params += self.BJ
        # Paired-XY shells per layer: {eta1,zeta1,eta2,zeta2}
        n_params += self.L * 4
        # UB and UA exchange per layer
        n_params += self.L * self.ex_pairs_count  # UB
        n_params += self.L * self.ex_pairs_count  # UA

        self.n_params = n_params

    # ------------------------ helpers ------------------------
    def _infer_device_num_wires(self) -> Optional[int]:
        """Best-effort extraction of the underlying PennyLane device wire count."""
        candidates = [self.device]
        # common wrapper attributes
        for attr in ("device", "qdevice", "pl_device"):
            obj = getattr(self.device, attr, None)
            if obj is not None:
                candidates.append(obj)
        for dev in candidates:
            try:
                num = getattr(dev, "num_wires", None)
                if isinstance(num, int) and num > 0:
                    return num
            except Exception:
                pass
            try:
                wires = getattr(dev, "wires", None)
                if wires is not None:
                    return len(wires)
            except Exception:
                pass
        return None

    @staticmethod
    def _up(spatial: int) -> int:
        return 2 * spatial

    @staticmethod
    def _dn(spatial: int) -> int:
        return 2 * spatial + 1

    def _apply_xy_spatial(self, angle: float, p: int, q: int) -> None:
        # XY = exp(i phi/4 (XX+YY)); to realize exp(-i angle/2 (XX+YY)), set phi = -2*angle
        phi = -2.0 * angle
        qml.IsingXY(phi=phi, wires=[self._up(p), self._up(q)])
        qml.IsingXY(phi=phi, wires=[self._dn(p), self._dn(q)])

    def _apply_pairlock_on_orbital(self, zeta: float, orb: int) -> None:
        # exp(i zeta n_up n_dn) on one spatial orbital
        self._apply_density_phase(self._up(orb), self._dn(orb), zeta)

    @staticmethod
    def _apply_density_phase(p_wire: int, q_wire: int, lam: float) -> None:
        # Implements exp(i lam n_p n_q)
        # = global * RZ(p, lam/2) * RZ(q, lam/2) * IsingZZ(lam/2)
        if lam == 0.0:
            return
        qml.RZ(phi=lam / 2.0, wires=p_wire)
        qml.RZ(phi=lam / 2.0, wires=q_wire)
        qml.IsingZZ(phi=lam / 2.0, wires=[p_wire, q_wire])

    def _apply_density_sum_phase_spatialpair(self, lam: float, p: int, q: int) -> None:
        # spin-summed: apply to all spin combinations (uu, ud, du, dd)
        self._apply_density_phase(self._up(p), self._up(q), lam)
        self._apply_density_phase(self._up(p), self._dn(q), lam)
        self._apply_density_phase(self._dn(p), self._up(q), lam)
        self._apply_density_phase(self._dn(p), self._dn(q), lam)

    def _bin_index(self, dist: int) -> int:
        if self.BJ <= 1:
            return 0
        return min(max((dist - 1) // self.bin_step, 0), self.BJ - 1)

    def _is_ov_pair(self, p: int, q: int) -> bool:
        p_in_O = (p in self.O_spatial)
        q_in_O = (q in self.O_spatial)
        return (p_in_O and not q_in_O) or (q_in_O and not p_in_O)

    def _ua_permutation(self, inverse: bool = False) -> None:
        # fSWAP-based local permutation: even-edge swaps then odd-edge swaps per spin chain
        if not self.use_perm or self.m_spatial < 2:
            return
        phases = (-qml.numpy.pi) if inverse else (qml.numpy.pi)
        # Even-edge swaps
        for i in range(0, self.m_spatial - 1, 2):
            qml.FermionicSWAP(phi=phases, wires=[self._up(i), self._up(i + 1)])
            qml.FermionicSWAP(phi=phases, wires=[self._dn(i), self._dn(i + 1)])
        # Odd-edge swaps
        for i in range(1, self.m_spatial - 1, 2):
            qml.FermionicSWAP(phi=phases, wires=[self._up(i), self._up(i + 1)])
            qml.FermionicSWAP(phi=phases, wires=[self._dn(i), self._dn(i + 1)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EchoMin‑BD‑OV ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters with shape (n_params,).
                Note: Do not reassign or modify 'params'. Index to use values.
        """
        # Prepare RHF reference |Φ_RHF>
        bitstring = qml.numpy.zeros(self.n_qubits, dtype=int)
        for s in range(self.n_occ_spatial):
            bitstring[self._up(s)] = 1
            bitstring[self._dn(s)] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_qubits)))

        # Parse parameters
        idx = 0
        # Geminal seed parameters (gamma_k, delta_k)
        gamma_list: List[float] = []
        delta_list: List[float] = []
        for _ in range(self.kref_eff):
            gamma_list.append(float(params[idx])); idx += 1
            delta_list.append(float(params[idx])); idx += 1

        # Dimer parameters (chi_B, upsilon_B), shared across layers
        dimer_angles: List[Tuple[float, float]] = []
        for _ in self.bonds:
            chi = float(params[idx]); idx += 1
            ups = float(params[idx]); idx += 1
            dimer_angles.append((chi, ups))

        # Bridge parameters per CAS orbital: (Theta_P, Lambda_P)
        ThetaP: Dict[int, float] = {}
        LambdaP: Dict[int, float] = {}
        for P in self.cas_indices:
            ThetaP[P] = float(params[idx]); idx += 1
            LambdaP[P] = float(params[idx]); idx += 1

        # Jastrow lambdas per bin (shared across layers)
        lambda_bins: List[float] = []
        for _ in range(self.BJ):
            lambda_bins.append(float(params[idx])); idx += 1

        # Pair2 per layer: (eta1, zeta1, eta2, zeta2)
        eta1: List[float] = []
        zeta1: List[float] = []
        eta2: List[float] = []
        zeta2: List[float] = []
        for _ in range(self.L):
            eta1.append(float(params[idx])); idx += 1
            zeta1.append(float(params[idx])); idx += 1
            eta2.append(float(params[idx])); idx += 1
            zeta2.append(float(params[idx])); idx += 1

        # UB exchange angles per layer
        UB_angles: List[List[float]] = []
        for _ in range(self.L):
            layer_angles = [float(params[idx + k]) for k in range(self.ex_pairs_count)]
            idx += self.ex_pairs_count
            UB_angles.append(layer_angles)

        # UA exchange angles per layer
        UA_angles: List[List[float]] = []
        for _ in range(self.L):
            layer_angles = [float(params[idx + k]) for k in range(self.ex_pairs_count)]
            idx += self.ex_pairs_count
            UA_angles.append(layer_angles)

        # Seed block: U_gem over top Kref O–V pairs
        for (gamma, delta, (o, v)) in zip(gamma_list, delta_list, self.gem_pairs):
            # XY geminal mixing (both spins)
            self._apply_xy_spatial(angle=gamma, p=o, q=v)
            # Pair-lock phases on each orbital
            self._apply_pairlock_on_orbital(zeta=delta, orb=o)
            self._apply_pairlock_on_orbital(zeta=delta, orb=v)

        # Macro-layers
        for ell in range(self.L):
            # 1) UB exchange (two disjoint matchings per spin; α/β tied)
            if self.ex_pairs_count > 0:
                for k, (p, q) in enumerate(self.ex_pairs):
                    angle = UB_angles[ell][k]
                    self._apply_xy_spatial(angle=angle, p=p, q=q)

            # 2) Jastrow UJ(λ): OV-only edges for ell==0, else all pairs
            if self.m_spatial >= 2 and self.BJ > 0:
                for p in range(self.m_spatial - 1):
                    for q in range(p + 1, self.m_spatial):
                        if ell == 0 and (not self._is_ov_pair(p, q)):
                            continue
                        dist = abs(p - q)
                        if dist == 0:
                            continue
                        lb = lambda_bins[self._bin_index(dist)]
                        if lb != 0.0:
                            self._apply_density_sum_phase_spatialpair(lam=lb, p=p, q=q)

            # 3) CAS paired-XY composite Upair2(η, ζ)
            # Shell 1
            if self.shell1_pairs:
                for (P, Q) in self.shell1_pairs:
                    self._apply_xy_spatial(angle=eta1[ell], p=P, q=Q)
                for (P, Q) in self.shell1_pairs:
                    self._apply_pairlock_on_orbital(zeta=zeta1[ell], orb=P)
                    self._apply_pairlock_on_orbital(zeta=zeta1[ell], orb=Q)
            # Shell 2
            if self.shell2_pairs:
                for (P, Q) in self.shell2_pairs:
                    self._apply_xy_spatial(angle=eta2[ell], p=P, q=Q)
                for (P, Q) in self.shell2_pairs:
                    self._apply_pairlock_on_orbital(zeta=zeta2[ell], orb=P)
                    self._apply_pairlock_on_orbital(zeta=zeta2[ell], orb=Q)

            # 4) CAS–environment bridges Ubridge({ThetaP, LambdaP})
            for P in self.cas_indices:
                neighbors = self.bridge_neighbors.get(P, [])
                for (Q, w_hat) in neighbors:
                    # XY bridges (both spins)
                    theta_eff = ThetaP[P] * w_hat
                    if theta_eff != 0.0:
                        self._apply_xy_spatial(angle=theta_eff, p=P, q=Q)
                    # Density bridges: OV-only on ell==0
                    apply_density = True
                    if ell == 0 and (not self._is_ov_pair(P, Q)):
                        apply_density = False
                    if apply_density:
                        lam_eff = LambdaP[P] * w_hat
                        if lam_eff != 0.0:
                            # spin-summed but same-spin only (uu, dd) to keep symmetry tight
                            self._apply_density_phase(self._up(P), self._up(Q), lam_eff)
                            self._apply_density_phase(self._dn(P), self._dn(Q), lam_eff)

            # 5) Bond-local dimers Udimer, shared across layers
            for (chi, ups), (b, a) in zip(dimer_angles, self.bonds):
                self._apply_xy_spatial(angle=chi, p=b, q=a)
                self._apply_pairlock_on_orbital(zeta=ups, orb=b)
                self._apply_pairlock_on_orbital(zeta=ups, orb=a)

            # 6) UA exchange with a different permutation echo
            if self.use_perm:
                self._ua_permutation(inverse=False)
            if self.ex_pairs_count > 0:
                for k, (p, q) in enumerate(self.ex_pairs):
                    angle = UA_angles[ell][k]
                    self._apply_xy_spatial(angle=angle, p=p, q=q)
            if self.use_perm:
                self._ua_permutation(inverse=True)

            # 7) Repeat Jastrow
            if self.m_spatial >= 2 and self.BJ > 0:
                for p in range(self.m_spatial - 1):
                    for q in range(p + 1, self.m_spatial):
                        if ell == 0 and (not self._is_ov_pair(p, q)):
                            continue
                        dist = abs(p - q)
                        if dist == 0:
                            continue
                        lb = lambda_bins[self._bin_index(dist)]
                        if lb != 0.0:
                            self._apply_density_sum_phase_spatialpair(lam=lb, p=p, q=q)
        # End circuit. No measurements here.
