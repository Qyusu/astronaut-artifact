from typing import Optional, List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class S2UGResGEMCASUNJ(BaseVQEAnsatz):
    """S2-UG-ResGEM-CAS-UNJ ansatz.

    Design:
        - Spin-adjacent wire convention assumed: for spatial orbital p, wires are (2p -> spin-up, 2p+1 -> spin-down).
        - Reference HF state preparation.
        - Non-echoed seed CAS layer (spin-tied single-excitation pair mixers + paired-Z on involved orbitals).
        - Spin-tied UG layers within CAS (nearest-neighbour Givens mixers repeated ``ug_depth``).
        - Distance-binned ResGEM (pair–pair mixers) within CAS.
        - Spin-summed Jastrow (paired Z) within CAS.
        - Echoed layers (ℓ>=2) with rho-scaling, plus per-orbital paired-Z phases.
        - Sparse CAS–environment bridges with shared parameters per bucket.

    Notes:
        - No measurements are included.
        - The parameter vector `params` is assumed flat; indexing is handled internally via precomputed slices.
        - Defaults are chosen for robust accuracy on typical small/medium CAS problems.

    Args:
        device: execution backend (provided by framework)
        hamiltonian: MolecularHamiltonian (use only allowed methods)
        L (int, optional): total number of main layers (>=1). Default 3.
        ug_depth (int, optional): depth of UG mixer blocks in the first block (performs two-color NN Givens). Default 2.
        rho (float, optional): echo scaling factor in echoed layers. Default 0.6.
        cas_size (Optional[int], optional): number of spatial orbitals in CAS. If None, inferred. Default None.
        seed_mode (str, optional): 'adjacent' (zip occupied to nearest virtual) or 'all' (all occ-virt pairs). Default 'adjacent'.
        selective_untie (bool, optional): if True, UG parameters for spin-down are independent (selective spin-untie fallback). Default False.
        bridge_degree (int, optional): number of distinct environment buckets (max 2 supported here). Default 2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        ug_depth: int = 2,
        rho: float = 0.6,
        cas_size: Optional[int] = None,
        seed_mode: str = "adjacent",
        selective_untie: bool = False,
        bridge_degree: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use only allowed methods)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb_all = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_spin_orb_all, int) or n_spin_orb_all <= 0:
            n_spin_orb_all = self.hamiltonian.get_spin_orbitals()
        if not isinstance(n_spin_orb_all, int) or n_spin_orb_all <= 0:
            n_spin_orb_all = self.n_qubits
        # spatial orbitals (assume even number of spin orbitals)
        self.n_spatial: int = max(1, int(self.n_qubits // 2))

        # Electrons (use active if present, else total)
        ne = self.hamiltonian.get_active_electrons()
        if not isinstance(ne, int) or ne <= 0:
            ne = self.hamiltonian.get_electrons()
        self.n_electrons: int = max(0, int(ne))

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.ug_depth: int = max(0, int(ug_depth))
        self.rho: float = float(rho)
        self.seed_mode: str = seed_mode if seed_mode in ("adjacent", "all") else "adjacent"
        self.selective_untie: bool = bool(selective_untie)
        self.bridge_degree: int = 2 if int(bridge_degree) >= 2 else max(0, int(bridge_degree))

        # Determine CAS size: prefer active orbitals if sensible, else a robust default
        if cas_size is not None and isinstance(cas_size, int) and cas_size > 0:
            cas_spatial = min(self.n_spatial, cas_size)
        else:
            act_orb = self.hamiltonian.get_active_orbitals()
            if isinstance(act_orb, int) and act_orb > 0:
                cas_spatial = min(self.n_spatial, act_orb)
            else:
                cas_spatial = min(self.n_spatial, 6 if self.n_spatial >= 6 else self.n_spatial)
        self.cas_size: int = max(1, cas_spatial)

        # Define CAS and environment spatial-orbital indices
        self.cas_orbitals: List[int] = list(range(self.cas_size))
        self.env_orbitals: List[int] = [p for p in range(self.n_spatial) if p not in self.cas_orbitals]

        # Occupied/virtual partition within CAS (closed-shell default)
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons // 2
        n_docc = min(self.cas_size, min(n_alpha, n_beta))
        self.occ_cas: List[int] = list(range(n_docc))
        self.virt_cas: List[int] = [p for p in self.cas_orbitals if p >= n_docc]

        # Seed pairs (i in occ, a in virt)
        self.seed_pairs: List[Tuple[int, int]] = []
        if len(self.occ_cas) > 0 and len(self.virt_cas) > 0:
            if self.seed_mode == "all":
                for i in self.occ_cas:
                    for a in self.virt_cas:
                        self.seed_pairs.append((i, a))
            else:  # adjacent zip
                k = min(len(self.occ_cas), len(self.virt_cas))
                for t in range(k):
                    self.seed_pairs.append((self.occ_cas[t], self.virt_cas[t]))

        # UG nearest-neighbour pairs inside CAS (two-color: even and odd)
        self.nn_pairs_even: List[Tuple[int, int]] = []
        self.nn_pairs_odd: List[Tuple[int, int]] = []
        for p in range(0, max(0, self.cas_size - 1), 2):
            self.nn_pairs_even.append((p, p + 1))
        for p in range(1, max(0, self.cas_size - 1), 2):
            self.nn_pairs_odd.append((p, p + 1))
        self.nn_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.cas_size - 1)]

        # Distance-binned CAS pairs
        self.cas_pairs_bins: Dict[int, List[Tuple[int, int]]] = {0: [], 1: [], 2: []}
        for p in range(self.cas_size):
            for q in range(p + 1, self.cas_size):
                d = abs(p - q)
                if d == 1:
                    b = 0
                elif d in (2, 3):
                    b = 1
                else:
                    b = 2
                self.cas_pairs_bins[b].append((p, q))

        # Bridge edge sets (two buckets) between CAS and environment
        self.bridge_E: Dict[int, List[Tuple[int, int]]] = {1: [], 2: []}
        if len(self.env_orbitals) > 0 and self.bridge_degree > 0:
            # Prefer edges to the first two env orbitals if available
            target1 = self.env_orbitals[0]
            target2 = self.env_orbitals[1] if len(self.env_orbitals) > 1 and self.bridge_degree >= 2 else None
            for p in self.cas_orbitals:
                self.bridge_E[1].append((p, target1))
                if target2 is not None:
                    self.bridge_E[2].append((p, target2))

        # Build parameter indexing (flat vector)
        self.param_slices: Dict[str, slice] = {}
        self.layer_param_meta: Dict[str, Dict] = {}
        idx = 0

        # Seed block: theta (XY) and phi (paired-Z on involved orbitals)
        self.n_seed = len(self.seed_pairs)
        if self.n_seed > 0:
            self.param_slices["seed_theta"] = slice(idx, idx + self.n_seed)
            idx += self.n_seed
            self.param_slices["seed_phi"] = slice(idx, idx + self.n_seed)
            idx += self.n_seed

        # UG block (spin-tied by default)
        ug_count = self.ug_depth * (len(self.nn_pairs_even) + len(self.nn_pairs_odd))
        if ug_count > 0:
            self.param_slices["ug_up"] = slice(idx, idx + ug_count)
            idx += ug_count
            if self.selective_untie:
                self.param_slices["ug_down"] = slice(idx, idx + ug_count)
                idx += ug_count

        # ResGEM + Jastrow for first block (3 bins each)
        self.param_slices["resgem_l1"] = slice(idx, idx + 3)
        idx += 3
        self.param_slices["jastrow_l1"] = slice(idx, idx + 3)
        idx += 3

        # Echoed layers ℓ = 2..L
        for ell in range(2, self.L + 1):
            key_theta = f"theta_l{ell}"
            key_res = f"resgem_l{ell}"
            key_jas = f"jastrow_l{ell}"
            key_gam = f"gamma_l{ell}"
            # theta per NN pair in CAS
            tcnt = len(self.nn_pairs)
            if tcnt > 0:
                self.param_slices[key_theta] = slice(idx, idx + tcnt)
                idx += tcnt
            # resgem (3 bins)
            self.param_slices[key_res] = slice(idx, idx + 3)
            idx += 3
            # jastrow (3 bins)
            self.param_slices[key_jas] = slice(idx, idx + 3)
            idx += 3
            # per-orbital paired-Z phases in CAS
            self.param_slices[key_gam] = slice(idx, idx + self.cas_size)
            idx += self.cas_size

        # Bridges per layer (ℓ=1..L): per bucket (up to 2) have shared XY and ZZ params
        # Add only if any edges exist
        self.have_bridges: bool = any(len(v) > 0 for v in self.bridge_E.values())
        if self.have_bridges:
            for ell in range(1, self.L + 1):
                key_btheta = f"bridge_theta_l{ell}"
                key_blam = f"bridge_lambda_l{ell}"
                # two buckets if present; otherwise only first
                bcnt = 2 if len(self.bridge_E[2]) > 0 else (1 if len(self.bridge_E[1]) > 0 else 0)
                if bcnt > 0:
                    self.param_slices[key_btheta] = slice(idx, idx + bcnt)
                    idx += bcnt
                    self.param_slices[key_blam] = slice(idx, idx + bcnt)
                    idx += bcnt

        # Total parameter count
        self.n_params: int = idx

    # ----------------- Utility mapping and gate helpers -----------------
    def _up(self, p: int) -> int:
        return 2 * p

    def _dn(self, p: int) -> int:
        return 2 * p + 1

    def _hf_bitstring(self) -> np.ndarray:
        bits = np.zeros((self.n_qubits,), dtype=int)
        # closed-shell default
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons // 2
        for p in range(min(self.n_spatial, n_alpha)):
            u = self._up(p)
            if u < self.n_qubits:
                bits[u] = 1
        for p in range(min(self.n_spatial, n_beta)):
            d = self._dn(p)
            if d < self.n_qubits:
                bits[d] = 1
        return bits

    def _single_exc_pair(self, angle: float, p: int, q: int, spin_angle_down: Optional[float] = None) -> None:
        # spin-tied if spin_angle_down is None
        a_down = angle if spin_angle_down is None else spin_angle_down
        # up-spin
        qml.SingleExcitation(phi=angle, wires=[self._up(p), self._up(q)])
        # down-spin
        qml.SingleExcitation(phi=a_down, wires=[self._dn(p), self._dn(q)])

    def _resgem_pair_xy(self, angle: float, p: int, q: int) -> None:
        # distance-binned same-angle mixers (spin-tied)
        qml.SingleExcitation(phi=angle, wires=[self._up(p), self._up(q)])
        qml.SingleExcitation(phi=angle, wires=[self._dn(p), self._dn(q)])

    def _paired_ZZ_same_orbital(self, phi: float, p: int) -> None:
        # exp(-i phi/2 Z_p↑ Z_p↓)
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._dn(p)])

    def _paired_ZZ_between(self, lam: float, p: int, q: int) -> None:
        # exp(-i lam/4 (Zp↑+Zp↓)(Zq↑+Zq↓)) => four ZZ with phi = lam/2
        phi = lam / 2.0
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._up(q)])
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._dn(q)])
        qml.IsingZZ(phi=phi, wires=[self._dn(p), self._up(q)])
        qml.IsingZZ(phi=phi, wires=[self._dn(p), self._dn(q)])

    def _paired_RZ(self, gamma: float, p: int) -> None:
        qml.RZ(phi=gamma, wires=self._up(p))
        qml.RZ(phi=gamma, wires=self._dn(p))

    # ----------------------------- Circuit -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-UG-ResGEM-CAS-UNJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat trainable parameter vector of length self.n_params.
        """
        # 0) Prepare HF reference state
        hf_bits = self._hf_bitstring()
        qml.BasisState(state=hf_bits, wires=list(range(self.n_qubits)))

        # Helper to get a parameter slice safely
        def get(name: str) -> qml.numpy.ndarray:
            sl = self.param_slices.get(name, None)
            if sl is None:
                return qml.numpy.array([])
            return params[sl]

        # 1) Seed CAS layer (non-echoed): spin-tied excitations and paired-Z on involved orbitals
        if self.n_seed > 0:
            theta_seed = get("seed_theta")
            phi_seed = get("seed_phi")
            for k, (i, a) in enumerate(self.seed_pairs):
                # e^{-i/2 theta Σσ(XX+YY)} realized via SingleExcitation on each spin
                ang = theta_seed[k]
                self._single_exc_pair(angle=ang, p=i, q=a)
                # e^{-i/2 phi (Z_i↑Z_i↓ + Z_a↑Z_a↓)} using IsingZZ with phi directly
                ph = phi_seed[k]
                self._paired_ZZ_same_orbital(phi=ph, p=i)
                self._paired_ZZ_same_orbital(phi=ph, p=a)

        # 2) UG block within CAS (spin-tied by default; option to untie)
        if "ug_up" in self.param_slices:
            ug_up = get("ug_up")
            ug_dn = get("ug_down") if self.selective_untie and ("ug_down" in self.param_slices) else None
            cursor = 0
            for d in range(self.ug_depth):
                # even color
                for (p, q) in self.nn_pairs_even:
                    ang_up = ug_up[cursor]
                    ang_dn = ug_dn[cursor] if ug_dn is not None else None
                    self._single_exc_pair(angle=ang_up, p=p, q=q, spin_angle_down=ang_dn)
                    cursor += 1
                # odd color
                for (p, q) in self.nn_pairs_odd:
                    ang_up = ug_up[cursor]
                    ang_dn = ug_dn[cursor] if ug_dn is not None else None
                    self._single_exc_pair(angle=ang_up, p=p, q=q, spin_angle_down=ang_dn)
                    cursor += 1

        # 3) ResGEM (distance-binned) within CAS for layer 1
        res1 = get("resgem_l1")
        if res1.size == 3:
            for b in (0, 1, 2):
                zb = res1[b]
                for (p, q) in self.cas_pairs_bins[b]:
                    self._resgem_pair_xy(angle=zb, p=p, q=q)

        # 4) Spin-summed Jastrow within CAS for layer 1
        jas1 = get("jastrow_l1")
        if jas1.size == 3:
            for b in (0, 1, 2):
                lb = jas1[b]
                for (p, q) in self.cas_pairs_bins[b]:
                    self._paired_ZZ_between(lam=lb, p=p, q=q)

        # 5) Echoed layers ℓ = 2..L
        for ell in range(2, self.L + 1):
            th = get(f"theta_l{ell}")
            rz = get(f"resgem_l{ell}")
            jl = get(f"jastrow_l{ell}")
            gm = get(f"gamma_l{ell}")

            # Forward XY on NN pairs (spin-tied)
            if th.size == len(self.nn_pairs):
                for k, (p, q) in enumerate(self.nn_pairs):
                    ang = th[k]
                    self._single_exc_pair(angle=ang, p=p, q=q)

            # ResGEM (distance-binned) within CAS
            if rz.size == 3:
                for b in (0, 1, 2):
                    zb = rz[b]
                    for (p, q) in self.cas_pairs_bins[b]:
                        self._resgem_pair_xy(angle=zb, p=p, q=q)

            # Jastrow within CAS
            if jl.size == 3:
                for b in (0, 1, 2):
                    lb = jl[b]
                    for (p, q) in self.cas_pairs_bins[b]:
                        self._paired_ZZ_between(lam=lb, p=p, q=q)

            # Echo with rho scaling on the same NN set
            if th.size == len(self.nn_pairs):
                for k, (p, q) in enumerate(self.nn_pairs):
                    ang = -self.rho * th[k]
                    self._single_exc_pair(angle=ang, p=p, q=q)

            # Per-orbital paired Z phases
            if gm.size == self.cas_size:
                for p in self.cas_orbitals:
                    self._paired_RZ(gamma=gm[p], p=p)

            # CAS–environment bridges for layer ell (shared params per bucket)
            if self.have_bridges:
                btheta = get(f"bridge_theta_l{ell}")
                blam = get(f"bridge_lambda_l{ell}")
                # bucket 1
                if btheta.size >= 1 and blam.size >= 1 and len(self.bridge_E[1]) > 0:
                    thb = btheta[0]
                    lb = blam[0]
                    for (p, q) in self.bridge_E[1]:
                        self._resgem_pair_xy(angle=thb, p=p, q=q)
                        self._paired_ZZ_between(lam=lb, p=p, q=q)
                # bucket 2
                if btheta.size >= 2 and blam.size >= 2 and len(self.bridge_E[2]) > 0:
                    thb = btheta[1]
                    lb = blam[1]
                    for (p, q) in self.bridge_E[2]:
                        self._resgem_pair_xy(angle=thb, p=p, q=q)
                        self._paired_ZZ_between(lam=lb, p=p, q=q)

        # Also include bridge terms for layer 1 (outside echoed block)
        if self.have_bridges and self.L >= 1:
            btheta = get("bridge_theta_l1")
            blam = get("bridge_lambda_l1")
            if btheta.size >= 1 and blam.size >= 1 and len(self.bridge_E[1]) > 0:
                thb = btheta[0]
                lb = blam[0]
                for (p, q) in self.bridge_E[1]:
                    self._resgem_pair_xy(angle=thb, p=p, q=q)
                    self._paired_ZZ_between(lam=lb, p=p, q=q)
            if btheta.size >= 2 and blam.size >= 2 and len(self.bridge_E[2]) > 0:
                thb = btheta[1]
                lb = blam[1]
                for (p, q) in self.bridge_E[2]:
                    self._resgem_pair_xy(angle=thb, p=p, q=q)
                    self._paired_ZZ_between(lam=lb, p=p, q=q)
