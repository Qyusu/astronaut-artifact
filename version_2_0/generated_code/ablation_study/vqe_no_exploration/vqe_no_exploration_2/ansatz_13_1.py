from typing import List, Optional, Dict, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDFirstR2MFLRJv3(BaseVQEAnsatz):
    """TwinPD-First-R2-MF-LRJ-v3: Automated Funnel Allocation + Standardized SR/Grouping + SE Ablations

    This ansatz preserves the TwinPD-first backbone with a single R2 layer, low-rank MF funnels, and
    a residual Jastrow stack. Parameter count is independent of the number of qubits by sharing angles
    across symmetry-equivalent structures (brickwork PD, R2 links, Jastrow), and by using a small, fixed
    number of MF funnels with short spin-adapted Givens ladders.

    Layout (right-to-left application order):
        |HF> -> PD(1) -> R2 -> PD(2) -> [SE gadget (optional)] -> MF funnels -> residual Jastrow

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        pd1_depth (int, optional): brickwork depth of the first PD block (shared angles per layer). Default: 3
        pd2_depth (int, optional): brickwork depth of the second PD block (shared angles per layer). Default: 3
        enable_r2 (bool, optional): include a single R2 layer built from spin-adapted orbital rotations at distance 2. Default: True
        enable_se (Optional[bool], optional): enable the single-excitation gadget inserted between PD(2) and MF. If None, an
            automatic heuristic enables it at and near half filling. Default: None
        r_prime (Optional[int], optional): number of MF funnels. If None, set to 2 for larger active spaces (n_qubits>=12), else 1. Default: None
        d_J (int, optional): number of residual Jastrow layers (shared angle per layer). Default: 2
        symmetry_tying (bool, optional): tie MF funnel ladder angles across symmetry-equivalent funnels. Default: True
        tau1 (float, optional): high threshold for automated g_train allocation (proxy). Default: 0.28
        tau2 (float, optional): low threshold for automated g_train allocation (proxy). Default: 0.09
        gamma_proxy (float, optional): decay factor for proxy residuals R_r used when data-driven values are unavailable. Default: 0.90
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        pd1_depth: int = 3,
        pd2_depth: int = 3,
        enable_r2: bool = True,
        enable_se: Optional[bool] = None,
        r_prime: Optional[int] = None,
        d_J: int = 2,
        symmetry_tying: bool = True,
        tau1: float = 0.28,
        tau2: float = 0.09,
        gamma_proxy: float = 0.90,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(self.n_qubits // 2, 1)
        # electrons (active if available)
        try:
            self.n_elec: int = int(self.hamiltonian.get_active_electrons())
        except Exception:
            self.n_elec = int(self.hamiltonian.get_electrons())

        # hyperparameters
        self.pd1_depth = max(int(pd1_depth), 0)
        self.pd2_depth = max(int(pd2_depth), 0)
        self.enable_r2 = bool(enable_r2)
        self.d_J = max(int(d_J), 0)
        self.symmetry_tying = bool(symmetry_tying)
        self.tau1 = float(tau1)
        self.tau2 = float(tau2)
        self.gamma_proxy = float(gamma_proxy)

        # default enablement of SE gadget (validated "best" placement between PD(2) and MF)
        if enable_se is None:
            # heuristic: enable at or near half-filling and for moderate/large spaces
            occ_spatial = max(self.n_elec // 2, 0)
            half_filling_like = (2 * occ_spatial) in (self.n_qubits, self.n_qubits - 2, self.n_qubits + 2)
            self.enable_se = bool(half_filling_like or self.n_qubits >= 8)
        else:
            self.enable_se = bool(enable_se)

        # determine number of MF funnels r'
        if r_prime is None:
            self.r_prime = 2 if self.n_qubits >= 12 else 1
        else:
            self.r_prime = max(int(r_prime), 0)
        self.r_prime = min(self.r_prime, max(self.n_spatial, 1))

        # choose representative funnel orbital indices near HOMO/LUMO
        occ_spatial = max(self.n_elec // 2, 0)
        homo = max(occ_spatial - 1, 0)
        lumo = min(occ_spatial, max(self.n_spatial - 1, 0))
        funnel_indices: List[int] = []
        if self.r_prime >= 1:
            funnel_indices.append(homo)
        if self.r_prime >= 2:
            if lumo != homo:
                funnel_indices.append(lumo)
            else:
                # fallback distinct index if degenerate
                funnel_indices.append(min(homo + 1, max(self.n_spatial - 1, 0)))
        if self.r_prime > 2:
            # add additional nearby orbitals if requested
            extra_needed = self.r_prime - len(funnel_indices)
            right = lumo + 1
            left = homo - 1
            while extra_needed > 0 and (left >= 0 or right < self.n_spatial):
                if right < self.n_spatial:
                    funnel_indices.append(right)
                    right += 1
                    extra_needed -= 1
                    if extra_needed == 0:
                        break
                if left >= 0:
                    funnel_indices.append(left)
                    left -= 1
                    extra_needed -= 1
        self.funnel_indices: List[int] = funnel_indices[: self.r_prime]

        # automated g_train assignment via proxy residuals R_r (monotone decreasing across funnels)
        # R_r proxy follows gamma_proxy^(rank) scaled to mimic representative values
        proxy_base = 0.46  # representative top residual
        R_list: List[float] = [proxy_base * (self.gamma_proxy ** i) for i in range(self.r_prime)]
        g_train: List[int] = []
        for R in R_list:
            if R >= self.tau1:
                g_train.append(2)
            elif R >= self.tau2:
                g_train.append(1)
            else:
                g_train.append(0)
        self.g_train: List[int] = g_train

        # symmetry tying: share MF ladder angles across symmetric funnels (here HOMO/LUMO pair)
        # implement by using a single shared ladder parameter set whose length equals max(g_train)
        self.mf_phi_count: int = (max(self.g_train) if self.r_prime > 0 else 0) if self.symmetry_tying else sum(self.g_train)

        # parameter bookkeeping (independent of system size)
        # PD1: pd1_depth parameters (one shared angle per brickwork layer)
        # R2: 1 shared angle if enabled
        # PD2: pd2_depth parameters
        # SE: 1 shared angle (applied to alpha/beta) if enabled
        # MF ladders: mf_phi_count angles (shared if tying) + one on-site a_r per funnel
        # Residual Jastrow: d_J parameters
        self.param_slices: Dict[str, Tuple[int, int]] = {}
        idx = 0
        self.param_slices["pd1"] = (idx, idx + self.pd1_depth)
        idx += self.pd1_depth
        if self.enable_r2:
            self.param_slices["r2"] = (idx, idx + 1)
            idx += 1
        else:
            self.param_slices["r2"] = (idx, idx)
        self.param_slices["pd2"] = (idx, idx + self.pd2_depth)
        idx += self.pd2_depth
        if self.enable_se:
            self.param_slices["se"] = (idx, idx + 1)
            idx += 1
        else:
            self.param_slices["se"] = (idx, idx)
        self.param_slices["mf_phi"] = (idx, idx + self.mf_phi_count)
        idx += self.mf_phi_count
        self.param_slices["mf_a"] = (idx, idx + self.r_prime)
        idx += self.r_prime
        self.param_slices["jastrow"] = (idx, idx + self.d_J)
        idx += self.d_J

        self.n_params: int = idx

        # simple diagnostics (for logging outside, not used in-circuit)
        self.diagnostics: Dict[str, object] = {
            "n_qubits": self.n_qubits,
            "n_spatial": self.n_spatial,
            "n_elec": self.n_elec,
            "r_prime": self.r_prime,
            "funnels": self.funnel_indices,
            "R_proxy": R_list,
            "g_train": self.g_train,
            "symmetry_tying": self.symmetry_tying,
            "param_slices": self.param_slices,
        }

    # ----------------------- helpers -----------------------
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _apply_hf_state(self) -> None:
        # prepare Hartree-Fock occupation by flipping first n_elec spin orbitals to |1>
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.PauliX(wires=w)

    def _pd_brickwork(self, angle, parity: int = 0) -> None:
        # apply shared-angle spin-adapted orbital rotations on nearest-neighbor spatial pairs
        # parity=0 -> (0,1), (2,3), ...; parity=1 -> (1,2), (3,4), ...
        for i in range(parity, max(self.n_spatial - 1, 0), 2):
            i2 = i + 1
            if i2 < self.n_spatial:
                wires = [self._alpha(i), self._alpha(i2), self._beta(i), self._beta(i2)]
                qml.OrbitalRotation(phi=angle, wires=wires)

    def _r2_layer(self, angle) -> None:
        # spin-adapted orbital rotations between spatial orbitals at distance 2
        for i in range(0, max(self.n_spatial - 2, 0)):
            j = i + 2
            wires = [self._alpha(i), self._alpha(j), self._beta(i), self._beta(j)]
            qml.OrbitalRotation(phi=angle, wires=wires)

    def _se_gadget(self, theta) -> None:
        # single-excitation gadget across HOMO<->LUMO (alpha and beta), JW path provided to handle parity
        occ_spatial = max(self.n_elec // 2, 0)
        homo = max(occ_spatial - 1, 0)
        lumo = min(occ_spatial, max(self.n_spatial - 1, 0))
        if self.n_qubits < 2 or homo == lumo:
            return
        # alpha path
        i_a = self._alpha(homo)
        j_a = self._alpha(lumo)
        if i_a < j_a:
            path_a = list(range(i_a, j_a + 1))
        else:
            path_a = list(range(j_a, i_a + 1))
        qml.FermionicSingleExcitation(weight=theta, wires=path_a)
        # beta path
        i_b = self._beta(homo)
        j_b = self._beta(lumo)
        if i_b < j_b:
            path_b = list(range(i_b, j_b + 1))
        else:
            path_b = list(range(j_b, i_b + 1))
        qml.FermionicSingleExcitation(weight=theta, wires=path_b)

    def _mf_givens_ladder(self, center: int, phis: List) -> None:
        # short spin-adapted Givens ladder around center orbital: pairs (center-1, center), (center, center+1)
        # use up to two angles depending on availability and g_train
        used = 0
        # left pair
        if used < len(phis) and (center - 1) >= 0:
            wires = [self._alpha(center - 1), self._alpha(center), self._beta(center - 1), self._beta(center)]
            qml.OrbitalRotation(phi=phis[used], wires=wires)
            used += 1
        # right pair
        if used < len(phis) and (center + 1) < self.n_spatial:
            wires = [self._alpha(center), self._alpha(center + 1), self._beta(center), self._beta(center + 1)]
            qml.OrbitalRotation(phi=phis[used], wires=wires)
            used += 1

    def _onsite_n2(self, a, orbital: int) -> None:
        # simulate exp(-i a (n_alpha + n_beta)^2) with an on-site ZZ between alpha and beta (up to 1-body phases)
        if self.n_qubits < 2:
            return
        w_a = self._alpha(orbital)
        w_b = self._beta(orbital)
        # qml.IsingZZ implements exp(-i phi/2 Z_i Z_j); choose scale 2*a for a simple proxy
        qml.IsingZZ(phi=qml.math.multiply(2.0, a), wires=[w_a, w_b])

    def _jastrow_layer(self, delta) -> None:
        # residual spin-resolved Jastrow on spatial nearest neighbors (shared delta)
        for i in range(0, max(self.n_spatial - 1, 0)):
            j = i + 1
            qml.IsingZZ(phi=delta, wires=[self._alpha(i), self._alpha(j)])
            qml.IsingZZ(phi=delta, wires=[self._beta(i), self._beta(j)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD-First-R2-MF-LRJ-v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note: Do not reassign or modify 'params' itself. Index as needed.
        """
        # 0) Hartree-Fock reference state
        self._apply_hf_state()

        # retrieve parameter slices
        s_pd1 = self.param_slices["pd1"]
        s_r2 = self.param_slices["r2"]
        s_pd2 = self.param_slices["pd2"]
        s_se = self.param_slices["se"]
        s_mf_phi = self.param_slices["mf_phi"]
        s_mf_a = self.param_slices["mf_a"]
        s_j = self.param_slices["jastrow"]

        # 1) PD(1) brickwork with shared angles per layer
        # alternate parities 0/1/0/... to form a brickwork
        for d in range(s_pd1[1] - s_pd1[0]):
            angle = params[s_pd1[0] + d]
            self._pd_brickwork(angle=angle, parity=d % 2)

        # 2) R2 layer (shared angle)
        if s_r2[1] > s_r2[0]:
            kappa = params[s_r2[0]]
            self._r2_layer(angle=kappa)

        # 3) PD(2) brickwork
        for d in range(s_pd2[1] - s_pd2[0]):
            angle = params[s_pd2[0] + d]
            self._pd_brickwork(angle=angle, parity=d % 2)

        # 4) Single-excitation gadget (optional)
        if s_se[1] > s_se[0]:
            theta_se = params[s_se[0]]
            self._se_gadget(theta=theta_se)

        # 5) Low-rank MF funnels with short Givens ladders and on-site N^2 terms
        # allocate ladder angles according to tying policy
        mf_phi_all: List = [params[i] for i in range(s_mf_phi[0], s_mf_phi[1])]
        if self.symmetry_tying:
            # single shared list for all funnels; each funnel uses its own prefix of length g_train[r]
            for r, center in enumerate(self.funnel_indices):
                k = min(self.g_train[r], len(mf_phi_all))
                phis_r = mf_phi_all[:k]
                # U_r(phis) ... apply conjugation structure: U then on-site then U^\dagger
                def _ladder_app():
                    self._mf_givens_ladder(center=center, phis=phis_r)

                _ladder_app()
                a_r = params[s_mf_a[0] + r] if (s_mf_a[1] - s_mf_a[0]) > r else 0.0
                self._onsite_n2(a=a_r, orbital=center)
                qml.adjoint(_ladder_app)()
        else:
            # independent ladders per funnel, concatenate their phi lists from mf_phi_all
            cursor = 0
            for r, center in enumerate(self.funnel_indices):
                k = min(self.g_train[r], max(len(mf_phi_all) - cursor, 0))
                phis_r = mf_phi_all[cursor : cursor + k]
                cursor += k
                def _ladder_app():
                    self._mf_givens_ladder(center=center, phis=phis_r)

                _ladder_app()
                a_r = params[s_mf_a[0] + r] if (s_mf_a[1] - s_mf_a[0]) > r else 0.0
                self._onsite_n2(a=a_r, orbital=center)
                qml.adjoint(_ladder_app)()

        # 6) Residual Jastrow layers
        for d in range(s_j[1] - s_j[0]):
            delta = params[s_j[0] + d]
            self._jastrow_layer(delta=delta)
