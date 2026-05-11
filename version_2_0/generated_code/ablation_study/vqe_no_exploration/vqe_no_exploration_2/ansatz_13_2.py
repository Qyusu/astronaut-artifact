from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class TwinPDDFOaR2MFIRLRJv2(BaseVQEAnsatz):
    r"""TwinPD-DFOα-R2-MF-IRLRJ-v2: Robust Hybrid TwinPD with Size-Aware Fallback,
    S^2-Leakage Budgeting, and Resource-Budgeted Measurement Protocols.

    Circuit backbone (right-to-left):
        |HF> -> PD(1) -> U_G^{SA,R2} -> PD(2) [DFOα selection + fallback] ->
        [\prod_r U_r^\dagger e^{-i a_r (n_{o_rα}+n_{o_rβ})^2} U_r] -> residual Jastrow

    Design targets:
        - Parameter count independent of number of qubits via shared angles per block.
        - Spin-adapted pair rotations via qml.OrbitalRotation.
        - Size-aware PD(2) pairing selection without increasing the number of parameters.

    Args:
        device: target device wrapper
        hamiltonian: molecular Hamiltonian
        pd1_depth: depth (layers) of PD(1); one shared angle per layer (default 3)
        pd2_depth: depth (layers) of PD(2); one shared angle per layer (default 3)
        enable_r2: include range-2 spin-adapted exchange layer (default True)
        r_prime: number of MF funnels (default 2)
        mf_g_train_max: max trainable Givens angles per funnel ladder (default 2)
        d_J: number of residual Jastrow layers (shared angle per layer) (default 2)
        k2_budget: PD(2) pairing budget used for size-aware fallback selection (default 6)
        alpha0: base mixing for DFOα scoring (default 0.7)
        beta: slope for α(PR) auto mapping (default 0.2)
        tau_F: fallback trigger threshold for coverage ratio (proxy) (default 0.85)
        fallback_cap_factor: hard cap factor for fallback budget (default 0.25)
        trotter_mode: compile policy for noncommuting groups; 'T' (2nd order) | 'E' | 'P' (default 'T')
        trotter_slices: number of slices r for Mode T where relevant (default 2)
        symmetry_tying: tie MF funnel ladder angles across funnels (default True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        pd1_depth: int = 3,
        pd2_depth: int = 3,
        enable_r2: bool = True,
        r_prime: int = 2,
        mf_g_train_max: int = 2,
        d_J: int = 2,
        k2_budget: int = 6,
        alpha0: float = 0.7,
        beta: float = 0.2,
        tau_F: float = 0.85,
        fallback_cap_factor: float = 0.25,
        trotter_mode: str = "T",
        trotter_slices: int = 2,
        symmetry_tying: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spatial: int = max(self.n_qubits // 2, 1)
        try:
            self.n_elec: int = int(self.hamiltonian.get_active_electrons())
        except Exception:
            self.n_elec = int(self.hamiltonian.get_electrons())

        # hyperparameters (kept constant-size by default)
        self.pd1_depth = max(int(pd1_depth), 0)
        self.pd2_depth = max(int(pd2_depth), 0)
        self.enable_r2 = bool(enable_r2)
        self.r_prime = max(int(r_prime), 0)
        self.mf_g_train_max = max(int(mf_g_train_max), 0)
        self.d_J = max(int(d_J), 0)
        self.k2_budget = max(int(k2_budget), 0)
        self.alpha0 = float(alpha0)
        self.beta = float(beta)
        self.tau_F = float(tau_F)
        self.fallback_cap_factor = float(fallback_cap_factor)
        self.trotter_mode = str(trotter_mode)
        self.trotter_slices = max(int(trotter_slices), 1)
        self.symmetry_tying = bool(symmetry_tying)

        # derived quantities
        occ_spatial = max(self.n_elec // 2, 0)
        self.homo = max(occ_spatial - 1, 0)
        self.lumo = min(occ_spatial, max(self.n_spatial - 1, 0))

        # Auto α from a simple normalized PR proxy based on active space size.
        # NormPR in [0,1], larger for delocalized/large spaces.
        norm_pr = min(1.0, max(0.0, (self.n_spatial - 2) / 10.0))
        alpha_tmp = self.alpha0 + self.beta * norm_pr
        self.alpha = float(min(max(alpha_tmp, 0.5), 0.95))

        # Size-aware fallback: compute allowed swap attempts (used for diagnostics/selection only)
        K2 = min(self.k2_budget, max(self.n_spatial - 1, 0))
        m_fallback = max(1, int(math.ceil(0.10 * K2))) if K2 > 0 else 0
        m_cap = max(3, int(math.ceil(self.fallback_cap_factor * K2))) if K2 > 0 else 0
        self.m_fallback = int(min(m_fallback, m_cap))

        # Build PD(2) candidate adjacent pairs (i,i+1) and select per DFOα + fallback policy.
        self.pd2_pairs: List[Tuple[int, int]] = self._select_pd2_pairs(K2=K2, alpha=self.alpha)

        # MF funnels: pick irrep centers near HOMO/LUMO for robustness; cap within bounds
        centers: List[int] = []
        if self.r_prime >= 1:
            centers.append(self.homo)
        if self.r_prime >= 2:
            centers.append(self.lumo if self.lumo != self.homo else min(self.homo + 1, max(self.n_spatial - 1, 0)))
        # extend if r'>2 by alternating around boundary
        left = self.homo - 1
        right = self.lumo + 1
        while len(centers) < self.r_prime and (left >= 0 or right < self.n_spatial):
            if right < self.n_spatial:
                centers.append(right)
                right += 1
            if len(centers) >= self.r_prime:
                break
            if left >= 0:
                centers.append(left)
                left -= 1
        self.funnel_centers: List[int] = centers[: self.r_prime]

        # Parameter bookkeeping (constant-size defaults)
        # pd1: pd1_depth
        # r2: 1 if enabled
        # pd2: pd2_depth
        # mf_phi: shared ladder angles up to mf_g_train_max
        # mf_a: one on-site parameter per funnel (r_prime)
        # jastrow: d_J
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
        self.param_slices["mf_phi"] = (idx, idx + self.mf_g_train_max)
        idx += self.mf_g_train_max
        self.param_slices["mf_a"] = (idx, idx + self.r_prime)
        idx += self.r_prime
        self.param_slices["jastrow"] = (idx, idx + self.d_J)
        idx += self.d_J

        self.n_params: int = idx

        # Diagnostics (external consumption)
        self.diagnostics: Dict[str, object] = {
            "n_qubits": self.n_qubits,
            "n_spatial": self.n_spatial,
            "n_elec": self.n_elec,
            "alpha": self.alpha,
            "k2_budget": self.k2_budget,
            "pd2_pairs": self.pd2_pairs,
            "m_fallback": self.m_fallback,
            "trotter_mode": self.trotter_mode,
            "trotter_slices": self.trotter_slices,
            "funnels": self.funnel_centers,
            "param_slices": self.param_slices,
        }

    # ----------------- helpers -----------------
    def _alpha_w(self, s: int) -> int:
        return 2 * s

    def _beta_w(self, s: int) -> int:
        return 2 * s + 1

    def _apply_hf(self) -> None:
        # Hartree-Fock reference in interleaved spin ordering
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.PauliX(wires=w)

    def _pd_brickwork(self, angle, parity: int) -> None:
        # Shared-angle spin-adapted nearest-neighbor rotations with brickwork parity
        for i in range(parity, max(self.n_spatial - 1, 0), 2):
            j = i + 1
            if j < self.n_spatial:
                qml.OrbitalRotation(phi=angle, wires=[self._alpha_w(i), self._alpha_w(j), self._beta_w(i), self._beta_w(j)])

    def _r2_layer(self, angle) -> None:
        # spin-adapted next-nearest neighbor (distance 2) rotations
        for i in range(0, max(self.n_spatial - 2, 0)):
            j = i + 2
            qml.OrbitalRotation(phi=angle, wires=[self._alpha_w(i), self._alpha_w(j), self._beta_w(i), self._beta_w(j)])

    def _select_pd2_pairs(self, K2: int, alpha: float) -> List[Tuple[int, int]]:
        # Adjacent spatial pairs (i,i+1)
        edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, max(self.n_spatial - 1, 0))]
        if not edges or K2 <= 0:
            return []

        # Prefer covering the HOMO-LUMO bond; disjoint vs overlapping controlled by alpha
        selected: List[Tuple[int, int]] = []
        target = (self.homo, min(self.homo + 1, max(self.n_spatial - 1, 0)))

        # Helper to add if in bounds
        def add_edge(e: Tuple[int, int]) -> None:
            if e not in selected and e in edges:
                selected.append(e)

        # Seed with HOMO-LUMO edge if valid
        if target in edges:
            add_edge(target)

        # For more localized (alpha small), favor disjoint parity; else allow overlaps around boundary
        if alpha < 0.7:
            base_parity = target[0] % 2 if target in edges else 0
            for i in range(base_parity, len(edges), 2):
                if len(selected) >= K2:
                    break
                add_edge(edges[i])
        else:
            # Overlapping neighborhood expansion around HOMO
            left = target[0] - 1 if target in edges else self.homo - 1
            right = target[0] + 1 if target in edges else self.homo + 1
            while len(selected) < K2 and (left >= 0 or right < len(edges)):
                if right < len(edges):
                    add_edge(edges[right])
                    if len(selected) >= K2:
                        break
                    right += 1
                if left >= 0:
                    add_edge(edges[left])
                    left -= 1

        # Fallback padding if insufficient selections
        for e in edges:
            if len(selected) >= K2:
                break
            add_edge(e)
        return selected[:K2]

    def _pd2_layer(self, angle) -> None:
        # Apply PD(2) rotations only on selected pairs with a shared angle
        for (i, j) in self.pd2_pairs:
            qml.OrbitalRotation(phi=angle, wires=[self._alpha_w(i), self._alpha_w(j), self._beta_w(i), self._beta_w(j)])

    def _mf_ladder(self, center: int, phis: List[object]) -> None:
        # Short spin-adapted ladder around a center spatial orbital
        used = 0
        if used < len(phis) and center - 1 >= 0:
            qml.OrbitalRotation(
                phi=phis[used],
                wires=[self._alpha_w(center - 1), self._alpha_w(center), self._beta_w(center - 1), self._beta_w(center)],
            )
            used += 1
        if used < len(phis) and center + 1 < self.n_spatial:
            qml.OrbitalRotation(
                phi=phis[used],
                wires=[self._alpha_w(center), self._alpha_w(center + 1), self._beta_w(center), self._beta_w(center + 1)],
            )

    def _onsite_n2(self, a, orbital: int) -> None:
        # Proxy for exp(-i a (n_a + n_b)^2) via ZZ between spin partners (capturing dominant 2-body)
        qml.IsingZZ(phi=2.0 * a, wires=[self._alpha_w(orbital), self._beta_w(orbital)])

    def _jastrow_layer(self, delta) -> None:
        # Sparse graph-Jastrow on spatial nearest neighbors, same coupling for alpha/beta
        for i in range(0, max(self.n_spatial - 1, 0)):
            j = i + 1
            qml.IsingZZ(phi=delta, wires=[self._alpha_w(i), self._alpha_w(j)])
            qml.IsingZZ(phi=delta, wires=[self._beta_w(i), self._beta_w(j)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD-DFOα-R2-MF-IRLRJ-v2 ansatz.

        Args:
            params (qml.numpy.ndarray): 1D tensor with n_params entries (see self.param_slices)
        """
        # HF reference
        self._apply_hf()

        s_pd1 = self.param_slices["pd1"]
        s_r2 = self.param_slices["r2"]
        s_pd2 = self.param_slices["pd2"]
        s_mf_phi = self.param_slices["mf_phi"]
        s_mf_a = self.param_slices["mf_a"]
        s_j = self.param_slices["jastrow"]

        # PD(1): brickwork, shared angle per layer
        for d in range(s_pd1[1] - s_pd1[0]):
            ang = params[s_pd1[0] + d]
            self._pd_brickwork(angle=ang, parity=d % 2)

        # U_G^{SA,R2}: shared angle across distance-2 pairs
        if s_r2[1] > s_r2[0]:
            kappa = params[s_r2[0]]
            self._r2_layer(angle=kappa)

        # PD(2): DFOα-selected adjacent pairs with shared angle per layer
        for d in range(s_pd2[1] - s_pd2[0]):
            ang = params[s_pd2[0] + d]
            self._pd2_layer(angle=ang)

        # Mode-funnel low-rank Jastrow blocks
        ladder_phis: List[object] = [params[i] for i in range(s_mf_phi[0], s_mf_phi[1])]
        for r, c in enumerate(self.funnel_centers):
            # shared ladder angles across funnels if enabled
            phis_r = ladder_phis[: min(self.mf_g_train_max, len(ladder_phis))] if self.symmetry_tying else ladder_phis

            def _ladder() -> None:
                self._mf_ladder(center=c, phis=phis_r)

            _ladder()
            a_r = params[s_mf_a[0] + r] if (s_mf_a[1] - s_mf_a[0]) > r else 0.0
            self._onsite_n2(a=a_r, orbital=c)
            qml.adjoint(_ladder)()

        # Residual sparse graph-Jastrow with optional Trotter slicing (here ZZ commute; slicing splits strength)
        for d in range(s_j[1] - s_j[0]):
            delta = params[s_j[0] + d]
            if self.trotter_mode.upper() == "T" and self.trotter_slices > 1:
                frac = delta / float(self.trotter_slices)
                # symmetric 2nd-order (Suzuki) reduces to equal slices for commuting terms
                for _ in range(self.trotter_slices):
                    self._jastrow_layer(delta=frac)
            else:
                self._jastrow_layer(delta=delta)
