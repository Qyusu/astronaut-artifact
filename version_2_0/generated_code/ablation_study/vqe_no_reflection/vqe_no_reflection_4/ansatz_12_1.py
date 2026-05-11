from typing import cast, Dict, List, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ES_ADJ_RSG(BaseVQEAnsatz):
    """EchoSync-ADJ Rollback with Layer-Synchronized Diagonals and Strengthened Geminal (ES-ADJ-RSG).

    Macro-layer (per layer ell):
        UB(φ^ell) -> UJ_pre(λ_pre; synchronized pairs) -> Upair2(η^ell, ζ^ell) ->
        Ubridge(Θ_P, Λ_P) -> UA(θ^ell) -> UJ_post(λ_post; synchronized pairs)

    - Spin-restricted XY couplings (alpha/beta tied)
    - Spin-summed ZZ diagonals for Jastrow/pair-lock/bridges
    - Identity at zero parameters; fermionic-SWAP wrappers provide rollback within UB/UA blocks
    - Robust geminal seed U_gem over top K_ref occupied-virtual spatial pairs

    Notes:
    - This implementation assumes the standard ordering of spin orbitals: for spatial orbital P,
      spin-up wire = 2*P and spin-down wire = 2*P+1. The number of spin orbitals is obtained via
      MolecularHamiltonian.get_spin_orbitals().
    - Only allowed MolecularHamiltonian methods are used (get_* accessors).

    Hyperparameters (with robust defaults):
    - layers (int): number of macro-layers L (default 3)
    - bj_bins (int): number of Jastrow distance bins (default 3)
    - k_bridge (int): number of environment neighbors per CAS orbital for bridges (default 3)
    - sigma_bridge (float): decay scale used for heuristic bridge weights (default 2.0)
    - fswap_angle (float): angle for fermionic SWAP wrappers (default pi)
    - cas_orbitals (List[int] | None): optional explicit CAS spatial-orbital indices; if None,
      an automatic window around HOMO-LUMO is selected following the idea's guidance with bounds
      4 <= m_CAS <= floor(m/2), adjusted gracefully for small systems.

    Parameter count (trainable):
      2*K_ref  [geminal (gamma_k, delta_k)]
    + 2*bj_bins  [Jastrow global bins: pre, post]
    + 2*m_CAS  [bridges per CAS orbital: (Theta_P, Lambda_P)]
    + 4*layers  [Upair2 per-layer: (eta1, zeta1, eta2, zeta2)]
    + sum_ell |M_B^(ell)|  [UB spin-restricted XY angles per spatial pair]
    + sum_ell |M_A^(ell)|  [UA spin-restricted XY angles per spatial pair]

    Example:
        ansatz = ES_ADJ_RSG(device, hamiltonian)
        # use ansatz.n_params to allocate optimizer variables
        # pass params to ansatz.circuit(params) inside a QNode context
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        bj_bins: int = 3,
        k_bridge: int = 3,
        sigma_bridge: float = 2.0,
        fswap_angle: float = np.pi,
        cas_orbitals: List[int] | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        m_spatial: int = self.hamiltonian.get_molecular_orbitals()
        m_spin: int = self.hamiltonian.get_spin_orbitals()
        nelec: int = self.hamiltonian.get_electrons()
        self.m_spatial = int(m_spatial)
        self.m_spin = int(m_spin)
        self.nelec = int(nelec)

        # hyperparameters
        self.layers: int = int(layers) if layers is not None else 3
        self.bj_bins: int = int(bj_bins) if bj_bins is not None else 3
        self.k_bridge: int = int(k_bridge) if k_bridge is not None else 3
        self.sigma_bridge: float = float(sigma_bridge) if sigma_bridge is not None else 2.0
        self.fswap_angle: float = float(fswap_angle) if fswap_angle is not None else np.pi

        # HF reference occupancy
        self.occ_spatial = max(0, self.nelec // 2)

        # CAS selection
        self.cas_orbitals: List[int]
        if cas_orbitals is not None and len(cas_orbitals) > 0:
            # sanitize given set
            cas = sorted(set(int(i) for i in cas_orbitals if 0 <= int(i) < self.m_spatial))
            if len(cas) == 0:
                self.cas_orbitals = self._auto_cas()
            else:
                self.cas_orbitals = cas
        else:
            self.cas_orbitals = self._auto_cas()
        self.cas_orbitals = sorted(self.cas_orbitals)
        self.m_cas: int = len(self.cas_orbitals)

        # environment orbitals (spatial) for bridges
        all_spatial = list(range(self.m_spatial))
        self.env_orbitals: List[int] = [p for p in all_spatial if p not in self.cas_orbitals]

        # K_ref for geminal seed
        if self.m_cas >= 8:
            self.k_ref = 4
        elif self.m_cas >= 6:
            self.k_ref = 3
        else:
            self.k_ref = min(2, max(1, self.m_spatial - self.occ_spatial)) if self.m_spatial > 1 else 1
        # build geminal occupied-virtual pairs near the frontier
        self.gem_pairs: List[Tuple[int, int]] = self._build_geminal_pairs()
        self.k_ref = len(self.gem_pairs)

        # layer-synchronized A/B matchings across the full spatial chain
        self.layer_pairs_B: List[List[Tuple[int, int]]] = []
        self.layer_pairs_A: List[List[Tuple[int, int]]] = []
        for ell in range(self.layers):
            even_pairs = [(i, i + 1) for i in range(0, self.m_spatial - 1, 2)]
            odd_pairs = [(i, i + 1) for i in range(1, self.m_spatial - 1, 2)]
            if ell % 2 == 0:
                self.layer_pairs_B.append(even_pairs)
                self.layer_pairs_A.append(odd_pairs)
            else:
                self.layer_pairs_B.append(odd_pairs)
                self.layer_pairs_A.append(even_pairs)

        # CAS shells for Upair2 (two disjoint matchings on CAS set)
        cas_sorted = self.cas_orbitals
        shell1 = []  # pairs (p,q) with even indexing within CAS
        shell2 = []  # pairs (p,q) with odd indexing within CAS
        for i in range(0, len(cas_sorted) - 1, 2):
            shell1.append((cas_sorted[i], cas_sorted[i + 1]))
        for i in range(1, len(cas_sorted) - 1, 2):
            shell2.append((cas_sorted[i], cas_sorted[i + 1]))
        self.cas_shell1_pairs: List[Tuple[int, int]] = shell1
        self.cas_shell2_pairs: List[Tuple[int, int]] = shell2

        # Per-layer Jastrow pair sets P_J^(ell) based on A/B matchings and CAS shells
        self.jastrow_pairs_per_layer: List[List[Tuple[int, int]]] = []
        for ell in range(self.layers):
            s_pairs = set()
            for p, q in self.layer_pairs_A[ell] + self.layer_pairs_B[ell] + self.cas_shell1_pairs + self.cas_shell2_pairs:
                if p != q:
                    a, b = (p, q) if p < q else (q, p)
                    s_pairs.add((a, b))
            self.jastrow_pairs_per_layer.append(sorted(list(s_pairs)))

        # Bridge neighbor lists and normalized weights per CAS orbital
        self.bridge_neighbors: Dict[int, List[int]] = {}
        self.bridge_weights: Dict[int, List[float]] = {}
        for P in self.cas_orbitals:
            if len(self.env_orbitals) == 0:
                self.bridge_neighbors[P] = []
                self.bridge_weights[P] = []
                continue
            w_list = []
            for Q in self.env_orbitals:
                d = abs(P - Q)
                # heuristic weight ~ |F|/gap + locality bias, approximated from distance only
                w = 1.0 / (1.0 + float(d)) + 0.3 * np.exp(-float(d) / float(self.sigma_bridge))
                w_list.append((Q, w))
            # select top-k neighbors by weight
            w_list.sort(key=lambda x: x[1], reverse=True)
            chosen = w_list[: max(0, min(self.k_bridge, len(w_list)))]
            if len(chosen) > 0:
                total = sum(w for _, w in chosen)
                weights = [w / total for _, w in chosen] if total > 0 else [1.0 / len(chosen)] * len(chosen)
                neighbors = [q for q, _ in chosen]
            else:
                neighbors, weights = [], []
            self.bridge_neighbors[P] = neighbors
            self.bridge_weights[P] = weights

        # Parameter bookkeeping and total count
        # Order: [geminal] [lambda_pre] [lambda_post] [bridge Theta_P] [bridge Lambda_P]
        #        [Upair2 for each layer (eta1,zeta1,eta2,zeta2)] [UB per-layer] [UA per-layer]
        idx = 0
        self.slice_geminal = slice(idx, idx + 2 * self.k_ref)
        idx += 2 * self.k_ref
        self.slice_lambda_pre = slice(idx, idx + self.bj_bins)
        idx += self.bj_bins
        self.slice_lambda_post = slice(idx, idx + self.bj_bins)
        idx += self.bj_bins
        self.slice_bridge_theta = slice(idx, idx + self.m_cas)
        idx += self.m_cas
        self.slice_bridge_lambda = slice(idx, idx + self.m_cas)
        idx += self.m_cas
        # Upair2 per-layer packed as 4 entries per layer
        self.slice_upair2_per_layer: List[slice] = []
        for _ in range(self.layers):
            self.slice_upair2_per_layer.append(slice(idx, idx + 4))
            idx += 4
        # UB per layer (pairwise angles)
        self.slice_ub_per_layer: List[slice] = []
        for ell in range(self.layers):
            n_pairs = len(self.layer_pairs_B[ell])
            self.slice_ub_per_layer.append(slice(idx, idx + n_pairs))
            idx += n_pairs
        # UA per layer (pairwise angles)
        self.slice_ua_per_layer: List[slice] = []
        for ell in range(self.layers):
            n_pairs = len(self.layer_pairs_A[ell])
            self.slice_ua_per_layer.append(slice(idx, idx + n_pairs))
            idx += n_pairs

        self.n_params = idx  # total number of trainable parameters

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ES-ADJ-RSG ansatz.

        Args:
            params (qml.numpy.ndarray): flat 1D array of shape (n_params,).
                Parameters order:
                  - Geminal: (gamma_1, delta_1, ..., gamma_Kref, delta_Kref)
                  - Jastrow pre bins: lambda_pre[0:bj_bins]
                  - Jastrow post bins: lambda_post[0:bj_bins]
                  - Bridge per-CAS: Theta_P for each CAS orbital (in ascending CAS order)
                  - Bridge per-CAS: Lambda_P for each CAS orbital (in ascending CAS order)
                  - For each layer ell: (eta1, zeta1, eta2, zeta2)
                  - UB layer-wise pair XY angles (per pair in self.layer_pairs_B[ell])
                  - UA layer-wise pair XY angles (per pair in self.layer_pairs_A[ell])
        """
        # Prepare RHF reference |Phi_RHF>
        self._prepare_rhf_reference()

        # Unpack sections (do not modify params; read-only indexing)
        # geminal
        if self.k_ref > 0:
            gem_section = params[self.slice_geminal]
            for k in range(self.k_ref):
                gamma_k = gem_section[2 * k + 0]
                delta_k = gem_section[2 * k + 1]
                o, v = self.gem_pairs[k]
                # spin-restricted XY on (o, v)
                self._apply_spin_restricted_xy(angle=gamma_k, p=o, q=v)
                # diagonal pair-lock on each orbital
                self._apply_pair_lock(angle=delta_k, p=o)
                self._apply_pair_lock(angle=delta_k, p=v)

        # Jastrow global bins
        lambda_pre = params[self.slice_lambda_pre] if self.bj_bins > 0 else []
        lambda_post = params[self.slice_lambda_post] if self.bj_bins > 0 else []

        # Bridge shared angles per CAS orbital
        theta_bridge = params[self.slice_bridge_theta] if self.m_cas > 0 else []
        lambda_bridge = params[self.slice_bridge_lambda] if self.m_cas > 0 else []

        # Layers
        for ell in range(self.layers):
            # UB block with fSWAP rollback: pairwise XY angles
            if len(self.layer_pairs_B[ell]) > 0:
                ub_angles = params[self.slice_ub_per_layer[ell]]
                for j, (p, q) in enumerate(self.layer_pairs_B[ell]):
                    self._apply_fswap_xy_fswap(angle=ub_angles[j], p=p, q=q)

            # Pre-Jastrow on synchronized pairs
            self._apply_layer_jastrow(lambda_bins=lambda_pre, layer_index=ell)

            # Upair2: two CAS shells active in every layer
            eta1, zeta1, eta2, zeta2 = params[self.slice_upair2_per_layer[ell]]
            # shell 1
            for (p, q) in self.cas_shell1_pairs:
                self._apply_spin_restricted_xy(angle=eta1, p=p, q=q)
                self._apply_pair_lock(angle=zeta1, p=p)
                self._apply_pair_lock(angle=zeta1, p=q)
            # shell 2
            for (p, q) in self.cas_shell2_pairs:
                self._apply_spin_restricted_xy(angle=eta2, p=p, q=q)
                self._apply_pair_lock(angle=zeta2, p=p)
                self._apply_pair_lock(angle=zeta2, p=q)

            # Bridges: per CAS orbital P, to top-k environment neighbors Q with normalized weights
            for idxP, P in enumerate(self.cas_orbitals):
                if len(self.bridge_neighbors[P]) == 0:
                    continue
                thetaP = theta_bridge[idxP]
                lambdaP = lambda_bridge[idxP]
                for Q, w_hat in zip(self.bridge_neighbors[P], self.bridge_weights[P]):
                    self._apply_spin_restricted_xy(angle=thetaP * w_hat, p=P, q=Q)
                    self._apply_spin_summed_zz(angle=lambdaP * w_hat, p=P, q=Q)

            # UA block with fSWAP rollback: pairwise XY angles
            if len(self.layer_pairs_A[ell]) > 0:
                ua_angles = params[self.slice_ua_per_layer[ell]]
                for j, (p, q) in enumerate(self.layer_pairs_A[ell]):
                    self._apply_fswap_xy_fswap(angle=ua_angles[j], p=p, q=q)

            # Post-Jastrow on synchronized pairs
            self._apply_layer_jastrow(lambda_bins=lambda_post, layer_index=ell)

    # ----------------------- Internal helpers -----------------------

    def _auto_cas(self) -> List[int]:
        """Automatic CAS window around the HOMO-LUMO frontier with bounds.
        4 <= m_CAS <= floor(m/2), adjusted for small m.
        """
        m = self.m_spatial
        occ = min(self.occ_spatial, m)
        upper_bound = max(1, m // 2)
        target = min(max(4, upper_bound), m) if m >= 4 else max(2, min(m, upper_bound))
        # choose symmetric window around frontier
        below = target // 2
        above = target - below
        start = max(0, occ - below)
        end = min(m, start + target)
        start = max(0, end - target)
        cas = list(range(start, end))
        return cas if len(cas) > 0 else list(range(min(2, m)))

    def _build_geminal_pairs(self) -> List[Tuple[int, int]]:
        m = self.m_spatial
        occ = min(self.occ_spatial, m)
        pairs: List[Tuple[int, int]] = []
        # pair k: (occ-1-k, occ+k)
        k = 0
        while True:
            o = occ - 1 - k
            v = occ + k
            if o < 0 or v >= m:
                break
            pairs.append((o, v))
            k += 1
            if k >= 4:  # hard cap consistent with strengthened geminal guidance
                break
        return pairs[: max(1, min(len(pairs), 4))]

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _apply_spin_restricted_xy(self, angle, p: int, q: int) -> None:
        # XY on alpha-alpha and beta-beta with same angle
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        if max(pa, qa, pb, qb) < self.n_qubits:
            qml.IsingXY(phi=angle, wires=[pa, qa])
            qml.IsingXY(phi=angle, wires=[pb, qb])

    def _apply_spin_summed_zz(self, angle, p: int, q: int) -> None:
        # ZZ on all spin combinations to mimic spin-summed diagonal coupling
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        if max(pa, pb, qa, qb) < self.n_qubits:
            qml.IsingZZ(phi=angle, wires=[pa, qa])
            qml.IsingZZ(phi=angle, wires=[pa, qb])
            qml.IsingZZ(phi=angle, wires=[pb, qa])
            qml.IsingZZ(phi=angle, wires=[pb, qb])

    def _apply_pair_lock(self, angle, p: int) -> None:
        # Pair lock within a spatial orbital via ZZ on (alpha, beta)
        pa, pb = self._alpha(p), self._beta(p)
        if max(pa, pb) < self.n_qubits:
            qml.IsingZZ(phi=angle, wires=[pa, pb])

    def _apply_fswap_xy_fswap(self, angle, p: int, q: int) -> None:
        # fSWAP network that undoes itself within the block (identity at zero-angle)
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        if max(pa, pb, qa, qb) >= self.n_qubits:
            return
        qml.FermionicSWAP(phi=self.fswap_angle, wires=[pa, qa])
        qml.FermionicSWAP(phi=self.fswap_angle, wires=[pb, qb])
        qml.IsingXY(phi=angle, wires=[pa, qa])
        qml.IsingXY(phi=angle, wires=[pb, qb])
        qml.FermionicSWAP(phi=-self.fswap_angle, wires=[pa, qa])
        qml.FermionicSWAP(phi=-self.fswap_angle, wires=[pb, qb])

    def _apply_layer_jastrow(self, lambda_bins, layer_index: int) -> None:
        if self.bj_bins <= 0:
            return
        pairs = self.jastrow_pairs_per_layer[layer_index]
        for (p, q) in pairs:
            d = abs(p - q)
            b = self._bin_index(d)
            if 0 <= b < len(lambda_bins):
                self._apply_spin_summed_zz(angle=lambda_bins[b], p=p, q=q)

    def _bin_index(self, distance: int) -> int:
        # BJ=3 default: bin 0 -> d=1, bin 1 -> d=2, bin 2 -> d>=3
        if distance <= 1:
            return 0
        if distance == 2:
            return 1
        return 2

    def _prepare_rhf_reference(self) -> None:
        # Occupy lowest-energy spin orbitals per RHF assumption (closed shell when possible)
        occ_spatial = min(self.occ_spatial, self.m_spatial)
        for p in range(occ_spatial):
            pa, pb = self._alpha(p), self._beta(p)
            if pa < self.n_qubits:
                qml.X(wires=pa)
            if pb < self.n_qubits:
                qml.X(wires=pb)
        # Handle odd electron if any (place on next alpha)
        if self.nelec % 2 == 1:
            p = occ_spatial
            pa = self._alpha(p)
            if pa < self.n_qubits:
                qml.X(wires=pa)
