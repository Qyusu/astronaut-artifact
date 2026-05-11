from typing import cast, Dict, List, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ES_ADJ_sCAS_LR(BaseVQEAnsatz):
    """EchoSync-ADJ with Staged CAS-Only Long-Range Tail (Layer ≥ 2) (ES-ADJ-sCAS-LR).

    Per-layer ordering (for each layer ell):
        UB(φ^ell) -> UJ_pre(λ_pre; synchronized pairs) -> Upair2(η^ell, ζ^ell) ->
        Ubridge(Θ_P, Λ_P) -> UA(θ^ell) -> UJ_post(λ_post; synchronized pairs)
        -> [UJ^{CAS-LR}(μ_CAS) applied only for ell >= 2]

    - Spin-restricted XY (alpha/beta tied)
    - Spin-summed ZZ diagonals (Jastrow/pair-lock/bridges/CAS-LR)
    - Identity at zero parameters with fSWAP wrappers inside UB/UA
    - Compact geminal seed precedes all layers

    Defaults chosen for robust accuracy:
      L=3, BJ=3, k_bridge=3, fswap_angle=pi. Initialize (externally) angles in [0, 0.1],
      geminal γ_k ~ 0.06–0.10 when m_CAS ≥ 6 (else 0.02–0.08), δ_k ~ [0, 0.05], μ_CAS ~ [0, 0.05].

    Notes:
    - Wires are assumed interleaved by spin: for spatial orbital P: alpha=2*P, beta=2*P+1.
    - Only allowed MolecularHamiltonian methods are used.
    - The ansatz gracefully adapts to any n_qubits; all wire indices are bounds-checked.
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

        # Device/system sizes (active-aware if available)
        n_qubits = int(self.hamiltonian.get_n_qubits())
        m_spin_active = int(self.hamiltonian.get_active_spin_orbitals())
        if m_spin_active > 0:
            m_spin = m_spin_active
        else:
            m_spin = int(self.hamiltonian.get_spin_orbitals())
        # Ensure consistency with actual device wires
        m_spin = min(m_spin, n_qubits)
        self.n_qubits = n_qubits
        self.m_spatial = max(0, m_spin // 2)

        # Electron count (active-aware if provided)
        nelec_active = int(self.hamiltonian.get_active_electrons())
        if nelec_active > 0:
            self.nelec = nelec_active
        else:
            self.nelec = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.layers: int = int(layers) if layers is not None else 3
        self.bj_bins: int = int(bj_bins) if bj_bins is not None else 3
        self.k_bridge: int = int(k_bridge) if k_bridge is not None else 3
        self.sigma_bridge: float = float(sigma_bridge) if sigma_bridge is not None else 2.0
        self.fswap_angle: float = float(fswap_angle) if fswap_angle is not None else np.pi

        # RHF occupancy (closed-shell when possible)
        self.occ_spatial = max(0, min(self.m_spatial, self.nelec // 2))

        # CAS selection
        if cas_orbitals is not None and len(cas_orbitals) > 0:
            cas = sorted(set(int(i) for i in cas_orbitals if 0 <= int(i) < self.m_spatial))
            self.cas_orbitals = cas if len(cas) > 0 else self._auto_cas()
        else:
            self.cas_orbitals = self._auto_cas()
        self.cas_orbitals = sorted(self.cas_orbitals)
        self.m_cas = len(self.cas_orbitals)

        # Environment orbitals = remaining spatial orbitals
        all_spatial = list(range(self.m_spatial))
        self.env_orbitals: List[int] = [p for p in all_spatial if p not in self.cas_orbitals]

        # Geminal pairs (occupied-virtual near frontier); choose K_ref based on m_cas
        if self.m_cas >= 8:
            k_cap = 4
        elif self.m_cas >= 6:
            k_cap = 3
        else:
            k_cap = 2
        self.gem_pairs: List[Tuple[int, int]] = self._build_geminal_pairs(cap=k_cap)
        self.k_ref = len(self.gem_pairs)

        # Layer-synchronized UB/UA matchings (even/odd alternating over spatial chain)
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

        # CAS shells for Upair2 (two disjoint matchings within CAS)
        cas_sorted = self.cas_orbitals
        shell1: List[Tuple[int, int]] = []
        shell2: List[Tuple[int, int]] = []
        for i in range(0, len(cas_sorted) - 1, 2):
            shell1.append((cas_sorted[i], cas_sorted[i + 1]))
        for i in range(1, len(cas_sorted) - 1, 2):
            shell2.append((cas_sorted[i], cas_sorted[i + 1]))
        self.cas_shell1_pairs = shell1
        self.cas_shell2_pairs = shell2

        # Per-layer Jastrow pair sets P_J^(ell)
        self.jastrow_pairs_per_layer: List[List[Tuple[int, int]]] = []
        for ell in range(self.layers):
            s_pairs = set()
            for p, q in self.layer_pairs_A[ell] + self.layer_pairs_B[ell] + self.cas_shell1_pairs + self.cas_shell2_pairs:
                if p != q:
                    a, b = (p, q) if p < q else (q, p)
                    s_pairs.add((a, b))
            self.jastrow_pairs_per_layer.append(sorted(list(s_pairs)))

        # CAS-only long-range pairs (distance >= 3)
        self.cas_lr_pairs: List[Tuple[int, int]] = []
        cset = set(self.cas_orbitals)
        for i, p in enumerate(self.cas_orbitals):
            for q in self.cas_orbitals[i + 1 :]:
                if abs(p - q) >= 3:
                    self.cas_lr_pairs.append((p, q))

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
                w = 1.0 / (1.0 + float(d)) + 0.3 * np.exp(-float(d) / float(self.sigma_bridge))
                w_list.append((Q, w))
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

        # Parameter layout and total count
        # Order: [geminal] [lambda_pre] [lambda_post] [mu_CAS]
        #        [bridge Theta_P] [bridge Lambda_P]
        #        [Upair2 per-layer (eta1,zeta1,eta2,zeta2)]
        #        [UB per-layer angles] [UA per-layer angles]
        idx = 0
        self.slice_geminal = slice(idx, idx + 2 * self.k_ref)
        idx += 2 * self.k_ref
        self.slice_lambda_pre = slice(idx, idx + self.bj_bins)
        idx += self.bj_bins
        self.slice_lambda_post = slice(idx, idx + self.bj_bins)
        idx += self.bj_bins
        self.slice_mu_cas = slice(idx, idx + 1)
        idx += 1
        self.slice_bridge_theta = slice(idx, idx + self.m_cas)
        idx += self.m_cas
        self.slice_bridge_lambda = slice(idx, idx + self.m_cas)
        idx += self.m_cas
        self.slice_upair2_per_layer: List[slice] = []
        for _ in range(self.layers):
            self.slice_upair2_per_layer.append(slice(idx, idx + 4))
            idx += 4
        self.slice_ub_per_layer: List[slice] = []
        for ell in range(self.layers):
            n_pairs = len(self.layer_pairs_B[ell])
            self.slice_ub_per_layer.append(slice(idx, idx + n_pairs))
            idx += n_pairs
        self.slice_ua_per_layer: List[slice] = []
        for ell in range(self.layers):
            n_pairs = len(self.layer_pairs_A[ell])
            self.slice_ua_per_layer.append(slice(idx, idx + n_pairs))
            idx += n_pairs

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the ES-ADJ-sCAS-LR circuit.

        Parameter order (flat vector of length n_params):
          - Geminal: (gamma_1, delta_1, ..., gamma_Kref, delta_Kref)
          - Jastrow pre bins: lambda_pre[0:bj_bins]
          - Jastrow post bins: lambda_post[0:bj_bins]
          - CAS-LR global: mu_CAS (single scalar)
          - Bridge per-CAS (Theta_P for each CAS orbital in ascending order)
          - Bridge per-CAS (Lambda_P for each CAS orbital in ascending order)
          - For each layer ell: (eta1, zeta1, eta2, zeta2)
          - UB layer-wise XY angles (per pair in layer_pairs_B[ell])
          - UA layer-wise XY angles (per pair in layer_pairs_A[ell])
        """
        # RHF reference |Phi_RHF>
        self._prepare_rhf_reference()

        # Geminal seed
        if self.k_ref > 0:
            gem = params[self.slice_geminal]
            for k in range(self.k_ref):
                gamma_k = gem[2 * k]
                delta_k = gem[2 * k + 1]
                o, v = self.gem_pairs[k]
                self._apply_spin_restricted_xy(angle=gamma_k, p=o, q=v)
                self._apply_pair_lock(angle=delta_k, p=o)
                self._apply_pair_lock(angle=delta_k, p=v)

        # Shared sections
        lambda_pre = params[self.slice_lambda_pre] if self.bj_bins > 0 else []
        lambda_post = params[self.slice_lambda_post] if self.bj_bins > 0 else []
        mu_cas = params[self.slice_mu_cas][0]
        theta_bridge = params[self.slice_bridge_theta] if self.m_cas > 0 else []
        lambda_bridge = params[self.slice_bridge_lambda] if self.m_cas > 0 else []

        # Layers
        for ell in range(self.layers):
            # UB with fSWAP rollback
            if len(self.layer_pairs_B[ell]) > 0:
                ub_angles = params[self.slice_ub_per_layer[ell]]
                for j, (p, q) in enumerate(self.layer_pairs_B[ell]):
                    self._apply_fswap_xy_fswap(angle=ub_angles[j], p=p, q=q)

            # Pre-Jastrow on synchronized pairs
            self._apply_layer_jastrow(lambda_bins=lambda_pre, layer_index=ell)

            # Upair2 shells within CAS
            eta1, zeta1, eta2, zeta2 = params[self.slice_upair2_per_layer[ell]]
            for (p, q) in self.cas_shell1_pairs:
                self._apply_spin_restricted_xy(angle=eta1, p=p, q=q)
                self._apply_pair_lock(angle=zeta1, p=p)
                self._apply_pair_lock(angle=zeta1, p=q)
            for (p, q) in self.cas_shell2_pairs:
                self._apply_spin_restricted_xy(angle=eta2, p=p, q=q)
                self._apply_pair_lock(angle=zeta2, p=p)
                self._apply_pair_lock(angle=zeta2, p=q)

            # Bridges: CAS -> environment, spin-restricted XY and spin-summed ZZ
            for idxP, P in enumerate(self.cas_orbitals):
                if len(self.bridge_neighbors[P]) == 0:
                    continue
                tP = theta_bridge[idxP]
                lP = lambda_bridge[idxP]
                for Q, w_hat in zip(self.bridge_neighbors[P], self.bridge_weights[P]):
                    self._apply_spin_restricted_xy(angle=tP * w_hat, p=P, q=Q)
                    self._apply_spin_summed_zz(angle=lP * w_hat, p=P, q=Q)

            # UA with fSWAP rollback
            if len(self.layer_pairs_A[ell]) > 0:
                ua_angles = params[self.slice_ua_per_layer[ell]]
                for j, (p, q) in enumerate(self.layer_pairs_A[ell]):
                    self._apply_fswap_xy_fswap(angle=ua_angles[j], p=p, q=q)

            # Post-Jastrow on synchronized pairs
            self._apply_layer_jastrow(lambda_bins=lambda_post, layer_index=ell)

            # Staged CAS-only long-range tail (ell >= 1 -> layer index >= 1)
            if ell >= 1 and len(self.cas_lr_pairs) > 0:
                for (p, q) in self.cas_lr_pairs:
                    self._apply_spin_summed_zz(angle=mu_cas, p=p, q=q)

    # ----------------------- Helpers -----------------------

    def _auto_cas(self) -> List[int]:
        """Automatic CAS window around HOMO-LUMO with bounds 4 <= m_CAS <= floor(m/2),
        gracefully adjusted for small systems and limited by available spatial orbitals.
        """
        m = self.m_spatial
        if m == 0:
            return []
        occ = min(self.occ_spatial, m)
        upper = max(1, m // 2)
        target = min(max(4, upper), m) if m >= 4 else max(2, min(m, upper))
        below = target // 2
        above = target - below
        start = max(0, occ - below)
        end = min(m, start + target)
        start = max(0, end - target)
        cas = list(range(start, end))
        return cas if len(cas) > 0 else list(range(min(2, m)))

    def _build_geminal_pairs(self, cap: int) -> List[Tuple[int, int]]:
        m = self.m_spatial
        if m <= 1:
            return []
        occ = min(self.occ_spatial, m)
        pairs: List[Tuple[int, int]] = []
        k = 0
        while True:
            o = occ - 1 - k
            v = occ + k
            if o < 0 or v >= m:
                break
            pairs.append((o, v))
            k += 1
            if k >= max(1, cap):
                break
        return pairs[: max(0, min(len(pairs), cap))]

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _apply_spin_restricted_xy(self, angle, p: int, q: int) -> None:
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        if max(pa, pb, qa, qb) < self.n_qubits:
            qml.IsingXY(phi=angle, wires=[pa, qa])
            qml.IsingXY(phi=angle, wires=[pb, qb])

    def _apply_spin_summed_zz(self, angle, p: int, q: int) -> None:
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        if max(pa, pb, qa, qb) < self.n_qubits:
            qml.IsingZZ(phi=angle, wires=[pa, qa])
            qml.IsingZZ(phi=angle, wires=[pa, qb])
            qml.IsingZZ(phi=angle, wires=[pb, qa])
            qml.IsingZZ(phi=angle, wires=[pb, qb])

    def _apply_pair_lock(self, angle, p: int) -> None:
        pa, pb = self._alpha(p), self._beta(p)
        if max(pa, pb) < self.n_qubits:
            qml.IsingZZ(phi=angle, wires=[pa, pb])

    def _apply_fswap_xy_fswap(self, angle, p: int, q: int) -> None:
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
        # BJ=3 default: 0 -> d <= 1, 1 -> d == 2, 2 -> d >= 3
        if distance <= 1:
            return 0
        if distance == 2:
            return 1
        return 2

    def _prepare_rhf_reference(self) -> None:
        # Occupy lowest-energy spin orbitals (closed shell) and handle odd electron if any
        occ_spatial = min(self.occ_spatial, self.m_spatial)
        for p in range(occ_spatial):
            pa, pb = self._alpha(p), self._beta(p)
            if pa < self.n_qubits:
                qml.X(wires=pa)
            if pb < self.n_qubits:
                qml.X(wires=pb)
        if self.nelec % 2 == 1 and occ_spatial < self.m_spatial:
            pa = self._alpha(occ_spatial)
            if pa < self.n_qubits:
                qml.X(wires=pa)
