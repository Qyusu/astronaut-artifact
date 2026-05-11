from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FSNONBSU2DAHindH2siteXYscaf2FSNAGP(BaseVQEAnsatz):
    """FSN‑Scheduled ONB‑SU2 with Independent DAH Echo, Heisenberg Pairs, XY Scaffold Matching,
    and Pair‑Logical Transport (FSN‑ONB‑SU2‑DAHind‑H2site‑XYscaf‑2FSN‑AGP).

    Size-agnostic ansatz built from:
    - FSN (round-robin) matchings over spatial orbitals for XY kernels with DAH echo.
    - Bin-wise XY scaffold and post-XY passes (SU(2)-tied across spins).
    - Diagonal density terms (low-rank r_zz + bin-wise Jastrow) and onsite phases.
    - Heisenberg micro-units on intra-bin nearest neighbors.
    - Pair-logical transport via DoubleExcitation on intra-bin nearest neighbors.

    Defaults (closed-form):
    - r_xy = min(6, max(2, ceil(0.02*M)))
    - r_zz = min(6, max(2, ceil(0.015*M)))
    - D     = min(5, ceil(log2(M))) with D >= 3 if M >= 4
    - L (n_layers) default = 2
    - params_per_layer = r_xy + r_zz + 7*D + 1 (eta)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        D_bins: Optional[int] = None,
        r_xy: Optional[int] = None,
        r_zz: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from MolecularHamiltonian (only allowed getters)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_orb_act = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb_act is None or n_spin_orb_act <= 0:
            n_spin_orb_act = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals = int(n_spin_orb_act)
        self.n_spatial = max(0, self.n_spin_orbitals // 2)

        n_el_act = self.hamiltonian.get_active_electrons()
        if n_el_act is None or n_el_act <= 0:
            n_el_act = self.hamiltonian.get_electrons()
        self.n_electrons = int(max(0, n_el_act))

        # Hyperparameters
        self.n_layers = max(1, int(n_layers))
        M = max(1, self.n_spatial)
        # D bins closed-form (min 3 if M>=4)
        if D_bins is None:
            D_cand = int(qml.numpy.ceil(qml.numpy.log2(M))) if M > 1 else 1
            D_cand = int(qml.numpy.minimum(5, qml.numpy.maximum(1, D_cand)))
            if M >= 4:
                D_cand = max(3, D_cand)
            self.D = D_cand
        else:
            self.D = max(1, int(D_bins))
            if M >= 4:
                self.D = max(3, self.D)
            self.D = min(5, self.D)
        # r_xy, r_zz closed-form
        def _bounded(val: int, lo: int, hi: int) -> int:
            return int(max(lo, min(hi, val)))

        if r_xy is None:
            rx = int(qml.numpy.ceil(0.02 * M))
            self.r_xy = _bounded(rx, 2, 6)
        else:
            self.r_xy = _bounded(int(r_xy), 1, 64)
            if self.r_xy < 2:
                self.r_xy = 2
        if r_zz is None:
            rz = int(qml.numpy.ceil(0.015 * M))
            self.r_zz = _bounded(rz, 2, 6)
        else:
            self.r_zz = _bounded(int(r_zz), 1, 64)
            if self.r_zz < 2:
                self.r_zz = 2

        # HF structure (closed-shell by default)
        self.n_occ_spatial = min(self.n_spatial, self.n_electrons // 2)

        # Spin-interleaved wires mapping
        self._wa = lambda p: 2 * p  # alpha wire
        self._wb = lambda p: 2 * p + 1  # beta wire

        # Spatial bins (site modulo D)
        self.spatial_bins: List[List[int]] = [[] for _ in range(self.D)]
        for p in range(self.n_spatial):
            self.spatial_bins[p % self.D].append(p)

        # Intra-bin nearest-neighbor spatial pairs (p, q)
        self.nn_pairs_by_bin: List[List[Tuple[int, int]]] = []
        for d in range(self.D):
            sites = sorted(self.spatial_bins[d])
            pairs: List[Tuple[int, int]] = []
            for k in range(len(sites) - 1):
                pairs.append((sites[k], sites[k + 1]))
            self.nn_pairs_by_bin.append(pairs)

        # All spatial pairs for FSN matchings (u < v)
        self.all_pairs: List[Tuple[int, int]] = []
        for u in range(self.n_spatial):
            for v in range(u + 1, self.n_spatial):
                self.all_pairs.append((u, v))
        self.num_all_pairs = len(self.all_pairs)

        # Bin assignment for a spatial pair (u,v)
        self._pair_bin = lambda u, v: (u + v) % self.D if self.D > 0 else 0
        self.pair_bins: List[int] = [self._pair_bin(u, v) for (u, v) in self.all_pairs]

        # FSN (round-robin) matchings on M spatial orbitals
        self.matchings: List[List[Tuple[int, int]]] = self._fsn_matchings(self.n_spatial)

        # Low-rank XY weights w_xy(pair, j)
        self.xy_weights = qml.numpy.zeros((self.num_all_pairs, self.r_xy))
        for idx, (u, v) in enumerate(self.all_pairs):
            dist = abs(v - u)
            for j in range(self.r_xy):
                ls = float(j + 1)
                self.xy_weights[idx, j] = qml.numpy.exp(-dist / ls)
        if self.num_all_pairs > 0:
            col_max = qml.numpy.maximum(qml.numpy.max(qml.numpy.abs(self.xy_weights), axis=0), 1e-12)
            self.xy_weights = self.xy_weights / col_max

        # Low-rank ZZ weights on intra-bin NN pairs (diagonal factor block)
        self.diag_pairs_by_bin: List[List[Tuple[int, int]]] = [list(pairs) for pairs in self.nn_pairs_by_bin]
        self.diag_pairs: List[Tuple[int, int]] = []
        self.diag_bins: List[int] = []
        for d in range(self.D):
            for (p, q) in self.diag_pairs_by_bin[d]:
                self.diag_pairs.append((p, q))
                self.diag_bins.append(d)
        self.num_diag_pairs = len(self.diag_pairs)
        self.zz_weights = qml.numpy.zeros((self.num_diag_pairs, self.r_zz))
        for idx, (p, q) in enumerate(self.diag_pairs):
            dist = abs(q - p)
            for j in range(self.r_zz):
                ls = float(j + 1)
                self.zz_weights[idx, j] = qml.numpy.exp(-dist / ls)
        if self.num_diag_pairs > 0:
            col_max_zz = qml.numpy.maximum(qml.numpy.max(qml.numpy.abs(self.zz_weights), axis=0), 1e-12)
            self.zz_weights = self.zz_weights / col_max_zz

        # Parameter count
        self.params_per_layer = self.r_xy + self.r_zz + 7 * self.D + 1
        self.n_params = self.n_layers * self.params_per_layer

    def _apply_hf_reference(self) -> None:
        # Hartree–Fock reference in interleaved (alpha,beta) ordering
        bitstr = qml.numpy.zeros((self.n_qubits,), dtype=int)
        # Fill doubly occupied spatial orbitals
        for p in range(min(self.n_occ_spatial, self.n_spatial)):
            a, b = 2 * p, 2 * p + 1
            if a < self.n_qubits:
                bitstr[a] = 1
            if b < self.n_qubits:
                bitstr[b] = 1
        # Handle odd electron for open-shell (place on next alpha if available)
        if self.n_electrons % 2 == 1:
            p = self.n_occ_spatial
            a = 2 * p
            if a < self.n_qubits:
                bitstr[a] = 1
        qml.BasisState(state=bitstr, wires=range(self.n_qubits))

    @staticmethod
    def _fsn_matchings(M: int) -> List[List[Tuple[int, int]]]:
        # Round-robin tournament scheduling producing ~M-1 perfect matchings (M even) or M (M odd)
        if M <= 1:
            return []
        odd = M % 2 == 1
        players = list(range(M))
        if odd:
            players.append(-1)  # dummy
        N = len(players)
        half = N // 2
        matchings: List[List[Tuple[int, int]]] = []
        for _ in range(N - 1):
            pairs = []
            for i in range(half):
                u = players[i]
                v = players[N - 1 - i]
                if u != -1 and v != -1:
                    if u < v:
                        pairs.append((u, v))
                    else:
                        pairs.append((v, u))
            matchings.append(pairs)
            # rotate (keep first fixed)
            players = [players[0]] + [players[-1]] + players[1:-1]
        return matchings

    def _xy_theta_eff(self, phi_xy: qml.numpy.ndarray, delta_bins: qml.numpy.ndarray, pair_idx: int) -> qml.numpy.ndarray:
        # theta_eff(u,v) = sum_j phi_xy[j] * w_xy(pair,j) + delta_{bin(pair)}
        if self.num_all_pairs == 0:
            return qml.numpy.array(0.0)
        w = self.xy_weights[pair_idx]
        b = self.pair_bins[pair_idx]
        return qml.numpy.dot(phi_xy, w) + delta_bins[b]

    def _zz_gamma_eff(self, phi_zz: qml.numpy.ndarray, lambda_bins: qml.numpy.ndarray, diag_idx: int) -> qml.numpy.ndarray:
        # gamma_eff(p,q) = sum_j phi_zz[j] * wzz(pair,j) + lambda_{bin}
        if self.num_diag_pairs == 0:
            return qml.numpy.array(0.0)
        w = self.zz_weights[diag_idx]
        b = self.diag_bins[diag_idx]
        return qml.numpy.dot(phi_zz, w) + lambda_bins[b]

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """FSN‑ONB‑SU2‑DAHind‑H2site‑XYscaf‑2FSN‑AGP ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign this array.
        """
        # Prepare HF reference
        self._apply_hf_reference()
        if self.n_spatial <= 1:
            return

        # Iterate layers
        offset = 0
        for _ in range(self.n_layers):
            # Slice parameter blocks for this layer
            phi_xy = params[offset : offset + self.r_xy]
            offset += self.r_xy
            phi_zz = params[offset : offset + self.r_zz]
            offset += self.r_zz
            delta_bins = params[offset : offset + self.D]
            offset += self.D
            zeta_bins = params[offset : offset + self.D]
            offset += self.D
            lambda_bins = params[offset : offset + self.D]
            offset += self.D
            eta = params[offset]
            offset += 1
            xi_bins = params[offset : offset + self.D]
            offset += self.D
            vartheta_scaf = params[offset : offset + self.D]
            offset += self.D
            vartheta_post = params[offset : offset + self.D]
            offset += self.D
            kappa_bins = params[offset : offset + self.D]
            offset += self.D

            # 1) FSN pass: DAH-echoed XY with theta_eff per pair
            if len(self.matchings) > 0:
                for step_pairs in self.matchings:
                    for (u, v) in step_pairs:
                        b = self._pair_bin(u, v)
                        zeta = zeta_bins[b]
                        rz_half = -0.5 * zeta
                        # Pre number-phase on both sites and spins
                        qml.RZ(phi=rz_half, wires=self._wa(u))
                        qml.RZ(phi=rz_half, wires=self._wb(u))
                        qml.RZ(phi=rz_half, wires=self._wa(v))
                        qml.RZ(phi=rz_half, wires=self._wb(v))
                        # XY with effective angle (alpha + beta channels)
                        pair_idx = self.all_pairs.index((u, v))
                        theta_eff = self._xy_theta_eff(phi_xy=phi_xy, delta_bins=delta_bins, pair_idx=pair_idx)
                        qml.SingleExcitation(phi=theta_eff, wires=[self._wa(u), self._wa(v)])
                        qml.SingleExcitation(phi=theta_eff, wires=[self._wb(u), self._wb(v)])
                        # Post echo (inverse of pre up to global phase)
                        qml.RZ(phi=-rz_half, wires=self._wa(u))
                        qml.RZ(phi=-rz_half, wires=self._wb(u))
                        qml.RZ(phi=-rz_half, wires=self._wa(v))
                        qml.RZ(phi=-rz_half, wires=self._wb(v))

            # 2) Diagonal density block U_diag (low-rank r_zz + bin-wise lambda)
            for idx, (p, q) in enumerate(self.diag_pairs):
                gamma = self._zz_gamma_eff(phi_zz=phi_zz, lambda_bins=lambda_bins, diag_idx=idx)
                # Map e^{i gamma (n_p-1)(n_q-1)} approximately with IsingZZ on each spin channel
                # qml.IsingZZ applies exp(-i phi/2 Z_p Z_q); choose phi = -0.5 * gamma (per spin)
                phi_zz_eff = -0.5 * gamma
                qml.IsingZZ(phi=phi_zz_eff, wires=[self._wa(p), self._wa(q)])
                qml.IsingZZ(phi=phi_zz_eff, wires=[self._wb(p), self._wb(q)])

            # 3) Onsite number-phase U_on ~ product_p RZ(-eta) on both spins (global phase ignored)
            if eta != 0.0:
                for p in range(self.n_spatial):
                    qml.RZ(phi=-eta, wires=self._wa(p))
                    qml.RZ(phi=-eta, wires=self._wb(p))

            # 4) Heisenberg micro-units on intra-bin NN pairs (SU(2)-tied alpha/beta)
            for d in range(self.D):
                xi = xi_bins[d]
                if xi == 0.0:
                    continue
                # ZZ component per spin channel (approximate S·S - 1/4 n n)
                phi_zz_h = -0.5 * xi
                for (p, q) in self.nn_pairs_by_bin[d]:
                    qml.SingleExcitation(phi=xi, wires=[self._wa(p), self._wa(q)])
                    qml.SingleExcitation(phi=xi, wires=[self._wb(p), self._wb(q)])
                    qml.IsingZZ(phi=phi_zz_h, wires=[self._wa(p), self._wa(q)])
                    qml.IsingZZ(phi=phi_zz_h, wires=[self._wb(p), self._wb(q)])

            # 5) Pair‑logical transport (DoubleExcitation) on intra-bin NN pairs
            for d in range(self.D):
                kap = kappa_bins[d]
                if kap == 0.0:
                    continue
                for (p, q) in self.nn_pairs_by_bin[d]:
                    qml.DoubleExcitation(phi=kap, wires=[self._wa(p), self._wb(p), self._wa(q), self._wb(q)])

            # 6) XY scaffold FSN pass (bin-tied angles)
            if len(self.matchings) > 0:
                for step_pairs in self.matchings:
                    for (u, v) in step_pairs:
                        b = self._pair_bin(u, v)
                        theta_sc = vartheta_scaf[b]
                        qml.SingleExcitation(phi=theta_sc, wires=[self._wa(u), self._wa(v)])
                        qml.SingleExcitation(phi=theta_sc, wires=[self._wb(u), self._wb(v)])

            # 7) Post XY per bin on intra-bin NN pairs (fine control)
            for d in range(self.D):
                theta_post = vartheta_post[d]
                for (p, q) in self.nn_pairs_by_bin[d]:
                    qml.SingleExcitation(phi=theta_post, wires=[self._wa(p), self._wa(q)])
                    qml.SingleExcitation(phi=theta_post, wires=[self._wb(p), self._wb(q)])
