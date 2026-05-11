from typing import List, Optional, Tuple, Sequence, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGA_XY2C_PJ_K2_Pal_UT(BaseVQEAnsatz):
    """SAGA-XY2C-PJ-K2-Pal-UT ansatz (Spin-safe δs, XY two-color backbone, rank-2 J, palindromic UT).

    Features:
    - Spin-safe: all spatial-orbital weights and corrections applied identically to alpha/beta wires.
    - Number-conserving XY backbone with even/odd (two-color) matchings using SingleExcitation.
    - Pair-weighted XY layer using K low-rank spatial modes with small per-layer spin-symmetric corrections δ.
    - Optional nearest-neighbor ZZ layer with rank-2 low-rank factorization.
    - Palindromic ordering of backbone layers for improved Trotter symmetry.
    - Hartree–Fock reference state preparation by default.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int): number of trotterized layers L
        k_modes (int): number of low-rank spatial modes for pair layer (K). Default 2 ("K2").
        j_rank (int): rank of low-rank J-coupling weights (rank-2 by default).
        delta_max (float): max magnitude for per-layer δ corrections (spin-symmetric). Default 0.05.
        use_rank2_J (bool): enable rank-2 ZZ J-coupling (zeta_a per layer). Default True.
        use_global_J (bool): enable single-parameter global ZZ if rank-2 disabled. Default False.
        initialize_hf (bool): prepare Hartree–Fock reference. Default True.
        occ_vir_mixer (bool): enable occ/vir local XY mixers per layer. Default True.
        backbone (bool): enable XY two-color backbone per layer. Default True.
        pair_layer (bool): enable pair-weighted XY layer per layer. Default True.
        zz_layer (bool): enable ZZ J-coupling layer per layer. Default True.
        palindromic (bool): apply palindromic ordering for backbone. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        k_modes: int = 2,
        j_rank: int = 2,
        delta_max: float = 0.05,
        use_rank2_J: bool = True,
        use_global_J: bool = False,
        initialize_hf: bool = True,
        occ_vir_mixer: bool = True,
        backbone: bool = True,
        pair_layer: bool = True,
        zz_layer: bool = True,
        palindromic: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Electrons (prefer active electrons if available/valid)
        n_e_act = 0
        n_e_tot = 0
        try:
            n_e_act = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_e_act = 0
        try:
            n_e_tot = int(self.hamiltonian.get_electrons())
        except Exception:
            n_e_tot = 0
        if 0 < n_e_act <= self.n_qubits:
            self.n_electrons = n_e_act
        elif 0 < n_e_tot <= self.n_qubits:
            self.n_electrons = n_e_tot
        else:
            # default to closed-shell half-filling if info missing
            self.n_electrons = min(self.n_qubits, 2 * max(1, self.n_spatial // 2))

        self.n_occ_spatial: int = min(self.n_spatial, self.n_electrons // 2)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.K: int = max(1, int(k_modes))
        self.K_eff: int = min(self.K, self.n_spatial)
        self.j_rank: int = max(1, int(j_rank))
        self.j_rank_eff: int = min(self.j_rank, self.n_spatial)
        self.delta_max: float = float(delta_max)
        self.use_rank2_J: bool = bool(use_rank2_J)
        self.use_global_J: bool = bool(use_global_J)
        self.initialize_hf: bool = bool(initialize_hf)
        self.occ_vir_mixer: bool = bool(occ_vir_mixer)
        self.backbone: bool = bool(backbone)
        self.pair_layer: bool = bool(pair_layer)
        self.zz_layer: bool = bool(zz_layer)
        self.palindromic: bool = bool(palindromic)

        # Precompute low-rank spatial modes (DCT-like), L2-normalized
        self.s_modes: List[qml.numpy.ndarray] = self._build_dct_modes(self.K_eff, self.n_spatial)
        # J modes (rank-2 by default), L2-normalized
        self.j_modes: List[qml.numpy.ndarray] = self._build_dct_modes(self.j_rank_eff, self.n_spatial)

        # Parameter count per layer
        per_layer = 0
        # RZ phases per spatial orbital
        per_layer += self.n_spatial
        # occ/vir mixers
        if self.occ_vir_mixer:
            per_layer += 2  # gamma_occ, gamma_vir
        # XY two-color backbone
        if self.backbone:
            per_layer += 2  # theta_even, theta_odd
        # Pair-weighted XY layer
        if self.pair_layer:
            per_layer += 1  # beta_pair
            per_layer += self.K_eff  # gamma_k weights for modes
            per_layer += self.K_eff * self.n_spatial  # deltas δ_{k,p}
        # ZZ J-couplings
        if self.zz_layer:
            if self.use_rank2_J:
                per_layer += self.j_rank_eff  # zeta_a per layer
            elif self.use_global_J:
                per_layer += 1  # one global zeta per layer
            else:
                # no ZZ parameters if disabled
                per_layer += 0

        self.n_params = self.layers * per_layer

    # ------------------------ Helper builders ------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _pairs_even(self, spatial_idx: Sequence[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        n = len(spatial_idx)
        for i in range(0, n - 1, 2):
            pairs.append((spatial_idx[i], spatial_idx[i + 1]))
        return pairs

    def _pairs_odd(self, spatial_idx: Sequence[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        n = len(spatial_idx)
        for i in range(1, n - 1, 2):
            pairs.append((spatial_idx[i], spatial_idx[i + 1]))
        return pairs

    def _build_dct_modes(self, k: int, n: int) -> List[qml.numpy.ndarray]:
        # DCT-like orthogonal modes: m=0 constant, m>=1 cos(pi*m*(p+0.5)/n)
        modes: List[qml.numpy.ndarray] = []
        p = qml.numpy.arange(n)
        for m in range(k):
            if m == 0:
                v = qml.numpy.ones(n)
            else:
                v = qml.numpy.cos(qml.numpy.pi * m * (p + 0.5) / n)
            norm = qml.numpy.linalg.norm(v) + 1e-12
            modes.append(v / norm)
        return modes

    def _apply_xy_pair(self, p: int, q: int, angle):
        # Apply number-conserving exchange identically on alpha/beta
        if 2 * max(p, q) + 1 >= self.n_qubits:
            return
        qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(q)])
        qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(q)])

    def _apply_xy_chain(self, spatial_list: Sequence[int], angle) -> None:
        if len(spatial_list) < 2:
            return
        # even matching then odd matching to keep depth low
        for (p, q) in self._pairs_even(spatial_list):
            self._apply_xy_pair(p, q, angle)
        for (p, q) in self._pairs_odd(spatial_list):
            self._apply_xy_pair(p, q, angle)

    def _apply_backbone_xy(self, theta_even, theta_odd) -> None:
        spatial = list(range(self.n_spatial))
        for (p, q) in self._pairs_even(spatial):
            self._apply_xy_pair(p, q, theta_even)
        for (p, q) in self._pairs_odd(spatial):
            self._apply_xy_pair(p, q, theta_odd)

    def _apply_backbone_xy_palindrome(self, theta_even, theta_odd) -> None:
        # palindromic ordering: even, odd, odd, even
        spatial = list(range(self.n_spatial))
        even_pairs = self._pairs_even(spatial)
        odd_pairs = self._pairs_odd(spatial)
        for (p, q) in even_pairs:
            self._apply_xy_pair(p, q, theta_even)
        for (p, q) in odd_pairs:
            self._apply_xy_pair(p, q, theta_odd)
        for (p, q) in odd_pairs:
            self._apply_xy_pair(p, q, theta_odd)
        for (p, q) in even_pairs:
            self._apply_xy_pair(p, q, theta_even)

    def _apply_weighted_pair_xy_even(self, beta_pair, w_pq: List[List]):
        # Apply on even matching only to control depth
        spatial = list(range(self.n_spatial))
        for (p, q) in self._pairs_even(spatial):
            angle = beta_pair * w_pq[p][q]
            self._apply_xy_pair(p, q, angle)

    def _apply_zz_pair(self, p: int, q: int, coeff) -> None:
        # Implements (Z_pα+Z_pβ)(Z_qα+Z_qβ)/4 with a shared coefficient
        if 2 * max(p, q) + 1 >= self.n_qubits:
            return
        angle = coeff / 4.0
        qml.IsingZZ(phi=angle, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingZZ(phi=angle, wires=[self._alpha(p), self._beta(q)])
        qml.IsingZZ(phi=angle, wires=[self._beta(p), self._alpha(q)])
        qml.IsingZZ(phi=angle, wires=[self._beta(p), self._beta(q)])

    def _apply_zz_two_color(self, zeta_coeffs_pq: List[List]):
        spatial = list(range(self.n_spatial))
        # even pairs then odd pairs
        for (p, q) in self._pairs_even(spatial):
            self._apply_zz_pair(p, q, zeta_coeffs_pq[p][q])
        for (p, q) in self._pairs_odd(spatial):
            self._apply_zz_pair(p, q, zeta_coeffs_pq[p][q])

    # ------------------------ Circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-XY2C-PJ-K2-Pal-UT ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of length self.n_params.
                Do not reassign 'params'; index parameters directly.
        """
        idx = 0

        # Prepare Hartree–Fock reference (spin-paired filling)
        if self.initialize_hf:
            bs = qml.numpy.zeros(self.n_qubits, dtype=int)
            # fill paired spatial orbitals first
            for p in range(self.n_occ_spatial):
                a, b = self._alpha(p), self._beta(p)
                if a < self.n_qubits:
                    bs[a] = 1
                if b < self.n_qubits and 2 * (p + 1) <= self.n_electrons:
                    bs[b] = 1
            # if odd electron remains, fill next alpha
            filled = int(qml.numpy.sum(bs))
            if filled < self.n_electrons and 2 * self.n_occ_spatial < self.n_qubits:
                next_a = self._alpha(self.n_occ_spatial)
                if next_a < self.n_qubits:
                    bs[next_a] = 1
            qml.BasisState(state=bs, wires=list(range(self.n_qubits)))

        for _ in range(self.layers):
            # 1) per-orbital phases (spin-symmetric)
            for p in range(self.n_spatial):
                phi_p = params[idx]
                idx += 1
                a, b = self._alpha(p), self._beta(p)
                if a < self.n_qubits:
                    qml.RZ(phi=phi_p, wires=a)
                if b < self.n_qubits:
                    qml.RZ(phi=phi_p, wires=b)

            # 2) occ/vir local mixers (two-color within subsets)
            if self.occ_vir_mixer:
                gamma_occ = params[idx]
                gamma_vir = params[idx + 1]
                idx += 2
                if self.n_occ_spatial > 1:
                    self._apply_xy_chain(list(range(self.n_occ_spatial)), gamma_occ)
                if self.n_spatial - self.n_occ_spatial > 1:
                    vir_list = list(range(self.n_occ_spatial, self.n_spatial))
                    self._apply_xy_chain(vir_list, gamma_vir)

            # 3) XY two-color backbone
            if self.backbone:
                theta_even = params[idx]
                theta_odd = params[idx + 1]
                idx += 2
                if self.palindromic:
                    self._apply_backbone_xy_palindrome(theta_even, theta_odd)
                else:
                    self._apply_backbone_xy(theta_even, theta_odd)

            # 4) Pair-weighted XY layer (even matching)
            if self.pair_layer:
                beta_pair = params[idx]
                idx += 1
                # mode weights
                gamma_k = [params[idx + k] for k in range(self.K_eff)]
                idx += self.K_eff
                # deltas (spin-symmetric, clamped)
                deltas = []  # shape (K_eff, n_spatial)
                for k in range(self.K_eff):
                    dk = []
                    for p in range(self.n_spatial):
                        d_raw = params[idx]
                        idx += 1
                        dk.append(qml.numpy.clip(d_raw, -self.delta_max, self.delta_max))
                    deltas.append(dk)
                # build corrected modes s_k^{(ℓ)}(p)
                s_corr = []
                for k in range(self.K_eff):
                    base = self.s_modes[k]
                    s_corr.append([base[p] * (1.0 + deltas[k][p]) for p in range(self.n_spatial)])
                # pair weights W_{pq} = sum_k gamma_k * s_k[p] s_k[q]
                W = [[0.0 for _ in range(self.n_spatial)] for __ in range(self.n_spatial)]
                for p in range(self.n_spatial):
                    for q in range(self.n_spatial):
                        acc = 0.0
                        for k in range(self.K_eff):
                            acc = acc + gamma_k[k] * s_corr[k][p] * s_corr[k][q]
                        W[p][q] = acc
                self._apply_weighted_pair_xy_even(beta_pair, W)

            # 5) ZZ J-coupling (two-color, low-rank by default)
            if self.zz_layer:
                spatial = list(range(self.n_spatial))
                # build zeta coefficients per pair
                Z = [[0.0 for _ in range(self.n_spatial)] for __ in range(self.n_spatial)]
                if self.use_rank2_J:
                    zetas = [params[idx + a] for a in range(self.j_rank_eff)]
                    idx += self.j_rank_eff
                    for p in spatial:
                        for q in spatial:
                            if q <= p:
                                continue
                            coeff = 0.0
                            for a in range(self.j_rank_eff):
                                coeff = coeff + zetas[a] * self.j_modes[a][p] * self.j_modes[a][q]
                            Z[p][q] = coeff
                elif self.use_global_J:
                    zeta = params[idx]
                    idx += 1
                    for p in spatial:
                        for q in spatial:
                            if q <= p:
                                continue
                            Z[p][q] = zeta
                # apply in two-color pattern
                self._apply_zz_two_color(Z)

        # end of circuit
