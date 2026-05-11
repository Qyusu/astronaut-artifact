from typing import cast, Dict, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SLR2ScafSharedSinglesEXJX1S2J(BaseVQEAnsatz):
    """SLR2-ScafShared+Singles-EXJX1-S2J (rev2) ansatz.

    Block order:
      U_pair_loc^pruned · U_gem^(G2) · U_SA-FLR2^(2) · U_F,out^\u2020 · U_EXJX1^{S2} · U_gem^(G1)
      · U_SA-FLR2^(1) · U_F,in · U_MES^{shared}(Λ1,Λ2) · U_singles · U_XJX^{S2}(early) · U_orb · |HF>

    Wires are ordered per spatial orbital as [pα, pβ]. The circuit scales with the
    number of spin orbitals provided by the Hamiltonian.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)

        D_orb (int, optional): depth of spin-adapted nearest-neighbor orbital Givens layers. Default: 2
        include_orb (bool, optional): include U_orb block. Default: True

        k_ZZ_early (int, optional): distance bins for early S^2-preserving Jastrow in XJX sandwich. Default: 2
        include_xjx_early (bool, optional): include early XJX block. Default: True

        k_singles (int, optional): number of tied singles bins (by occ-virt distance). Default: 6
        include_singles (bool, optional): include U_singles block. Default: True

        include_mes_shared (bool, optional): include shared MES scaffold with two global angles. Default: True

        r1 (int, optional): number of channels in first SA-FLR2 pass. Default: 3
        r2 (int, optional): number of channels in second SA-FLR2 pass. Default: 3
        include_sa (bool, optional): include both SA-FLR2 passes. Default: True

        include_fourier (bool, optional): include U_F,in and U_F,out^\u2020 (fermionic butterfly). Default: True

        include_exjx1 (bool, optional): include single-channel EXJX echo. Default: True

        include_gem (bool, optional): include two geminal mixers (G1,G2). Default: True

        k_pairs (int, optional): per-occupied local pair connections in pruned block. Default: 3
        include_pairloc (bool, optional): include pruned local pair block. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        D_orb: int = 2,
        include_orb: bool = True,
        k_ZZ_early: int = 2,
        include_xjx_early: bool = True,
        k_singles: int = 6,
        include_singles: bool = True,
        include_mes_shared: bool = True,
        r1: int = 3,
        r2: int = 3,
        include_sa: bool = True,
        include_fourier: bool = True,
        include_exjx1: bool = True,
        include_gem: bool = True,
        k_pairs: int = 3,
        include_pairloc: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (use only allowed getters)
        n_qubits = int(self.hamiltonian.get_n_qubits())
        try:
            n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        except Exception:
            n_spin_orb = n_qubits
        try:
            n_mo = int(self.hamiltonian.get_molecular_orbitals())
        except Exception:
            n_mo = max(1, n_spin_orb // 2)
        try:
            n_elec = int(self.hamiltonian.get_electrons())
        except Exception:
            # fallback: closed-shell at half-filling of spatial orbitals, bounded by spin orbitals
            n_elec = max(0, min(n_spin_orb, 2 * (n_mo // 2)))

        self.n_qubits = n_qubits
        self.n_spin_orb = n_spin_orb
        self.n_spatial = max(1, n_spin_orb // 2)
        self.n_elec = max(0, min(n_spin_orb, n_elec))

        # Hyperparameters
        self.D_orb = max(0, int(D_orb))
        self.include_orb = bool(include_orb)

        self.k_ZZ_early = max(0, int(k_ZZ_early))
        self.include_xjx_early = bool(include_xjx_early)

        self.k_singles = max(0, int(k_singles))
        self.include_singles = bool(include_singles)

        self.include_mes_shared = bool(include_mes_shared)

        self.r1 = max(0, int(r1))
        self.r2 = max(0, int(r2))
        self.include_sa = bool(include_sa)

        self.include_fourier = bool(include_fourier)
        self.include_exjx1 = bool(include_exjx1)
        self.include_gem = bool(include_gem)

        self.k_pairs = max(0, int(k_pairs))
        self.include_pairloc = bool(include_pairloc)

        # Wire layout [pα, pβ]
        self.alpha = [2 * s for s in range(self.n_spatial) if 2 * s < self.n_qubits]
        self.beta = [2 * s + 1 for s in range(self.n_spatial) if 2 * s + 1 < self.n_qubits]

        # Hartree–Fock occupation (lowest spin orbitals doubly occupied)
        self.occ_spin_indices = list(range(min(self.n_elec, self.n_qubits)))
        self.occ_spatial = len(self.occ_spin_indices) // 2
        self.virt_spatial = max(0, self.n_spatial - self.occ_spatial)

        # Ensure spatial count matches actual available wires to avoid index errors
        self.n_spatial = min(self.n_spatial, len(self.alpha), len(self.beta))
        self.occ_spatial = min(self.occ_spatial, self.n_spatial)
        self.virt_spatial = max(0, self.n_spatial - self.occ_spatial)

        # Pre-compute butterfly pair counts (for Fourier blocks)
        self._fourier_layers = int(math.ceil(math.log2(self.n_spatial))) if self.n_spatial > 1 else 0

        def count_pairs_per_layer(chain_len: int, layer: int) -> int:
            stride = 1 << layer
            total = 0
            for i in range(0, chain_len, 2 * stride):
                for j in range(stride):
                    a = i + j
                    b = i + j + stride
                    if b < chain_len:
                        total += 1
            return total

        pairs_chain = sum(count_pairs_per_layer(self.n_spatial, l) for l in range(self._fourier_layers))
        self._fourier_pairs_total_per_spin = pairs_chain  # per spin chain

        # Parameter layout
        self.param_layout: Dict[str, Tuple[int, int]] = {}
        offset = 0

        # U_orb: D_orb layers, each with (N_spatial-1) OrbitalRotations
        n_orb = 0
        if self.include_orb and self.n_spatial > 1:
            n_orb = self.D_orb * (self.n_spatial - 1)
            self.param_layout["orb"] = (offset, n_orb)
            offset += n_orb

        # XJX early: theta + k_ZZ_early gammas
        n_jearly = 0
        if self.include_xjx_early and self.n_spatial > 1:
            n_jearly = 1 + self.k_ZZ_early if self.k_ZZ_early > 0 else 1
            self.param_layout["jearly"] = (offset, n_jearly)
            offset += n_jearly

        # Singles: k_singles tied by occ->virt distance
        n_sing = 0
        if self.include_singles and self.virt_spatial > 0 and self.occ_spatial > 0:
            n_sing = self.k_singles
            self.param_layout["singles"] = (offset, n_sing)
            offset += n_sing

        # MES shared: two global angles (Λ1, Λ2)
        n_mes = 0
        if self.include_mes_shared and self.n_spatial > 1:
            n_mes = 2
            self.param_layout["mes"] = (offset, n_mes)
            offset += n_mes

        # Fermionic Fourier (in)
        n_fin = 0
        if self.include_fourier and self.n_spatial > 1 and self._fourier_layers > 0:
            n_fin = 2 * self._fourier_pairs_total_per_spin  # alpha + beta
            self.param_layout["fin"] = (offset, n_fin)
            offset += n_fin

        # SA-FLR2 (pass 1)
        n_sa1 = 0
        if self.include_sa and self.r1 > 0 and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_sa1 = self.r1
            self.param_layout["sa1"] = (offset, n_sa1)
            offset += n_sa1

        # Geminal G1 (two shared angles)
        n_g1 = 0
        if self.include_gem and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_g1 = 2
            self.param_layout["g1"] = (offset, n_g1)
            offset += n_g1

        # EXJX1: single channel (theta, gamma)
        n_exjx1 = 0
        if self.include_exjx1 and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_exjx1 = 2
            self.param_layout["exjx1"] = (offset, n_exjx1)
            offset += n_exjx1

        # Fermionic Fourier (out) parameters (will be adjointed in circuit)
        n_fout = 0
        if self.include_fourier and self.n_spatial > 1 and self._fourier_layers > 0:
            n_fout = 2 * self._fourier_pairs_total_per_spin
            self.param_layout["fout"] = (offset, n_fout)
            offset += n_fout

        # SA-FLR2 (pass 2)
        n_sa2 = 0
        if self.include_sa and self.r2 > 0 and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_sa2 = self.r2
            self.param_layout["sa2"] = (offset, n_sa2)
            offset += n_sa2

        # Geminal G2
        n_g2 = 0
        if self.include_gem and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_g2 = 2
            self.param_layout["g2"] = (offset, n_g2)
            offset += n_g2

        # Pruned local pairs
        n_pairloc = 0
        if self.include_pairloc and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_pairloc = self.occ_spatial * min(self.k_pairs, self.virt_spatial)
            self.param_layout["pairloc"] = (offset, n_pairloc)
            offset += n_pairloc

        self.n_params = max(1, offset)

    # --------------------- Utilities ---------------------
    def _bitstring_hf(self) -> List[int]:
        bs = [0] * self.n_qubits
        for i in self.occ_spin_indices:
            if i < self.n_qubits:
                bs[i] = 1
        return bs

    def _pairs_nn(self, N: int, start: int) -> List[Tuple[int, int]]:
        return [(s, s + 1) for s in range(start, N - 1, 2)]

    def _ring_edges(self, N: int) -> List[Tuple[int, int]]:
        return [(s, (s + 1) % N) for s in range(N)]

    def _butterfly_pairs(self, wires: List[int], layer: int) -> List[Tuple[int, int]]:
        n = len(wires)
        stride = 1 << layer
        pairs: List[Tuple[int, int]] = []
        for i in range(0, n, 2 * stride):
            for j in range(stride):
                a = i + j
                b = i + j + stride
                if b < n:
                    pairs.append((wires[a], wires[b]))
        return pairs

    # --------------------- Primitive blocks ---------------------
    def _orbital_givens_layers(self, thetas: List[float]) -> None:
        # Spin-adapted nearest-neighbor orbital rotations using qml.OrbitalRotation
        idx = 0
        N = min(self.n_spatial, len(self.alpha), len(self.beta))
        for _ in range(self.D_orb):
            # even-odd
            for s in range(0, N - 1, 2):
                qml.OrbitalRotation(phi=thetas[idx], wires=[self.alpha[s], self.beta[s], self.alpha[s + 1], self.beta[s + 1]])
                idx += 1
            # odd-even
            for s in range(1, N - 1, 2):
                qml.OrbitalRotation(phi=thetas[idx], wires=[self.alpha[s], self.beta[s], self.alpha[s + 1], self.beta[s + 1]])
                idx += 1

    def _fermionic_fourier_block(self, thetas: List[float]) -> None:
        # Butterfly-style SingleExcitation layers on alpha and beta chains
        idx = 0
        for l in range(self._fourier_layers):
            for chain in (self.alpha, self.beta):
                pairs = self._butterfly_pairs(chain, layer=l)
                for a, b in pairs:
                    qml.SingleExcitation(phi=thetas[idx], wires=[a, b])
                    idx += 1

    def _apply_double_pair(self, angle: float, p_spat: int, q_spat: int) -> None:
        if (
            p_spat < self.n_spatial
            and q_spat < self.n_spatial
            and p_spat < len(self.alpha)
            and q_spat < len(self.alpha)
            and p_spat < len(self.beta)
            and q_spat < len(self.beta)
        ):
            pa, pb = self.alpha[p_spat], self.beta[p_spat]
            qa, qb = self.alpha[q_spat], self.beta[q_spat]
            qml.DoubleExcitation(phi=angle, wires=[pa, pb, qa, qb])

    def _apply_E_echo(self, theta: float, matching: List[Tuple[int, int]]) -> None:
        # E(theta) = prod_{(p,a) in matching} exp(-i theta (XX+YY)/2) on alpha and beta
        for p, a in matching:
            qml.IsingXX(phi=theta, wires=[self.alpha[p], self.alpha[a]])
            qml.IsingYY(phi=theta, wires=[self.alpha[p], self.alpha[a]])
            qml.IsingXX(phi=theta, wires=[self.beta[p], self.beta[a]])
            qml.IsingYY(phi=theta, wires=[self.beta[p], self.beta[a]])

    def _apply_jastrow_pair(self, gamma: float, i: int, j: int) -> None:
        # Implements exp(-i gamma n_i n_j) via local RZ and ZZ
        qml.RZ(phi=gamma / 4.0, wires=i)
        qml.RZ(phi=gamma / 4.0, wires=j)
        qml.IsingZZ(phi=-gamma / 4.0, wires=[i, j])

    def _apply_diag_npna_matching(self, gamma: float, matching: List[Tuple[int, int]]) -> None:
        # exp(-i gamma sum_{(p,a)} n_p n_a) with n_p = n_{pα}+n_{pβ}
        for p, a in matching:
            self._apply_jastrow_pair(gamma=gamma, i=self.alpha[p], j=self.alpha[a])
            self._apply_jastrow_pair(gamma=gamma, i=self.beta[p], j=self.beta[a])
            self._apply_jastrow_pair(gamma=gamma, i=self.alpha[p], j=self.beta[a])
            self._apply_jastrow_pair(gamma=gamma, i=self.beta[p], j=self.alpha[a])

    def _apply_jastrow_distance_binned(self, gammas_per_bin: List[float], bins: int) -> None:
        N = min(self.n_spatial, len(self.alpha), len(self.beta))
        if N < 2 or bins <= 0:
            return
        for d in range(1, bins + 1):
            g = gammas_per_bin[min(d - 1, len(gammas_per_bin) - 1)]
            for p in range(N):
                q = (p + d) % N
                self._apply_jastrow_pair(gamma=g, i=self.alpha[p], j=self.alpha[q])
                self._apply_jastrow_pair(gamma=g, i=self.beta[p], j=self.beta[q])
                self._apply_jastrow_pair(gamma=g, i=self.alpha[p], j=self.beta[q])
                self._apply_jastrow_pair(gamma=g, i=self.beta[p], j=self.alpha[q])

    # --------------------- Circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # Prepare |HF>
        qml.BasisState(state=self._bitstring_hf(), wires=list(range(self.n_qubits)))

        # Helper to slice parameters
        def ps(name: str) -> qml.numpy.ndarray:
            if name not in self.param_layout:
                return params[0:0]
            off, ln = self.param_layout[name]
            return params[off : off + ln]

        # U_orb
        if self.include_orb and "orb" in self.param_layout and self.n_spatial > 1:
            self._orbital_givens_layers(thetas=list(ps("orb")))

        # U_XJX^{S2} (early): E(theta_e) · J(gamma_bins) · E(-theta_e)
        if self.include_xjx_early and "jearly" in self.param_layout and self.n_spatial > 1:
            arr = list(ps("jearly"))
            if len(arr) >= 1:
                theta_e = arr[0]
                gamma_bins = arr[1:]
                edges = self._ring_edges(self.n_spatial)
                self._apply_E_echo(theta=theta_e, matching=edges)
                if self.k_ZZ_early > 0 and len(gamma_bins) > 0:
                    self._apply_jastrow_distance_binned(gammas_per_bin=gamma_bins, bins=self.k_ZZ_early)
                self._apply_E_echo(theta=-theta_e, matching=edges)

        # U_singles (tied by occ->virt distance)
        if self.include_singles and "singles" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            kappa = list(ps("singles"))
            K = max(1, len(kappa))
            for p in range(self.occ_spatial):
                for a in range(self.occ_spatial, self.n_spatial):
                    d = a - p
                    if d <= 0:
                        continue
                    ang = kappa[min(d - 1, K - 1)]
                    qml.SingleExcitation(phi=ang, wires=[self.alpha[p], self.alpha[a]])
                    qml.SingleExcitation(phi=ang, wires=[self.beta[p], self.beta[a]])

        # U_MES^{shared}(Λ1,Λ2)
        if self.include_mes_shared and "mes" in self.param_layout and self.n_spatial > 1:
            lam1, lam2 = list(ps("mes"))
            for s, t in self._ring_edges(self.n_spatial):
                qml.IsingXX(phi=lam1, wires=[self.alpha[s], self.alpha[t]])
                qml.IsingYY(phi=lam2, wires=[self.alpha[s], self.alpha[t]])
                qml.IsingXX(phi=lam1, wires=[self.beta[s], self.beta[t]])
                qml.IsingYY(phi=lam2, wires=[self.beta[s], self.beta[t]])

        # U_F,in
        if self.include_fourier and "fin" in self.param_layout and self._fourier_layers > 0:
            self._fermionic_fourier_block(thetas=list(ps("fin")))

        # SA-FLR2 (pass 1)
        if self.include_sa and "sa1" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            sa1 = list(ps("sa1"))
            width = min(self.occ_spatial, self.virt_spatial)
            for ch, theta in enumerate(sa1):
                for k in range(width):
                    p = k
                    a = self.occ_spatial + ((k + ch) % self.virt_spatial)
                    self._apply_double_pair(angle=theta, p_spat=p, q_spat=a)

        # Geminal G1
        if self.include_gem and "g1" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            xi1a, xi1b = list(ps("g1"))
            width = min(self.occ_spatial, self.virt_spatial)
            for k in range(width):
                ang = xi1a if (k % 2 == 0) else xi1b
                p = k
                a = self.occ_spatial + k
                self._apply_double_pair(angle=ang, p_spat=p, q_spat=a)

        # U_EXJX1^{S2}: E(theta/2) · exp(-i gamma sum n_p n_a over matching g*) · E(-theta/2)
        if self.include_exjx1 and "exjx1" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            theta_ex, gamma_ex = list(ps("exjx1"))
            width = min(self.occ_spatial, self.virt_spatial)
            gstar = [(k, self.occ_spatial + k) for k in range(width)]  # vertex-disjoint matching
            self._apply_E_echo(theta=theta_ex / 2.0, matching=gstar)
            self._apply_diag_npna_matching(gamma=gamma_ex, matching=gstar)
            self._apply_E_echo(theta=-theta_ex / 2.0, matching=gstar)

        # U_F,out^\u2020
        if self.include_fourier and "fout" in self.param_layout and self._fourier_layers > 0:
            @qml.adjoint
            def _adj_fout():
                self._fermionic_fourier_block(thetas=list(ps("fout")))

            _adj_fout()

        # SA-FLR2 (pass 2)
        if self.include_sa and "sa2" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            sa2 = list(ps("sa2"))
            width = min(self.occ_spatial, self.virt_spatial)
            for ch, theta in enumerate(sa2):
                for k in range(width):
                    p = (k + ch) % self.occ_spatial
                    a = self.occ_spatial + k
                    self._apply_double_pair(angle=theta, p_spat=p, q_spat=a)

        # Geminal G2
        if self.include_gem and "g2" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            xi2a, xi2b = list(ps("g2"))
            width = min(self.occ_spatial, self.virt_spatial)
            for k in range(width):
                ang = xi2a if (k % 2 == 0) else xi2b
                p = k
                a = self.occ_spatial + ((2 * k) % self.virt_spatial)
                self._apply_double_pair(angle=ang, p_spat=p, q_spat=a)

        # U_pair_loc^{pruned}
        if (
            self.include_pairloc
            and "pairloc" in self.param_layout
            and self.occ_spatial > 0
            and self.virt_spatial > 0
        ):
            pl_params = list(ps("pairloc"))
            idx = 0
            L = min(self.k_pairs, self.virt_spatial)
            for p in range(self.occ_spatial):
                for t in range(L):
                    a = self.occ_spatial + ((p + t) % self.virt_spatial)
                    self._apply_double_pair(angle=pl_params[idx], p_spat=p, q_spat=a)
                    idx += 1
