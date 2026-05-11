from typing import cast, Dict, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SLR2ScafSinglesEXJXdbS2J(BaseVQEAnsatz):
    """SLR2-Scaf+Singles-EXJXdb-S2J ansatz.

    This implementation follows the high-level block structure in the provided idea, using
    number-conserving Givens/fermionic rotations, distance-binned Jastrow diagonals, 
    low-rank doubles channels, an EXJX echo scaffold, and shared geminal-style pair rotations.

    The ansatz scales automatically with the number of qubits; wires are ordered as [pα, pβ]
    per spatial orbital. The Hartree-Fock state is prepared as the reference state.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)

        D_orb (int, optional): depth of intra-spin nearest-neighbor fermionic Givens layers. Default: 2
        include_orb (bool, optional): include U_orb block. Default: True

        k_ZZ_early (int, optional): number of distance bins for early S^2-preserving Jastrow. Default: 3
        k_ZZ_late (int, optional): number of distance bins for late S^2-preserving Jastrow. Default: 2
        include_jastrow (bool, optional): include both early and late Jastrow blocks. Default: True

        k_singles (int, optional): number of tied singles parameters across occ->virt distances. Default: 6
        include_singles (bool, optional): include U_singles block. Default: True

        include_mes (bool, optional): include MES exchange scaffold (ring edges). Default: True

        r1 (int, optional): number of channels in first SA-FLR2 pass. Default: 4
        r2 (int, optional): number of channels in second SA-FLR2 pass. Default: 4
        include_sa (bool, optional): include both SA-FLR2 passes. Default: True

        r_ex (int, optional): number of EXJX channels. Default: 2
        ex_bins (int, optional): number of distance bins for EXJX diagonal echoes. Default: 3
        include_exjx (bool, optional): include EXJX distance-binned echo block. Default: True

        include_gem (bool, optional): include both geminal G1 and G2 blocks. Default: True

        include_fourier (bool, optional): include U_F,in and U_F,out^\u2020 (fermionic butterfly). Default: True

        k_pairs (int, optional): number of local pair excitations per occupied orbital (pruned). Default: 3
        include_pairloc (bool, optional): include pruned local pair block. Default: True

    Notes:
        - Parameter allocation is computed from the Hamiltonian getters only.
        - The circuit uses qml.SingleExcitation/qml.DoubleExcitation for number conserving unitaries
          and IsingXX/YY/ZZ plus RZ phases for Jastrow-style diagonals.
        - No measurements are performed here.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        D_orb: int = 2,
        include_orb: bool = True,
        k_ZZ_early: int = 3,
        k_ZZ_late: int = 2,
        include_jastrow: bool = True,
        k_singles: int = 6,
        include_singles: bool = True,
        include_mes: bool = True,
        r1: int = 4,
        r2: int = 4,
        include_sa: bool = True,
        r_ex: int = 2,
        ex_bins: int = 3,
        include_exjx: bool = True,
        include_gem: bool = True,
        include_fourier: bool = True,
        k_pairs: int = 3,
        include_pairloc: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Hamiltonian-derived sizes (use only allowed getters)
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
            # Fallback to half-filling if electrons not provided
            n_elec = max(0, min(n_spin_orb, 2 * (n_mo // 2)))

        self.n_qubits = n_qubits
        self.n_spin_orb = n_spin_orb
        # Ensure spatial orbitals do not exceed what can be represented by available qubits (pairs of qubits)
        self.n_spatial = max(1, min(n_spin_orb // 2, n_qubits // 2))
        self.n_elec = max(0, min(n_spin_orb, n_elec))

        # Hyperparameters
        self.D_orb = max(0, int(D_orb))
        self.include_orb = bool(include_orb)

        self.k_ZZ_early = max(0, int(k_ZZ_early))
        self.k_ZZ_late = max(0, int(k_ZZ_late))
        self.include_jastrow = bool(include_jastrow)

        self.k_singles = max(0, int(k_singles))
        self.include_singles = bool(include_singles)

        self.include_mes = bool(include_mes)

        self.r1 = max(0, int(r1))
        self.r2 = max(0, int(r2))
        self.include_sa = bool(include_sa)

        self.r_ex = max(0, int(r_ex))
        self.ex_bins = max(0, int(ex_bins))
        self.include_exjx = bool(include_exjx)

        self.include_gem = bool(include_gem)

        self.include_fourier = bool(include_fourier)

        self.k_pairs = max(0, int(k_pairs))
        self.include_pairloc = bool(include_pairloc)

        # Wire layout [pα, pβ]
        self.alpha = [2 * s for s in range(self.n_spatial) if 2 * s < self.n_qubits]
        self.beta = [2 * s + 1 for s in range(self.n_spatial) if 2 * s + 1 < self.n_qubits]

        # Occupation pattern for HF reference (fill lowest spin orbitals)
        self.occ_spin_indices = list(range(min(self.n_elec, self.n_qubits)))
        self.occ_spatial = len(self.occ_spin_indices) // 2
        self.virt_spatial = max(0, self.n_spatial - self.occ_spatial)

        # Pre-compute sizes and parameter layout
        self.param_layout: Dict[str, Tuple[int, int]] = {}
        offset = 0

        # U_orb
        n_orb = 0
        if self.include_orb and self.n_spatial > 1:
            n_orb = 2 * self.D_orb * (self.n_spatial - 1)
            self.param_layout["orb"] = (offset, n_orb)
            offset += n_orb

        # Jastrow early
        n_jearly = 0
        if self.include_jastrow and self.k_ZZ_early > 0:
            n_jearly = self.k_ZZ_early * self.n_spatial
            self.param_layout["jearly"] = (offset, n_jearly)
            offset += n_jearly

        # Singles (tied across distances)
        n_sing = 0
        if self.include_singles and self.k_singles > 0:
            n_sing = self.k_singles
            self.param_layout["singles"] = (offset, n_sing)
            offset += n_sing

        # MES ring edges
        n_mes = 0
        if self.include_mes and self.n_spatial >= 2:
            n_mes = self.n_spatial  # ring edges count
            self.param_layout["mes"] = (offset, n_mes)
            offset += n_mes

        # Fermionic Fourier (in)
        n_fin = 0
        if self.include_fourier and self.n_spatial > 1:
            layers = int(math.ceil(math.log2(self.n_spatial)))
            pairs_per_layer = self.n_spatial // 2
            n_fin = 2 * layers * pairs_per_layer  # 2 spins
            self.param_layout["fin"] = (offset, n_fin)
            offset += n_fin

        # SA-FLR2 (pass 1)
        n_sa1 = 0
        if self.include_sa and self.r1 > 0 and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_sa1 = self.r1
            self.param_layout["sa1"] = (offset, n_sa1)
            offset += n_sa1

        # EXJX echo with distance-binned diagonals
        n_exjx = 0
        if self.include_exjx and (self.r_ex > 0 or self.ex_bins > 0) and self.n_spatial > 1:
            n_exjx = self.r_ex + min(self.ex_bins, max(0, self.n_spatial - 1))
            self.param_layout["exjx"] = (offset, n_exjx)
            offset += n_exjx

        # Geminal G1 (two shared angles)
        n_g1 = 0
        if self.include_gem and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_g1 = 2
            self.param_layout["g1"] = (offset, n_g1)
            offset += n_g1

        # Fermionic Fourier (out) then adjoint
        n_fout = 0
        if self.include_fourier and self.n_spatial > 1:
            layers = int(math.ceil(math.log2(self.n_spatial)))
            pairs_per_layer = self.n_spatial // 2
            n_fout = 2 * layers * pairs_per_layer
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

        # Jastrow late
        n_jlate = 0
        if self.include_jastrow and self.k_ZZ_late > 0:
            n_jlate = self.k_ZZ_late * self.n_spatial
            self.param_layout["jlate"] = (offset, n_jlate)
            offset += n_jlate

        # Pruned local pairs
        n_pairloc = 0
        if self.include_pairloc and self.occ_spatial > 0 and self.virt_spatial > 0:
            n_pairloc = self.occ_spatial * min(self.k_pairs, self.virt_spatial)
            self.param_layout["pairloc"] = (offset, n_pairloc)
            offset += n_pairloc

        self.n_params = max(1, offset)  # at least 1 to satisfy optimizer interfaces

    # --------------------- Helper topology utilities ---------------------
    def _bitstring_hf(self) -> List[int]:
        bs = [0] * self.n_qubits
        for i in self.occ_spin_indices:
            if i < self.n_qubits:
                bs[i] = 1
        return bs

    def _pairs_nn(self, wires: List[int], start_parity: int) -> List[Tuple[int, int]]:
        # pairs (w_i, w_{i+1}) with i starting at start_parity
        pairs = []
        for i in range(start_parity, len(wires) - 1, 2):
            pairs.append((wires[i], wires[i + 1]))
        return pairs

    def _butterfly_pairs(self, wires: List[int], layer: int) -> List[Tuple[int, int]]:
        # stride-based pairing for FFT-like butterfly
        n = len(wires)
        stride = 1 << layer
        pairs = []
        for i in range(0, n, 2 * stride):
            for j in range(stride):
                a = i + j
                b = i + j + stride
                if b < n:
                    pairs.append((wires[a], wires[b]))
        return pairs

    # --------------------- Gate primitives ---------------------
    def _apply_single_excitations(self, angle: float, pairs: List[Tuple[int, int]]) -> None:
        for a, b in pairs:
            qml.SingleExcitation(phi=angle, wires=[a, b])

    def _apply_double_pair(self, angle: float, p_spat: int, q_spat: int) -> None:
        # Pair double excitation |1100> <-> |0011| with wires [pα, pβ, qα, qβ]
        if p_spat < self.n_spatial and q_spat < self.n_spatial:
            pa, pb = self.alpha[p_spat], self.beta[p_spat]
            qa, qb = self.alpha[q_spat], self.beta[q_spat]
            qml.DoubleExcitation(phi=angle, wires=[pa, pb, qa, qb])

    def _apply_jastrow_pair(self, gamma: float, i: int, j: int) -> None:
        # Implements exp(-i gamma n_i n_j) up to a global phase
        # n = (I - Z)/2 => ZZ term angle -gamma/4 plus local RZ(+gamma/4)
        qml.RZ(phi=gamma / 4.0, wires=i)
        qml.RZ(phi=gamma / 4.0, wires=j)
        qml.IsingZZ(phi=-gamma / 4.0, wires=[i, j])

    def _apply_jastrow_distance_binned(self, gammas: List[float], bins: int) -> None:
        # On a spatial ring, for distances d=1..bins apply gammas[(d-1)*N + p] across all p
        N = self.n_spatial
        if N < 2 or bins <= 0:
            return
        idx = 0
        for d in range(1, bins + 1):
            for p in range(N):
                q = (p + d) % N
                g = gammas[idx]
                idx += 1
                # Apply across all spin combinations to approximate n_p n_q with n_p = n_{pα}+n_{pβ}
                self._apply_jastrow_pair(g, self.alpha[p], self.alpha[q])
                self._apply_jastrow_pair(g, self.beta[p], self.beta[q])
                self._apply_jastrow_pair(g, self.alpha[p], self.beta[q])
                self._apply_jastrow_pair(g, self.beta[p], self.alpha[q])

    def _fermionic_givens_layers_block(self, thetas: List[float]) -> None:
        # D_orb layers of nearest-neighbor SingleExcitation within each spin chain
        idx = 0
        for _ in range(self.D_orb):
            # even-odd
            for chain in (self.alpha, self.beta):
                pairs = self._pairs_nn(chain, start_parity=0)
                for a, b in pairs:
                    qml.SingleExcitation(phi=thetas[idx], wires=[a, b])
                    idx += 1
            # odd-even
            for chain in (self.alpha, self.beta):
                pairs = self._pairs_nn(chain, start_parity=1)
                for a, b in pairs:
                    qml.SingleExcitation(phi=thetas[idx], wires=[a, b])
                    idx += 1

    def _fermionic_fourier_block(self, thetas: List[float]) -> None:
        # Butterfly across log-depth layers, for alpha and beta chains separately
        layers = int(math.ceil(math.log2(self.n_spatial))) if self.n_spatial > 1 else 0
        idx = 0
        for l in range(layers):
            for chain in (self.alpha, self.beta):
                pairs = self._butterfly_pairs(chain, layer=l)
                for a, b in pairs:
                    qml.SingleExcitation(phi=thetas[idx], wires=[a, b])
                    idx += 1

    # --------------------- Main circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,)
        """
        # 1) Prepare |HF>
        hf = self._bitstring_hf()
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # Fast access to parameter slices
        def ps(name: str) -> qml.numpy.ndarray:
            if name not in self.param_layout:
                # Return an empty view of the same type as params to avoid NumPy subclass warnings
                return params[0:0]
            off, ln = self.param_layout[name]
            return params[off : off + ln]

        # U_orb
        if self.include_orb and "orb" in self.param_layout and self.n_spatial > 1:
            self._fermionic_givens_layers_block(thetas=ps("orb"))

        # U_XJX^S2 (early, distance-binned)
        if self.include_jastrow and "jearly" in self.param_layout and self.k_ZZ_early > 0:
            self._apply_jastrow_distance_binned(gammas=list(ps("jearly")), bins=self.k_ZZ_early)

        # U_singles (irrep-tied by distance bins)
        if self.include_singles and "singles" in self.param_layout and self.virt_spatial > 0:
            sing_params = list(ps("singles"))
            K = len(sing_params)
            # spin-conserving singles across occ->virt pairs, tied by distance bin
            for p in range(self.occ_spatial):
                for a in range(self.occ_spatial, self.n_spatial):
                    d = a - p
                    if d <= 0:
                        continue
                    idx = min(d - 1, K - 1)
                    theta = sing_params[idx]
                    # alpha and beta chains
                    qml.SingleExcitation(phi=theta, wires=[self.alpha[p], self.alpha[a]])
                    qml.SingleExcitation(phi=theta, wires=[self.beta[p], self.beta[a]])

        # U_MES: ring nearest-neighbor XX+YY per edge with a single edge parameter
        if self.include_mes and "mes" in self.param_layout and self.n_spatial > 1:
            mes_params = list(ps("mes"))
            for s in range(self.n_spatial):
                t = (s + 1) % self.n_spatial
                lam = mes_params[s]
                # alpha-alpha
                qml.IsingXX(phi=lam, wires=[self.alpha[s], self.alpha[t]])
                qml.IsingYY(phi=lam, wires=[self.alpha[s], self.alpha[t]])
                # beta-beta
                qml.IsingXX(phi=lam, wires=[self.beta[s], self.beta[t]])
                qml.IsingYY(phi=lam, wires=[self.beta[s], self.beta[t]])

        # U_F,in (fermionic Fourier butterfly)
        if self.include_fourier and "fin" in self.param_layout and self.n_spatial > 1:
            self._fermionic_fourier_block(thetas=list(ps("fin")))

        # SA-FLR2 (pass 1): r1 disjoint channels with shared angle per channel
        if self.include_sa and "sa1" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            sa1_params = list(ps("sa1"))
            width = min(self.occ_spatial, self.virt_spatial)
            for ch, theta in enumerate(sa1_params):
                # greedy disjoint matching: (p, a) for k=0..width-1
                for k in range(width):
                    p = k
                    a = self.occ_spatial + ((k + ch) % self.virt_spatial)
                    self._apply_double_pair(angle=theta, p_spat=p, q_spat=a)

        # U_EXJXdb: r_ex channels of XX echoes + distance-binned ZZ diagonals (bins = ex_bins)
        if self.include_exjx and "exjx" in self.param_layout and self.n_spatial > 1:
            exjx_params = list(ps("exjx"))
            n_bins = min(self.ex_bins, max(0, self.n_spatial - 1))
            theta_ex = exjx_params[: self.r_ex]
            gamma_bins = exjx_params[self.r_ex : self.r_ex + n_bins]
            # channel XX echoes on stride-(ch+1)
            for ch, th in enumerate(theta_ex):
                stride = ch + 1
                for s in range(self.n_spatial):
                    t = (s + stride) % self.n_spatial
                    qml.IsingXX(phi=th, wires=[self.alpha[s], self.alpha[t]])
                    qml.IsingXX(phi=th, wires=[self.beta[s], self.beta[t]])
                    # simple echo via ZZ sandwich
                    qml.IsingZZ(phi=-th / 2.0, wires=[self.alpha[s], self.alpha[t]])
                    qml.IsingZZ(phi=-th / 2.0, wires=[self.beta[s], self.beta[t]])
            # distance-binned diagonals (ring)
            if n_bins > 0:
                # expand per-bin parameter to per-(bin,site) using the same gamma per site
                gammas = []
                for d in range(n_bins):
                    gammas.extend([gamma_bins[d]] * self.n_spatial)
                self._apply_jastrow_distance_binned(gammas=gammas, bins=n_bins)

        # Geminal G1: two shared angles across interspace pairs (even/odd indices)
        if self.include_gem and "g1" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            xi1a, xi1b = list(ps("g1"))
            width = min(self.occ_spatial, self.virt_spatial)
            for k in range(width):
                ang = xi1a if (k % 2 == 0) else xi1b
                p = k
                a = self.occ_spatial + k
                self._apply_double_pair(angle=ang, p_spat=p, q_spat=a)

        # U_F,out^\u2020 (apply adjoint of a Fourier block with its own parameters)
        if self.include_fourier and "fout" in self.param_layout and self.n_spatial > 1:

            @qml.adjoint
            def _adj_fourier_block():
                self._fermionic_fourier_block(thetas=list(ps("fout")))

            _adj_fourier_block()

        # SA-FLR2 (pass 2)
        if self.include_sa and "sa2" in self.param_layout and self.occ_spatial > 0 and self.virt_spatial > 0:
            sa2_params = list(ps("sa2"))
            width = min(self.occ_spatial, self.virt_spatial)
            for ch, theta in enumerate(sa2_params):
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

        # U_XJX^S2 (late)
        if self.include_jastrow and "jlate" in self.param_layout and self.k_ZZ_late > 0:
            self._apply_jastrow_distance_binned(gammas=list(ps("jlate")), bins=self.k_ZZ_late)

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
