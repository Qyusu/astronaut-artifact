from typing import List, Tuple, Optional, Dict, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRScafSharedSinglesEXJX1S2J(BaseVQEAnsatz):
    """LR-ScafShared+Singles-EXJX1-S2J (resource-accounted, parameters & escalation-aware)

    Compact, number- and S_z-conserving ansatz with:
    - Orbital Givens rotations (spin-adapted)
    - Early density Jastrow (ZZ) on top-k spatial pairs
    - Shared-parameter fermionic singles (selected occ→virt pairs)
    - MES_shared: two shared XY couplings per spin chain (α, β)
    - Two-pass FFFT-like fermionic mixers (log-depth stages per spin)
    - SA-FLR2-style r_total shared XY layers per spin
    - EXJX-lite echo (two global parameters)
    - Four shared geminal XY layers on intra-orbital (α-β)
    - Local pair XX couplings over occupied region (k rounds)

    Defaults are conservative and qubit-count independent.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        D_orb: int = 1,
        r_total: int = 4,
        k: int = 3,
        k_ZZ: Optional[int] = None,
        K_sing: int = 4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes from allowed API methods only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.n_qubits
        self.Ns: int = max(0, self.n_spin_orb // 2)  # number of spatial orbitals
        self.nelec: int = self.hamiltonian.get_electrons()

        # Closed-shell baseline for occupied spatial orbitals
        self.N_occ: int = min(self.Ns, max(0, self.nelec // 2))

        # Hyperparameters (with safe caps and defaults)
        self.D_orb: int = max(0, int(D_orb))
        self.k: int = max(0, int(k))
        # k_ZZ default = min(3, ceil(0.2*Ns))
        default_kZZ = min(3, math.ceil(0.2 * self.Ns)) if self.Ns > 0 else 0
        self.k_ZZ: int = max(0, int(default_kZZ if k_ZZ is None else k_ZZ))
        # r_total cap at min(16, Ns)
        self.r_total_max: int = min(16, self.Ns)
        self.r_total: int = min(max(0, int(r_total)), self.r_total_max)
        self.K_sing: int = max(0, int(K_sing))

        # Mapping helpers for interleaved ordering [orb_a, orb_b, ...]
        self._wa = lambda s: 2 * s
        self._wb = lambda s: 2 * s + 1

        # Precompute spatial neighbour list
        self.nn_pairs: List[Tuple[int, int]] = (
            [(s, s + 1) for s in range(self.Ns - 1)] if self.Ns >= 2 else []
        )

        # Top-k_ZZ spatial pairs (adjacent by default)
        self.zz_pairs: List[Tuple[int, int]] = self.nn_pairs[: min(self.k_ZZ, len(self.nn_pairs))]

        # Singles selection: choose up to K_sing occ→virt pairs, nearest-virt priority
        self.singles_pairs: List[Tuple[int, int]] = []
        if self.N_occ < self.Ns:
            virt_start = self.N_occ
            occ_ids = list(range(self.N_occ))
            v = virt_start
            idx = 0
            while len(self.singles_pairs) < self.K_sing and v < self.Ns and self.N_occ > 0:
                i = occ_ids[idx % len(occ_ids)]
                self.singles_pairs.append((i, v))
                idx += 1
                if idx % len(occ_ids) == 0:
                    v += 1

        # FFFT stages (per spin): L = floor(log2 Ns)
        self.ffft_L: int = int(math.floor(math.log2(self.Ns))) if self.Ns >= 2 else 0

        # Parameter slicing registry
        self._slices: Dict[str, Tuple[int, int]] = {}
        cursor = 0

        def add_slice(name: str, count: int) -> None:
            nonlocal cursor
            count = max(0, int(count))
            self._slices[name] = (cursor, cursor + count)
            cursor += count

        # P_orb = 2 * D_orb * (Ns - 1)
        P_orb = 2 * self.D_orb * max(self.Ns - 1, 0)
        add_slice("orb", P_orb)

        # P_XJX_early = k_ZZ
        P_xjx = len(self.zz_pairs)
        add_slice("xjx_early", P_xjx)

        # P_singles = len(selected singles) (shared across spins)
        P_sing = len(self.singles_pairs)
        add_slice("singles", P_sing)

        # P_MES = 2 if Ns>=2 else 0
        P_mes = 2 if self.Ns >= 2 else 0
        add_slice("mes", P_mes)

        # P_FFT = N * floor(log2(N/2)) = 2*Ns * L
        P_fft = self.n_spin_orb * self.ffft_L if self.ffft_L > 0 else 0
        add_slice("fft_in", P_fft)   # first pass
        add_slice("fft_out", P_fft)  # second pass

        # P_SA = 2 * r_total (two spins)
        P_sa = 2 * self.r_total if self.Ns >= 2 else 0
        add_slice("sa", P_sa)

        # P_EXJX = 2 (theta_echo, gamma_echo)
        add_slice("exjx", 2)

        # P_gem = 4 shared geminal angles
        add_slice("gem", 4)

        # P_pairloc = 2 * k * (N_occ - 1) (alpha+beta over occupied edges)
        P_pl = 2 * self.k * max(self.N_occ - 1, 0)
        add_slice("pairloc", P_pl)

        self.n_params: int = cursor if cursor > 0 else 1

    # Utility builders
    def _path(self, p: int, q: int) -> List[int]:
        if p <= q:
            return list(range(p, q + 1))
        return list(range(q, p + 1))

    def _adjacent_matchings(self) -> List[List[Tuple[int, int]]]:
        # Two edge-disjoint matchings on a line: start at 0 and at 1
        m0 = [(s, s + 1) for s in range(0, self.Ns - 1, 2)]
        m1 = [(s, s + 1) for s in range(1, self.Ns - 1, 2)]
        return [m0, m1]

    def _ffft_stage_pairs(self, stage: int) -> List[Tuple[int, int]]:
        # Butterfly-style pairs on spatial indices at stride 2^stage
        if self.Ns < 2 or stage < 0:
            return []
        stride = 1 << stage
        block = stride << 1
        pairs: List[Tuple[int, int]] = []
        for base in range(0, self.Ns - stride, block):
            for i in range(stride):
                a = base + i
                b = base + i + stride
                if b < self.Ns:
                    pairs.append((a, b))
        return pairs

    def _slice(self, name: str) -> Tuple[int, int]:
        return self._slices.get(name, (0, 0))

    def _prepare_hf(self) -> None:
        # Build basis state as a plain Python list to avoid array subclass wrap warnings
        occ = min(self.nelec, self.n_spin_orb)
        state = [1 if w < occ else 0 for w in range(self.n_spin_orb)]
        qml.BasisState(state=state, wires=list(range(self.n_spin_orb)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-ScafShared+Singles-EXJX1-S2J ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        self._prepare_hf()

        def seg(a: Tuple[int, int]) -> qml.numpy.ndarray:
            return params[a[0]: a[1]] if (a[1] - a[0]) > 0 else qml.numpy.array([])

        p_orb = seg(self._slice("orb"))
        p_xjx = seg(self._slice("xjx_early"))
        p_sing = seg(self._slice("singles"))
        p_mes = seg(self._slice("mes"))
        p_fft_in = seg(self._slice("fft_in"))
        p_fft_out = seg(self._slice("fft_out"))
        p_sa = seg(self._slice("sa"))
        p_exjx = seg(self._slice("exjx"))
        p_gem = seg(self._slice("gem"))
        p_pl = seg(self._slice("pairloc"))

        # 1) Orbital rotations: 2*D_orb sweeps over two matchings per sweep
        if p_orb.size > 0 and self.Ns >= 2:
            matchings = self._adjacent_matchings()
            idx = 0
            for _ in range(2 * self.D_orb):
                for matching in matchings:
                    for (i, j) in matching:
                        qa, qb = self._wa(i), self._wb(i)
                        ra, rb = self._wa(j), self._wb(j)
                        if idx < p_orb.size:
                            qml.OrbitalRotation(phi=p_orb[idx], wires=[qa, qb, ra, rb])
                            idx += 1

        # 2) Early XJX (density Jastrow) on top-k spatial pairs (α-α and β-β)
        if p_xjx.size > 0 and len(self.zz_pairs) > 0:
            for k, (i, j) in enumerate(self.zz_pairs[: p_xjx.size]):
                phi = p_xjx[k]
                qml.IsingZZ(phi=phi, wires=[self._wa(i), self._wa(j)])
                qml.IsingZZ(phi=phi, wires=[self._wb(i), self._wb(j)])

        # 3) Shared-parameter fermionic singles on selected occ→virt pairs (apply to α and β)
        if p_sing.size > 0 and len(self.singles_pairs) > 0:
            for k, (i, a) in enumerate(self.singles_pairs[: p_sing.size]):
                th = p_sing[k]
                # alpha
                qml.FermionicSingleExcitation(weight=th, wires=self._path(self._wa(i), self._wa(a)))
                # beta
                qml.FermionicSingleExcitation(weight=th, wires=self._path(self._wb(i), self._wb(a)))

        # 4) MES_shared: two shared XY layers along α and β chains
        if p_mes.size >= 1 and self.Ns >= 2:
            lam1 = p_mes[0]
            for (i, j) in self.nn_pairs:
                qml.IsingXY(phi=lam1, wires=[self._wa(i), self._wa(j)])
                qml.IsingXY(phi=lam1, wires=[self._wb(i), self._wb(j)])
        if p_mes.size >= 2 and self.Ns >= 2:
            lam2 = p_mes[1]
            for (i, j) in reversed(self.nn_pairs):
                qml.IsingXY(phi=lam2, wires=[self._wa(i), self._wa(j)])
                qml.IsingXY(phi=lam2, wires=[self._wb(i), self._wb(j)])

        # 5) FFFT-like mixers (two passes): per stage pairs for each spin, unique parameter per pair
        def apply_ffft(pass_params: qml.numpy.ndarray) -> None:
            if pass_params.size == 0 or self.ffft_L == 0:
                return
            idx = 0
            for t in range(self.ffft_L):
                stage_pairs = self._ffft_stage_pairs(t)
                # alpha spin
                for (i, j) in stage_pairs:
                    if idx < pass_params.size:
                        qml.FermionicSingleExcitation(weight=pass_params[idx], wires=self._path(self._wa(i), self._wa(j)))
                        idx += 1
                # beta spin
                for (i, j) in stage_pairs:
                    if idx < pass_params.size:
                        qml.FermionicSingleExcitation(weight=pass_params[idx], wires=self._path(self._wb(i), self._wb(j)))
                        idx += 1
        apply_ffft(p_fft_in)
        apply_ffft(p_fft_out)

        # 6) SA-FLR2 shared XY layers: r_total per spin, shared angle per layer
        if p_sa.size > 0 and self.Ns >= 2:
            # first r_total for alpha, next r_total for beta
            half = min(self.r_total, p_sa.size)
            # alpha chain layers
            for r in range(min(self.r_total, half)):
                phi = p_sa[r]
                for (i, j) in self.nn_pairs:
                    qml.IsingXY(phi=phi, wires=[self._wa(i), self._wa(j)])
            # beta chain layers
            for r in range(min(self.r_total, p_sa.size - half)):
                phi = p_sa[half + r]
                for (i, j) in self.nn_pairs:
                    qml.IsingXY(phi=phi, wires=[self._wb(i), self._wb(j)])

        # 7) EXJX-lite echo: (theta_echo, gamma_echo)
        if p_exjx.size >= 1 and len(self.singles_pairs) > 0:
            theta_echo = p_exjx[0]
            for (i, a) in self.singles_pairs:
                qml.FermionicSingleExcitation(weight=theta_echo, wires=self._path(self._wa(i), self._wa(a)))
                qml.FermionicSingleExcitation(weight=theta_echo, wires=self._path(self._wb(i), self._wb(a)))
        if p_exjx.size >= 2 and self.Ns >= 2:
            gamma_echo = p_exjx[1]
            for (i, j) in self.nn_pairs:
                qml.IsingZZ(phi=gamma_echo, wires=[self._wa(i), self._wa(j)])
                qml.IsingZZ(phi=gamma_echo, wires=[self._wb(i), self._wb(j)])

        # 8) Geminal shared layers: four shared IsingXY angles on intra-orbital (α-β)
        if p_gem.size > 0 and self.Ns > 0:
            for g in p_gem:
                for s in range(self.Ns):
                    qml.IsingXY(phi=g, wires=[self._wa(s), self._wb(s)])

        # 9) Pair-localization XX over occupied region: k rounds, per-edge per-spin parameters
        if p_pl.size > 0 and self.N_occ >= 2:
            idx = 0
            for _ in range(self.k):
                for e in range(self.N_occ - 1):
                    if idx < p_pl.size:
                        qml.IsingXX(phi=p_pl[idx], wires=[self._wa(e), self._wa(e + 1)])
                        idx += 1
                    if idx < p_pl.size:
                        qml.IsingXX(phi=p_pl[idx], wires=[self._wb(e), self._wb(e + 1)])
                        idx += 1
