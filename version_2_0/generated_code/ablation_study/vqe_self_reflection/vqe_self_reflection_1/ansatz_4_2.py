from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar",
    category=DeprecationWarning,
)


class PC_SGE_BR(BaseVQEAnsatz):
    """PC-SGE-BR: Parameter-Compressed Seeded Geminal Echo with Banded Exchanges and Rank-SPB.

    Parameter-compressed variant of SGE-BR with shared angles across distance shells and low-rank
    SPB groups. Implements palindromic echoed blocks and symmetry-aware seeds.

    Args:
        device: Backend device wrapper
        hamiltonian: MolecularHamiltonian
        L (int): echo depth (palindromic blocks), default 1
        D (int): number of Jastrow distance bins, default 2
        w (int): band width for same-spin XY exchanges, default 2
        top_k_ex (int): number of additional untied exchange edges per spatial orbital, default 1
        k_gem (int): cap of geminal partners per occupied orbital, default 2
        sp_rank (Optional[int]): SPB rank (number of ring groups). If None, set to min(2, n_occ)
        sp_mode (bool): spin-symmetry aware seed (single shared seed angle). Default False
        mapping_labeling (str): {'spin_alternating','spin_uniform'}, default 'spin_alternating'

    Notes:
        - Only get_* methods of MolecularHamiltonian are used.
        - No measurement is performed here.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 1,
        D: int = 2,
        w: int = 2,
        top_k_ex: int = 1,
        k_gem: int = 2,
        sp_rank: Optional[int] = None,
        sp_mode: bool = False,
        mapping_labeling: str = "spin_alternating",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (allowed API only)
        n_qubits_hint = int(self.hamiltonian.get_n_qubits())
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        if n_so_active is None or int(n_so_active) == 0:
            n_so_active = self.hamiltonian.get_spin_orbitals()
        n_so = int(n_so_active)
        self.n_qubits = int(min(n_qubits_hint, n_so))
        self.n_spatial = self.n_qubits // 2

        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or int(ne_act) == 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons = int(ne_act)
        self.n_occ = min(self.n_spatial, self.n_electrons // 2)
        self.n_virt = max(0, self.n_spatial - self.n_occ)

        # Hyperparameters (sanitized, with conservative caps)
        self.L = max(1, int(min(L, 4)))
        self.D = max(0, int(D))
        self.w = max(0, int(min(w, max(0, self.n_spatial - 1))))
        self.top_k_ex = max(0, int(min(top_k_ex, max(0, self.n_spatial - 1))))
        self.k_gem = max(0, int(k_gem))
        self.sp_mode = bool(sp_mode)
        self.mapping_labeling = mapping_labeling if mapping_labeling in {"spin_alternating", "spin_uniform"} else "spin_alternating"

        # Two-electron safeguard (covers H2-like cases)
        self.two_electron_safeguard = (self.n_electrons <= 2) or (self.n_occ <= 1)
        if self.two_electron_safeguard:
            # widen band and expand gem coverage
            self.w = max(self.w, max(0, self.n_spatial - 1))
            self.k_gem = max(self.k_gem, max(0, self.n_spatial - 1))

        # Wire map helpers
        self.wires = list(range(self.n_qubits))
        if self.mapping_labeling == "spin_alternating":
            self.alpha = lambda p: 2 * p
            self.beta = lambda p: 2 * p + 1
        else:
            self.alpha = lambda p: p
            self.beta = lambda p: p + self.n_spatial

        # Seed matchings over spatial orbitals
        self.matching_odd: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, max(0, self.n_spatial - 1), 2)]
        self.matching_even: List[Tuple[int, int]] = [(p, p + 1) for p in range(1, max(0, self.n_spatial - 1), 2)]

        # Distance binning for Jastrow (uniform if D>0)
        self._distance_to_bin: Dict[int, int] = {}
        if self.D > 0 and self.n_spatial > 1:
            max_d = self.n_spatial - 1
            for d in range(1, max_d + 1):
                b = min(self.D - 1, (d - 1) * self.D // max(1, max_d))
                self._distance_to_bin[d] = int(b)

        # Build free exchange edges per orbital (beyond band width)
        self.ex_edges_free: List[Tuple[int, int]] = []
        if self.n_spatial > 1 and self.top_k_ex > 0:
            seen = set()
            for p in range(self.n_spatial):
                added = 0
                q_start = p + self.w + 1 if self.w > 0 else p + 2
                for q in range(q_start, self.n_spatial):
                    if added >= self.top_k_ex:
                        break
                    e = (p, q)
                    if e not in seen:
                        seen.add(e)
                        self.ex_edges_free.append(e)
                        added += 1

        # Geminal groups: group occ->virt pairs by distance d=a-i, cap k_gem per i
        gem_group: Dict[int, List[Tuple[int, int]]] = {}
        for i in range(self.n_occ):
            taken = 0
            for a in range(self.n_occ, self.n_spatial):
                if self.k_gem > 0 and taken >= self.k_gem:
                    break
                d = a - i
                if d <= 0:
                    continue
                gem_group.setdefault(d, []).append((i, a))
                taken += 1
        self.gem_groups_order: List[int] = sorted([d for d, pairs in gem_group.items() if len(pairs) > 0])
        self.gem_groups: List[List[Tuple[int, int]]] = [gem_group[d] for d in self.gem_groups_order]

        # SPB rank groups (low-rank rings) over (i,a) pairs; disabled in safeguard
        if sp_rank is None:
            sp_rank_eff = min(2, self.n_occ) if self.n_occ > 0 else 0
        else:
            sp_rank_eff = max(0, int(sp_rank))
        self.spb_groups: List[List[Tuple[int, int]]] = []
        if not self.two_electron_safeguard and sp_rank_eff > 0:
            tmp_groups: List[List[Tuple[int, int]]] = [[] for _ in range(sp_rank_eff)]
            # Distribute available gem pairs across rank groups by occupied index mod R
            all_pairs = [pair for grp in self.gem_groups for pair in grp]
            for (i, a) in all_pairs:
                if sp_rank_eff == 0:
                    break
                tmp_groups[i % sp_rank_eff].append((i, a))
            # keep only non-empty groups
            self.spb_groups = [g for g in tmp_groups if len(g) > 0]

        # Parameter accounting
        n_seed = 1 if self.sp_mode else 2
        n_loc = self.n_qubits  # one RZ per qubit
        n_jast = self.D
        n_band = self.w
        n_ex_free = len(self.ex_edges_free)
        n_gem_groups = len(self.gem_groups)
        n_spb = len(self.spb_groups)
        per_layer = n_loc + n_jast + n_band + n_ex_free + n_gem_groups + n_spb
        self.n_params = int(n_seed + self.L * per_layer)

        # Diagnostics
        self.diagnostics: Dict[str, object] = {
            "n_qubits": self.n_qubits,
            "n_spatial": self.n_spatial,
            "n_electrons": self.n_electrons,
            "n_occ": self.n_occ,
            "n_virt": self.n_virt,
            "L": self.L,
            "D": self.D,
            "w": self.w,
            "top_k_ex": self.top_k_ex,
            "k_gem": self.k_gem,
            "sp_rank": len(self.spb_groups),
            "two_electron_safeguard": self.two_electron_safeguard,
            "ex_edges_free": self.ex_edges_free,
            "gem_groups_order": self.gem_groups_order,
            "gem_group_sizes": [len(g) for g in self.gem_groups],
            "spb_group_sizes": [len(g) for g in self.spb_groups],
            "params_per_layer": per_layer,
            "total_params": self.n_params,
        }

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the PC-SGE-BR ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters of shape (n_params,)
        """
        # Prepare closed-shell HF reference
        bits = [0] * self.n_qubits
        for i in range(self.n_occ):
            aw = self.alpha(i)
            bw = self.beta(i)
            if aw < self.n_qubits:
                bits[aw] = 1
            if bw < self.n_qubits:
                bits[bw] = 1
        qml.BasisState(state=tuple(bits), wires=self.wires)

        # Helpers
        def XY(theta: float, p: int, q: int) -> None:
            if p == q:
                return
            qml.IsingXY(phi=-2.0 * theta, wires=[p, q])

        def ZZ(phi: float, p: int, q: int) -> None:
            if p == q:
                return
            qml.IsingZZ(phi=phi, wires=[p, q])

        # Seed angles
        idx = 0
        if self.sp_mode:
            s = params[idx]
            idx += 1
        else:
            s1 = params[idx]
            s2 = params[idx + 1]
            idx += 2

        # Apply seed block (even/odd perfect matchings, same-spin XY)
        if self.sp_mode:
            for (p, q) in self.matching_odd:
                XY(s, self.alpha(p), self.alpha(q))
                XY(s, self.beta(p), self.beta(q))
            for (p, q) in self.matching_even:
                XY(s, self.alpha(p), self.alpha(q))
                XY(s, self.beta(p), self.beta(q))
        else:
            for (p, q) in self.matching_odd:
                XY(s1, self.alpha(p), self.alpha(q))
                XY(s1, self.beta(p), self.beta(q))
            for (p, q) in self.matching_even:
                XY(s2, self.alpha(p), self.alpha(q))
                XY(s2, self.beta(p), self.beta(q))

        # Per-layer sizes
        n_loc = self.n_qubits
        n_jast = self.D
        n_band = self.w
        n_ex_free = len(self.ex_edges_free)
        n_gem_groups = len(self.gem_groups)
        n_spb = len(self.spb_groups)

        def apply_block(scale: float, base_idx: int) -> int:
            cur = base_idx
            # U_loc: per-qubit Z phases
            for w in self.wires:
                phi = params[cur]
                cur += 1
                qml.RZ(phi=scale * phi, wires=w)

            # U_J: ZZ by distance bins
            if n_jast > 0 and self.n_spatial > 1:
                chis = [params[cur + b] for b in range(n_jast)]
                cur += n_jast
                for p in range(self.n_spatial):
                    for q in range(p + 1, self.n_spatial):
                        d = q - p
                        b = self._distance_to_bin.get(d, 0)
                        chi = scale * chis[b]
                        ZZ(chi, self.alpha(p), self.alpha(q))
                        ZZ(chi, self.beta(p), self.beta(q))
            else:
                cur += n_jast

            # U_BG: banded same-spin XY with shared angles per offset 1..w
            for d in range(1, n_band + 1):
                gamma_d = scale * params[cur]
                cur += 1
                for p in range(0, max(0, self.n_spatial - d)):
                    XY(gamma_d, self.alpha(p), self.alpha(p + d))
                    XY(gamma_d, self.beta(p), self.beta(p + d))

            # U_EX^{free}: additional untied exchanges beyond band
            for (p, q) in self.ex_edges_free:
                theta_pq = scale * params[cur]
                cur += 1
                XY(theta_pq, self.alpha(p), self.alpha(q))
                XY(theta_pq, self.beta(p), self.beta(q))

            # U_gem^{shared}: geminal (pair double excitations) grouped by distance
            for gi in range(n_gem_groups):
                varphi = scale * params[cur]
                cur += 1
                for (i, a) in self.gem_groups[gi]:
                    qml.DoubleExcitation(phi=varphi, wires=[self.alpha(i), self.beta(i), self.alpha(a), self.beta(a)])

            # U_SPB^{rank}: low-rank SPB rings
            for bi in range(n_spb):
                lam = scale * params[cur]
                cur += 1
                for (i, a) in self.spb_groups[bi]:
                    qml.DoubleExcitation(phi=lam, wires=[self.alpha(i), self.beta(i), self.alpha(a), self.beta(a)])

            return cur

        # Echoed H/F blocks: H(+1/2), F(+1), H(-1/2) with shared parameters per layer
        for _ in range(self.L):
            base = idx
            end = apply_block(scale=0.5, base_idx=base)
            apply_block(scale=1.0, base_idx=base)
            apply_block(scale=-0.5, base_idx=base)
            idx = end

        return None
