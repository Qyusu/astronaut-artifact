from typing import Dict, List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class LeanWhitenedPPAnsatz(BaseVQEAnsatz):
    """Lean‑Whitened++: Robust Whitening (Param/Gradient Modes) + MP2‑Safe Residuals + Scheduled/Variational Heisenberg.

    Circuit-only realization of the design (optimizer/whitening logic is external).
    Canonical elements implemented:
    - HF reference preparation (Jordan–Wigner ordering (pα,pβ) for p=0..M-1)
    - OV-first symmetric Pair-SU(2) layer (per-pair α, β)
    - Distance-binned delocalizer e^{-i κ_d P_{p,p+d}}
    - Layer-2 with sub-bins: per-(d,c) shared (α_{d,c}, β_{d,c}) over pairs O^{(2)}_{d,c}
    - Optional residual per-pair SU(2) corrections
    - Heisenberg projector either via trotterized exp(-i τ_d/2 (H^α + H^β)) or variational microblocks
    - Smooth angle bounding via tanh for numerical robustness (can be disabled)

    Hyperparameters (all with defaults):
    - distance_bins: sequence of distances d to include (default [1,2,4])
    - C_sub: number of sub-bins per distance for Layer-2 (default 2). Pairs partitioned by p % C_sub.
    - use_residual: include residual set R (default False)
    - residual_frac: size of residual set ~ ceil(residual_frac * M) when not supplied (default 0.3)
    - ov_pairs: optional explicit list[(p,q)] for Layer-1 OV pairs; default deterministic mapping occ→virt
    - layer2_pairs: optional explicit dict[d] -> list[(p,q)] for base pool (before sub-binning). Default all forward (p,p+d)
    - residual_pairs: optional explicit list[(p,q)]
    - heis_mode: 'trotter' or 'variational' (default 'trotter')
    - kv_microblocks: number of variational microblocks per distance (only for heis_mode='variational', default 1)
    - use_smooth_bounding: apply tanh bounding to mapped physical angles (default True)
    - cap_su2, cap_kappa, cap_tau: safety caps for angles (defaults 1.2, 0.35, 0.6 radians)
    - gamma_su2, gamma_kappa, gamma_tau: tanh sharpness (defaults 1.5, 1.5, 1.5)

    Parameter layout (flat vector params of length n_params):
    [ L1_alphas (|O^ov|), L1_betas (|O^ov|), kappas (|D|), L2_alphas (|D|*C_sub), L2_betas (|D|*C_sub),
      R_alphas (|R|), R_betas (|R|), Heis-params (|D| for trotter; or 3*kv_microblocks*|D| for variational) ]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        distance_bins: Optional[Sequence[int]] = None,
        C_sub: int = 2,
        use_residual: bool = False,
        residual_frac: float = 0.3,
        ov_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        layer2_pairs: Optional[Dict[int, Sequence[Tuple[int, int]]]] = None,
        residual_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        heis_mode: str = "trotter",
        kv_microblocks: int = 1,
        use_smooth_bounding: bool = True,
        cap_su2: float = 1.2,
        cap_kappa: float = 0.35,
        cap_tau: float = 0.6,
        gamma_su2: float = 1.5,
        gamma_kappa: float = 1.5,
        gamma_tau: float = 1.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes from allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M_spatial: int = max(1, self.n_qubits // 2)
        ne_act = self.hamiltonian.get_active_electrons()
        ne_tot = self.hamiltonian.get_electrons()
        self.n_elec: int = ne_act if ne_act > 0 else ne_tot
        self.n_docc: int = min(self.M_spatial, self.n_elec // 2)

        # Distances and sub-bins
        self.distance_bins: List[int] = list(distance_bins) if distance_bins is not None else [1, 2, 4]
        if len(self.distance_bins) == 0:
            self.distance_bins = [1]
        self.C_sub: int = max(1, int(C_sub))

        # Bounding/smoothing settings
        self.use_smooth_bounding: bool = bool(use_smooth_bounding)
        self.cap_su2: float = float(cap_su2)
        self.cap_kappa: float = float(cap_kappa)
        self.cap_tau: float = float(cap_tau)
        self.gamma_su2: float = float(gamma_su2)
        self.gamma_kappa: float = float(gamma_kappa)
        self.gamma_tau: float = float(gamma_tau)

        # Heisenberg projector mode
        self.heis_mode: str = heis_mode.lower()
        if self.heis_mode not in ("trotter", "variational"):
            self.heis_mode = "trotter"
        self.kv_microblocks: int = max(1, int(kv_microblocks))

        # Pair sets
        self.L1_pairs: List[Tuple[int, int]] = (
            list(ov_pairs) if ov_pairs is not None else self._default_layer1_pairs()
        )

        base_L2 = (
            {int(d): list(layer2_pairs[int(d)]) for d in layer2_pairs}
            if layer2_pairs is not None
            else self._default_layer2_pairs()
        )
        # Build sub-bins O^{(2)}_{d,c}
        self.L2_pairs_by_dc: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for d, lst in base_L2.items():
            for c in range(self.C_sub):
                self.L2_pairs_by_dc[(int(d), int(c))] = []
            for (p, q) in lst:
                c = int(p % self.C_sub)
                self.L2_pairs_by_dc[(int(d), c)].append((p, q))

        # Residual pairs
        self.use_residual: bool = bool(use_residual)
        if residual_pairs is not None:
            self.R_pairs: List[Tuple[int, int]] = list(residual_pairs)
        elif self.use_residual:
            self.R_pairs = self._default_residual_pairs(frac=residual_frac, base_L2=base_L2)
        else:
            self.R_pairs = []

        # Parameter indices
        start = 0
        self.idx: Dict[str, Tuple[int, int]] = {}
        # L1: alphas, betas per pair
        n_L1 = len(self.L1_pairs)
        self.idx["L1_alpha"] = (start, start + n_L1)
        start = self.idx["L1_alpha"][1]
        self.idx["L1_beta"] = (start, start + n_L1)
        start = self.idx["L1_beta"][1]
        # Delocalizer kappas per distance
        n_D = len(self.distance_bins)
        self.idx["kappa"] = (start, start + n_D)
        start = self.idx["kappa"][1]
        # Layer-2 per (d,c): alphas then betas
        n_L2dc = n_D * self.C_sub
        self.idx["L2_alpha"] = (start, start + n_L2dc)
        start = self.idx["L2_alpha"][1]
        self.idx["L2_beta"] = (start, start + n_L2dc)
        start = self.idx["L2_beta"][1]
        # Residual alphas, betas
        n_R = len(self.R_pairs)
        self.idx["R_alpha"] = (start, start + n_R)
        start = self.idx["R_alpha"][1]
        self.idx["R_beta"] = (start, start + n_R)
        start = self.idx["R_beta"][1]
        # Heisenberg params
        if self.heis_mode == "trotter":
            n_heis = n_D
        else:
            # per distance: for each microblock we have (phiX, phiY, phiZ)
            n_heis = 3 * self.kv_microblocks * n_D
        self.idx["heis"] = (start, start + n_heis)
        start = self.idx["heis"][1]

        self.n_params: int = start

    # ---------------------------
    # Defaults for pair sets
    # ---------------------------
    def _default_layer1_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        M = self.M_spatial
        nd = self.n_docc
        nvirt = max(0, M - nd)
        if nvirt == 0 or nd == 0:
            return []
        for p in range(nd):
            q = nd + (p % nvirt)
            if q != p:
                pairs.append((p, q))
        return pairs

    def _default_layer2_pairs(self) -> Dict[int, List[Tuple[int, int]]]:
        M = self.M_spatial
        out: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.distance_bins:
            lst: List[Tuple[int, int]] = []
            for p in range(0, M - d):
                lst.append((p, p + d))
            out[int(d)] = lst
        return out

    def _default_residual_pairs(
        self, frac: float, base_L2: Dict[int, Sequence[Tuple[int, int]]]
    ) -> List[Tuple[int, int]]:
        M = self.M_spatial
        target = max(0, int(math.ceil(frac * M)))
        if target == 0:
            return []
        used = set()
        for lst in base_L2.values():
            for pq in lst:
                used.add(tuple(pq))
        R: List[Tuple[int, int]] = []
        # try distance just beyond the largest bin
        cand_ds = [max(self.distance_bins) + k for k in (1, 2, 3)]
        for d in cand_ds:
            for p in range(0, M - d):
                pq = (p, p + d)
                if pq not in used:
                    R.append(pq)
                    if len(R) >= target:
                        return R
        return R

    # ---------------------------
    # Core circuit
    # ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with layout documented in the class docstring.
        """
        # Prepare HF reference |phi_HF> in JW ordering (pα,pβ)
        occ = 2 * self.n_docc
        hf = [1 if i < occ else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Shortcuts
        def wires_for_orb(p: int) -> Tuple[int, int]:
            return 2 * p, 2 * p + 1

        def smooth(x: float, cap: float, gamma: float, enable: bool) -> float:
            return (cap * qml.numpy.tanh(gamma * x)) if enable else x

        def pair_su2(p: int, q: int, alpha: float, beta: float) -> None:
            pa, pb = wires_for_orb(p)
            qa, qb = wires_for_orb(q)
            qml.FermionicDoubleExcitation(weight=alpha / 2.0, wires1=[pa, pb], wires2=[qa, qb])
            qml.RZ(phi=-beta / 2.0, wires=pa)
            qml.RZ(phi=-beta / 2.0, wires=pb)
            qml.RZ(phi=beta / 2.0, wires=qa)
            qml.RZ(phi=beta / 2.0, wires=qb)
            qml.FermionicDoubleExcitation(weight=alpha / 2.0, wires1=[pa, pb], wires2=[qa, qb])

        def delocalizer_pair(p: int, q: int, kappa: float) -> None:
            pa, pb = wires_for_orb(p)
            qa, qb = wires_for_orb(q)
            qml.FermionicDoubleExcitation(weight=kappa, wires1=[pa, pb], wires2=[qa, qb])

        def heis_pair_twoqubit(i: int, j: int, theta: float) -> None:
            half = theta / 2.0
            qml.IsingXX(phi=half, wires=[i, j])
            qml.IsingYY(phi=half, wires=[i, j])
            qml.IsingZZ(phi=half, wires=[i, j])
            qml.IsingYY(phi=half, wires=[i, j])
            qml.IsingXX(phi=half, wires=[i, j])

        # Unpack index ranges
        i_L1a_s, i_L1a_e = self.idx["L1_alpha"]
        i_L1b_s, i_L1b_e = self.idx["L1_beta"]
        i_k_s, i_k_e = self.idx["kappa"]
        i_L2a_s, i_L2a_e = self.idx["L2_alpha"]
        i_L2b_s, i_L2b_e = self.idx["L2_beta"]
        i_Ra_s, i_Ra_e = self.idx["R_alpha"]
        i_Rb_s, i_Rb_e = self.idx["R_beta"]
        i_h_s, i_h_e = self.idx["heis"]

        # Layer 1: OV-first
        for k, (p, q) in enumerate(self.L1_pairs):
            a_raw = params[i_L1a_s + k]
            b_raw = params[i_L1b_s + k]
            a = smooth(a_raw, self.cap_su2, self.gamma_su2, self.use_smooth_bounding)
            b = smooth(b_raw, self.cap_su2, self.gamma_su2, self.use_smooth_bounding)
            pair_su2(p=p, q=q, alpha=a, beta=b)

        # Delocalizer: per distance
        for d_idx, d in enumerate(self.distance_bins):
            kappa_raw = params[i_k_s + d_idx]
            kappa = smooth(kappa_raw, self.cap_kappa, self.gamma_kappa, self.use_smooth_bounding)
            # base pool for delocalizer is all (p,p+d)
            for p in range(0, self.M_spatial - d):
                delocalizer_pair(p=p, q=p + d, kappa=kappa)

        # Layer 2: sub-binned
        for d_idx, d in enumerate(self.distance_bins):
            for c in range(self.C_sub):
                flat_idx = d_idx * self.C_sub + c
                a_raw = params[i_L2a_s + flat_idx]
                b_raw = params[i_L2b_s + flat_idx]
                a = smooth(a_raw, self.cap_su2, self.gamma_su2, self.use_smooth_bounding)
                b = smooth(b_raw, self.cap_su2, self.gamma_su2, self.use_smooth_bounding)
                for (p, q) in self.L2_pairs_by_dc.get((int(d), int(c)), []):
                    pair_su2(p=p, q=q, alpha=a, beta=b)

        # Residual corrections
        for k, (p, q) in enumerate(self.R_pairs):
            a_raw = params[i_Ra_s + k] if i_Ra_e > i_Ra_s else 0.0
            b_raw = params[i_Rb_s + k] if i_Rb_e > i_Rb_s else 0.0
            a = smooth(a_raw, self.cap_su2, self.gamma_su2, self.use_smooth_bounding)
            b = smooth(b_raw, self.cap_su2, self.gamma_su2, self.use_smooth_bounding)
            pair_su2(p=p, q=q, alpha=a, beta=b)

        # Heisenberg projector
        if self.heis_mode == "trotter":
            # τ per distance; schedule by (d+1)-coloring using color = p % (d+1)
            for d_idx, d in enumerate(self.distance_bins):
                tau_raw = params[i_h_s + d_idx]
                tau = smooth(tau_raw, self.cap_tau, self.gamma_tau, self.use_smooth_bounding)
                colors = max(1, int(d) + 1)
                for color in range(colors):
                    # color slice: pairs (p,p+d) with p % colors == color
                    for p in range(0, self.M_spatial - d):
                        if (p % colors) != color:
                            continue
                        q = p + d
                        pa, pb = 2 * p, 2 * p + 1
                        qa, qb = 2 * q, 2 * q + 1
                        heis_pair_twoqubit(i=pa, j=qa, theta=tau)
                        heis_pair_twoqubit(i=pb, j=qb, theta=tau)
        else:
            # variational projector: for each distance and microblock, shared angles (phiX, phiY, phiZ)
            # Params layout for heis block: for d in D, for m in 0..kv-1: (phiX, phiY, phiZ)
            offset = i_h_s
            for d_idx, d in enumerate(self.distance_bins):
                for m in range(self.kv_microblocks):
                    phiX_raw = params[offset]
                    phiY_raw = params[offset + 1]
                    phiZ_raw = params[offset + 2]
                    offset += 3
                    phiX = smooth(phiX_raw, self.cap_tau, self.gamma_tau, self.use_smooth_bounding)
                    phiY = smooth(phiY_raw, self.cap_tau, self.gamma_tau, self.use_smooth_bounding)
                    phiZ = smooth(phiZ_raw, self.cap_tau, self.gamma_tau, self.use_smooth_bounding)
                    colors = max(1, int(d) + 1)
                    for color in range(colors):
                        for p in range(0, self.M_spatial - d):
                            if (p % colors) != color:
                                continue
                            q = p + d
                            pa, pb = 2 * p, 2 * p + 1
                            qa, qb = 2 * q, 2 * q + 1
                            # α channel
                            qml.IsingXX(phi=phiX, wires=[pa, qa])
                            qml.IsingYY(phi=phiY, wires=[pa, qa])
                            qml.IsingZZ(phi=phiZ, wires=[pa, qa])
                            # β channel
                            qml.IsingXX(phi=phiX, wires=[pb, qb])
                            qml.IsingYY(phi=phiY, wires=[pb, qb])
                            qml.IsingZZ(phi=phiZ, wires=[pb, qb])
