from typing import List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class LeanFinalV3Ansatz(BaseVQEAnsatz):
    """Lean‑Final v3: Canonical‑Compiled OV‑first Symmetric Pair‑SU(2) + Auto‑κ Delocalizer + Prescreened GS + Trainable Heisenberg.

    Canonical choices embedded:
    - Jordan–Wigner mapping with wires ordered by spatial orbital as (pα,pβ) for p=0..M-1
    - Pair-SU(2) blocks implemented via FermionicDoubleExcitation and number-imbalance via RZ
    - Delocalizer layer over distance bins D with trainable κ_d (clipped to [kappa_min, kappa_max])
    - Distance-binned Layer-2 with shared (α_d, β_d)
    - Optional residual per-pair corrections (disabled by default for reproducibility)
    - Trainable Heisenberg per distance bin τ_d (clipped to [0, τ_max]) acting on spin channels separately

    Hyperparameters:
    - distance_bins: list of spatial-distance bins to use; default [1, 2, 4]
    - use_residual: whether to include a residual per-pair correction set R (default False)
    - residual_frac: fraction of M used to size residual set when not supplied (default 0.3)
    - ov_pairs: optional explicit OV pair list for Layer-1 (list of (p,q) in spatial indices). If None, a deterministic default is generated.
    - layer2_pairs: optional explicit dict mapping distance->list[(p,q)]. If None, use all forward pairs (p, p+d) for each distance d in distance_bins.
    - residual_pairs: optional explicit residual pairs list. If None and use_residual True, a deterministic fallback is generated.
    - kappa_min, kappa_max: bounds for κ_d (default 0.0, 0.35)
    - kappa_scales: per-distance scale multipliers c_k for Auto-κ initialization heuristic (used to define recommended ranges; values are not used to modify params directly).
    - tau_max: upper bound for τ_d (default 0.6)

    Notes:
    - The circuit expects a flat params vector of length self.n_params. Do not modify params; we only read and clip where required.
    - Qubit count is inferred from the MolecularHamiltonian via get_n_qubits().
    - Hartree–Fock reference |phi_HF> is prepared automatically.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        distance_bins: Optional[Sequence[int]] = None,
        use_residual: bool = False,
        residual_frac: float = 0.3,
        ov_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        layer2_pairs: Optional[dict] = None,
        residual_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        kappa_min: float = 0.0,
        kappa_max: float = 0.35,
        kappa_scales: Optional[Sequence[float]] = None,
        tau_max: float = 0.6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M_spatial: int = max(1, self.n_qubits // 2)
        # electrons: prefer active electrons if available else total
        ne_act: int = self.hamiltonian.get_active_electrons()
        ne_tot: int = self.hamiltonian.get_electrons()
        self.n_elec: int = ne_act if ne_act > 0 else ne_tot
        self.n_docc: int = min(self.M_spatial, self.n_elec // 2)

        # bins and bounds
        self.distance_bins: List[int] = list(distance_bins) if distance_bins is not None else [1, 2, 4]
        if len(self.distance_bins) == 0:
            self.distance_bins = [1]
        self.kappa_min: float = float(kappa_min)
        self.kappa_max: float = float(kappa_max)
        self.tau_max: float = float(tau_max)

        # Auto-κ scales per bin
        if kappa_scales is None or len(kappa_scales) == 0:
            # Conservative defaults decreasing with distance
            self.kappa_scales: List[float] = [0.8, 0.6, 0.4][: len(self.distance_bins)]
            if len(self.kappa_scales) < len(self.distance_bins):
                # extend by geometric decay
                last = self.kappa_scales[-1]
                for _ in range(len(self.distance_bins) - len(self.kappa_scales)):
                    last *= 0.75
                    self.kappa_scales.append(last)
        else:
            self.kappa_scales = list(kappa_scales)[: len(self.distance_bins)]
            if len(self.kappa_scales) < len(self.distance_bins):
                self.kappa_scales += [self.kappa_scales[-1]] * (len(self.distance_bins) - len(self.kappa_scales))

        # Determine pair sets
        self.L1_pairs: List[Tuple[int, int]] = (
            list(ov_pairs) if ov_pairs is not None else self._default_layer1_pairs()
        )

        self.L2_pairs_by_d = (
            {int(d): list(layer2_pairs[int(d)]) for d in layer2_pairs}
            if layer2_pairs is not None
            else self._default_layer2_pairs()
        )

        self.use_residual: bool = bool(use_residual)
        if residual_pairs is not None:
            self.R_pairs: List[Tuple[int, int]] = list(residual_pairs)
        elif self.use_residual:
            self.R_pairs = self._default_residual_pairs(frac=residual_frac)
        else:
            self.R_pairs = []

        # Build index mapping for the flat parameter vector
        # Layout:
        # [ L1_alphas | L1_betas | kappas(d) | L2_alphas(d) | L2_betas(d) | R_alphas | R_betas | taus(d) ]
        self.idx: dict = {}
        start = 0
        self.idx["L1_alpha"] = (start, start + len(self.L1_pairs))
        start = self.idx["L1_alpha"][1]
        self.idx["L1_beta"] = (start, start + len(self.L1_pairs))
        start = self.idx["L1_beta"][1]
        self.idx["kappa"] = (start, start + len(self.distance_bins))
        start = self.idx["kappa"][1]
        self.idx["L2_alpha"] = (start, start + len(self.distance_bins))
        start = self.idx["L2_alpha"][1]
        self.idx["L2_beta"] = (start, start + len(self.distance_bins))
        start = self.idx["L2_beta"][1]
        self.idx["R_alpha"] = (start, start + len(self.R_pairs))
        start = self.idx["R_alpha"][1]
        self.idx["R_beta"] = (start, start + len(self.R_pairs))
        start = self.idx["R_beta"][1]
        self.idx["tau"] = (start, start + len(self.distance_bins))
        start = self.idx["tau"][1]

        self.n_params: int = start

    # ---------------------------
    # Helper builders
    # ---------------------------
    def _default_layer1_pairs(self) -> List[Tuple[int, int]]:
        """Deterministic OV selection of size ~min(M, n_docc): maps each occupied p to a virtual q by wrap-around.
        Returns list of (p, q) in spatial-orbital indices (0..M-1).
        """
        pairs: List[Tuple[int, int]] = []
        M = self.M_spatial
        nd = self.n_docc
        nvirt = max(0, M - nd)
        if nvirt == 0:
            return []
        for p in range(nd):
            q = nd + (p % nvirt)
            if q != p:
                pairs.append((p, q))
        return pairs

    def _default_layer2_pairs(self) -> dict:
        """All forward pairs per distance bin: for each d, include (p, p+d) when valid."""
        M = self.M_spatial
        pairs_by_d = {}
        for d in self.distance_bins:
            lst: List[Tuple[int, int]] = []
            for p in range(0, M - d):
                lst.append((p, p + d))
            pairs_by_d[int(d)] = lst
        return pairs_by_d

    def _default_residual_pairs(self, frac: float) -> List[Tuple[int, int]]:
        """Construct a small residual set R using next-nearest distances not already in Layer-2.
        Defaults to distance=3 if possible, else largest distance in bins + 1, avoiding duplicates.
        """
        M = self.M_spatial
        if M <= 4:
            return []
        target = max(1, int(math.ceil(frac * M)))
        existing = set()
        for d, lst in self.L2_pairs_by_d.items():
            for pq in lst:
                existing.add(tuple(pq))
        R: List[Tuple[int, int]] = []
        candidate_ds: List[int] = []
        if 3 not in self.distance_bins:
            candidate_ds.append(3)
        candidate_ds += [max(self.distance_bins) + 1, max(self.distance_bins) + 2]
        for d in candidate_ds:
            for p in range(0, M - d):
                pq = (p, p + d)
                if pq not in existing:
                    R.append(pq)
                    if len(R) >= target:
                        return R
        return R

    # ---------------------------
    # Core circuit
    # ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
                Layout: [L1_alphas, L1_betas, kappas(d), L2_alphas(d), L2_betas(d), R_alphas, R_betas, taus(d)]
        """
        # Prepare HF reference state |phi_HF> in JW with (pα,pβ) ordering
        occ_spins = 2 * self.n_docc
        hf_bits = np.zeros(self.n_qubits, dtype=int)
        if occ_spins > 0:
            hf_bits = np.array([1 if i < occ_spins else 0 for i in range(self.n_qubits)], dtype=int)
        qml.BasisState(state=hf_bits, wires=range(self.n_qubits))

        # Utility closures
        def wires_for_orb(p: int) -> Tuple[int, int]:
            return 2 * p, 2 * p + 1

        def pair_su2(p: int, q: int, alpha: float, beta: float) -> None:
            pa, pb = wires_for_orb(p)
            qa, qb = wires_for_orb(q)
            # symmetric entangler — imbalance — entangler
            qml.FermionicDoubleExcitation(weight=alpha / 2.0, wires1=[pa, pb], wires2=[qa, qb])
            # imbalance exp(-i beta/2 (N_p - N_q)) ≡ RZ(-beta/2) on p spins, RZ(+beta/2) on q spins (global phase ignored)
            qml.RZ(phi=-beta / 2.0, wires=pa)
            qml.RZ(phi=-beta / 2.0, wires=pb)
            qml.RZ(phi=beta / 2.0, wires=qa)
            qml.RZ(phi=beta / 2.0, wires=qb)
            qml.FermionicDoubleExcitation(weight=alpha / 2.0, wires1=[pa, pb], wires2=[qa, qb])

        def delocalizer_pair(p: int, q: int, kappa: float) -> None:
            pa, pb = wires_for_orb(p)
            qa, qb = wires_for_orb(q)
            qml.FermionicDoubleExcitation(weight=kappa, wires1=[pa, pb], wires2=[qa, qb])

        def heisenberg_pair(i: int, j: int, theta: float) -> None:
            # 2nd order symmetric Trotter for exp(-i theta/2 (XX+YY+ZZ))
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
        i_t_s, i_t_e = self.idx["tau"]

        # Layer 1: OV-first symmetric Pair-SU(2)
        for k, (p, q) in enumerate(self.L1_pairs):
            alpha_k = params[i_L1a_s + k]
            beta_k = params[i_L1b_s + k]
            pair_su2(p=p, q=q, alpha=alpha_k, beta=beta_k)

        # Delocalizer: Auto-κ per distance bin (clipped)
        for d_idx, d in enumerate(self.distance_bins):
            kappa_raw = params[i_k_s + d_idx]
            kappa = qml.numpy.clip(kappa_raw, self.kappa_min, self.kappa_max)
            for (p, q) in self.L2_pairs_by_d.get(int(d), []):
                delocalizer_pair(p=p, q=q, kappa=kappa)

        # Layer 2: distance-binned symmetric Pair-SU(2)
        for d_idx, d in enumerate(self.distance_bins):
            alpha_d = params[i_L2a_s + d_idx]
            beta_d = params[i_L2b_s + d_idx]
            for (p, q) in self.L2_pairs_by_d.get(int(d), []):
                pair_su2(p=p, q=q, alpha=alpha_d, beta=beta_d)

        # Residual corrections (if any)
        for k, (p, q) in enumerate(self.R_pairs):
            alpha_k = params[i_Ra_s + k] if i_Ra_e > i_Ra_s else 0.0
            beta_k = params[i_Rb_s + k] if i_Rb_e > i_Rb_s else 0.0
            pair_su2(p=p, q=q, alpha=alpha_k, beta=beta_k)

        # Trainable Heisenberg per distance bin (on union of Layer-2 pairs of that bin and any residuals at same distance)
        # Build quick lookup for residuals by distance
        R_by_d = {}
        for (p, q) in self.R_pairs:
            d = abs(q - p)
            R_by_d.setdefault(int(d), []).append((p, q))

        for d_idx, d in enumerate(self.distance_bins):
            tau_raw = params[i_t_s + d_idx]
            tau = qml.numpy.clip(tau_raw, 0.0, self.tau_max)
            # Union for this distance
            union_pairs = list(self.L2_pairs_by_d.get(int(d), [])) + list(R_by_d.get(int(d), []))
            for (p, q) in union_pairs:
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                heisenberg_pair(i=pa, j=qa, theta=tau)
                heisenberg_pair(i=pb, j=qb, theta=tau)
