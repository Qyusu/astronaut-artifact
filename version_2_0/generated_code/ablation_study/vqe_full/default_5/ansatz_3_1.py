from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRXJDAHAGPAnsatz(BaseVQEAnsatz):
    """LRXJ‑DAH‑AGP (v2.0) ansatz.

    Cluster-aware layered ansatz with XY, ZZ, DAH (density-assisted hopping),
    pair-hopping-style XY couplings, spin-difference ZZ, and on-site alpha-beta ZZ.

    The circuit is constructed to be independent of the number of qubits and adapts
    automatically to the molecular active space size. It prepares an HF reference
    and applies L layers of scheduled, bin-partitioned two-qubit blocks with
    symmetric-Trotterized DAH substeps.

    Args:
        device (BaseDevice): execution device (unused here, stored by base class)
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (used only for sizes)
        n_layers (int, optional): number of ansatz layers L. Default: 2
        n_bins (int, optional): number of non-overlapping bins D used to color/schedule
            nearest-neighbor spatial pairs. Default: 2
        dah_trotter_steps (int, optional): symmetric Trotter substeps S for DAH. Default: 2
        zz_range (int, optional): include ZZ couplings up to this spatial distance (>=1).
            Default: 2
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        n_bins: int = 2,
        dah_trotter_steps: int = 2,
        zz_range: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from MolecularHamiltonian (use only allowed getters)
        n_qubits = self.hamiltonian.get_n_qubits()
        self.n_qubits: int = int(n_qubits)

        # Spatial/Spin partition
        self.n_spatial_orbitals: int = self.n_qubits // 2
        # Wires are mapped as: p_alpha = 2*p, p_beta = 2*p+1
        self.alpha_wires: List[int] = [2 * p for p in range(self.n_spatial_orbitals)]
        self.beta_wires: List[int] = [2 * p + 1 for p in range(self.n_spatial_orbitals)]

        # HF state from (active) electrons
        ne_act = getattr(self.hamiltonian, "get_active_electrons")
        n_el = int(ne_act()) if callable(ne_act) else int(self.hamiltonian.get_electrons())
        self.n_electrons: int = n_el

        # Hyperparameters
        self.n_layers: int = int(max(1, n_layers))
        self.n_bins: int = int(max(1, n_bins))
        self.dah_trotter_steps: int = int(max(1, dah_trotter_steps))
        self.zz_range: int = int(max(1, zz_range))

        # Parameterization per layer:
        # [theta_xy (D)] + [gamma_zz (1)] + [zeta_dah (D)] + [kappa_pair (D)] + [mu_spin_diff (D)] + [eta_onsite (1)]
        # total per layer = 4*D + 2
        self.params_per_layer: int = 4 * self.n_bins + 2
        self.n_params: int = self.n_layers * self.params_per_layer

        # Build binning for nearest-neighbor spatial pairs to minimize overlap
        self.bin_pairs: Dict[int, List[Tuple[int, int]]] = self._build_bin_pairs(self.n_spatial_orbitals, self.n_bins)
        # Precompute limited-range ZZ pairs across spatial orbitals
        self.zz_pairs: List[Tuple[int, int]] = self._build_zz_pairs(self.n_spatial_orbitals, self.zz_range)

        # Store a recommended initialization (not used inside circuit), chemistry-informed small angles
        self.recommended_init = self._build_recommended_init(
            theta_xy_default=0.12,
            gamma_zz_default=0.05,
            zeta_dah_default=0.08,
            kappa_pair_default=0.07,
            mu_spin_diff_default=0.03,
            eta_onsite_default=0.04,
        )

    def _hf_bitstring(self) -> List[int]:
        # Doubly occupy the lowest n_electrons/2 spatial orbitals
        occ_spatial = max(0, min(self.n_spatial_orbitals, self.n_electrons // 2))
        bits = [0] * self.n_qubits
        for p in range(occ_spatial):
            bits[self.alpha_wires[p]] = 1
            bits[self.beta_wires[p]] = 1
        return bits

    @staticmethod
    def _build_bin_pairs(n_spatial: int, n_bins: int) -> Dict[int, List[Tuple[int, int]]]:
        # Use nearest-neighbor spatial pairs (p, p+1), colored by p % n_bins
        bins: Dict[int, List[Tuple[int, int]]] = {d: [] for d in range(n_bins)}
        for p in range(n_spatial - 1):
            bins[p % n_bins].append((p, p + 1))
        return bins

    @staticmethod
    def _build_zz_pairs(n_spatial: int, zz_range: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(n_spatial):
            for q in range(p + 1, min(n_spatial, p + 1 + zz_range)):
                pairs.append((p, q))
        return pairs

    def _idx_slices(self, layer: int) -> Dict[str, slice]:
        # Map layer to parameter slices
        base = layer * self.params_per_layer
        D = self.n_bins
        slices = {
            "theta_xy": slice(base + 0, base + D),
            "gamma_zz": slice(base + D, base + D + 1),
            "zeta_dah": slice(base + D + 1, base + 2 * D + 1),
            "kappa_pair": slice(base + 2 * D + 1, base + 3 * D + 1),
            "mu_spin_diff": slice(base + 3 * D + 1, base + 4 * D + 1),
            "eta_onsite": slice(base + 4 * D + 1, base + 4 * D + 2),
        }
        return slices

    def _build_recommended_init(
        self,
        theta_xy_default: float,
        gamma_zz_default: float,
        zeta_dah_default: float,
        kappa_pair_default: float,
        mu_spin_diff_default: float,
        eta_onsite_default: float,
    ):
        import numpy as _np

        x = []
        for _ in range(self.n_layers):
            x.extend([theta_xy_default] * self.n_bins)
            x.extend([gamma_zz_default])
            x.extend([zeta_dah_default] * self.n_bins)
            x.extend([kappa_pair_default] * self.n_bins)
            x.extend([mu_spin_diff_default] * self.n_bins)
            x.extend([eta_onsite_default])
        return _np.array(x, dtype=float)

    def _apply_xy_evolution(self, angle: float, w0: int, w1: int) -> None:
        # Implements exp(i * angle * (X_i X_j + Y_i Y_j))
        qml.IsingXX(phi=-2.0 * angle, wires=[w0, w1])
        qml.IsingYY(phi=-2.0 * angle, wires=[w0, w1])

    def _apply_zz_evolution(self, coef: float, w0: int, w1: int) -> None:
        # Implements exp(i * coef * Z_i Z_j)
        qml.IsingZZ(phi=-2.0 * coef, wires=[w0, w1])

    def _apply_dah_pair(self, zeta: float, p: int, q: int) -> None:
        # Symmetric Trotter for exp(i*zeta * (Z_iα+Z_iβ+Z_jα+Z_jβ) * ((XX+YY)_α + (XX+YY)_β))
        i_a, i_b = self.alpha_wires[p], self.beta_wires[p]
        j_a, j_b = self.alpha_wires[q], self.beta_wires[q]
        S = self.dah_trotter_steps
        if S <= 0:
            return
        half_z_angle = -zeta / S  # RZ(phi) with phi = -a/S realizes exp(i*a/(2S) Z) on both sides together
        xy_angle = zeta / S
        for _ in range(S):
            # Half Z-sum
            qml.RZ(phi=half_z_angle, wires=i_a)
            qml.RZ(phi=half_z_angle, wires=i_b)
            qml.RZ(phi=half_z_angle, wires=j_a)
            qml.RZ(phi=half_z_angle, wires=j_b)
            # XY on alpha and beta
            self._apply_xy_evolution(angle=xy_angle, w0=i_a, w1=j_a)
            self._apply_xy_evolution(angle=xy_angle, w0=i_b, w1=j_b)
            # Half Z-sum
            qml.RZ(phi=half_z_angle, wires=i_a)
            qml.RZ(phi=half_z_angle, wires=i_b)
            qml.RZ(phi=half_z_angle, wires=j_a)
            qml.RZ(phi=half_z_angle, wires=j_b)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRXJ‑DAH‑AGP (v2.0) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
                Order per layer:
                    [theta_xy (D), gamma_zz (1), zeta_dah (D), kappa_pair (D), mu_spin_diff (D), eta_onsite (1)]
        """
        # Prepare HF reference
        hf = self._hf_bitstring()
        if len(hf) > 0:
            qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # Layers
        for ell in range(self.n_layers):
            sl = self._idx_slices(ell)
            theta_xy = params[sl["theta_xy"]]
            gamma_zz = params[sl["gamma_zz"]][0]
            zeta_dah = params[sl["zeta_dah"]]
            kappa_pair = params[sl["kappa_pair"]]
            mu_spin_diff = params[sl["mu_spin_diff"]]
            eta_onsite = params[sl["eta_onsite"]][0]

            # 1) XY block on bin-colored nearest-neighbor spatial pairs (within each spin)
            for d, edges in self.bin_pairs.items():
                th = theta_xy[d] if d < len(theta_xy) else 0.0
                if th == 0.0:
                    continue
                for (p, q) in edges:
                    self._apply_xy_evolution(angle=th, w0=self.alpha_wires[p], w1=self.alpha_wires[q])
                    self._apply_xy_evolution(angle=th, w0=self.beta_wires[p], w1=self.beta_wires[q])

            # 2) ZZ block up to given spatial distance: (Z_pα+Z_pβ)(Z_qα+Z_qβ)
            if gamma_zz != 0.0:
                for (p, q) in self.zz_pairs:
                    pa, pb = self.alpha_wires[p], self.beta_wires[p]
                    qa, qb = self.alpha_wires[q], self.beta_wires[q]
                    self._apply_zz_evolution(coef=gamma_zz, w0=pa, w1=qa)
                    self._apply_zz_evolution(coef=gamma_zz, w0=pa, w1=qb)
                    self._apply_zz_evolution(coef=gamma_zz, w0=pb, w1=qa)
                    self._apply_zz_evolution(coef=gamma_zz, w0=pb, w1=qb)

            # 3) DAH block on bin-colored nearest neighbors (symmetric Trotter)
            for d, edges in self.bin_pairs.items():
                zeta = zeta_dah[d] if d < len(zeta_dah) else 0.0
                if zeta == 0.0:
                    continue
                for (p, q) in edges:
                    self._apply_dah_pair(zeta=zeta, p=p, q=q)

            # 4) Pair-hopping-inspired simultaneous XY on alpha/beta (same edges as bins)
            for d, edges in self.bin_pairs.items():
                kap = kappa_pair[d] if d < len(kappa_pair) else 0.0
                if kap == 0.0:
                    continue
                for (p, q) in edges:
                    self._apply_xy_evolution(angle=kap, w0=self.alpha_wires[p], w1=self.alpha_wires[q])
                    self._apply_xy_evolution(angle=kap, w0=self.beta_wires[p], w1=self.beta_wires[q])

            # 5) Spin-difference ZZ on bin edges: (Z_pα - Z_pβ)(Z_qα - Z_qβ)
            for d, edges in self.bin_pairs.items():
                mu = mu_spin_diff[d] if d < len(mu_spin_diff) else 0.0
                if mu == 0.0:
                    continue
                for (p, q) in edges:
                    pa, pb = self.alpha_wires[p], self.beta_wires[p]
                    qa, qb = self.alpha_wires[q], self.beta_wires[q]
                    # + terms
                    self._apply_zz_evolution(coef=mu, w0=pa, w1=qa)
                    self._apply_zz_evolution(coef=mu, w0=pb, w1=qb)
                    # - terms
                    self._apply_zz_evolution(coef=-mu, w0=pa, w1=qb)
                    self._apply_zz_evolution(coef=-mu, w0=pb, w1=qa)

            # 6) On-site alpha-beta ZZ across all spatial orbitals: Z_{pα} Z_{pβ}
            if eta_onsite != 0.0:
                for p in range(self.n_spatial_orbitals):
                    self._apply_zz_evolution(coef=eta_onsite, w0=self.alpha_wires[p], w1=self.beta_wires[p])
