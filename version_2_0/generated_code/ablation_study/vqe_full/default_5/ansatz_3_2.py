from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SNLRXJDAHAGPAnsatz(BaseVQEAnsatz):
    """Swap-Network Compiled LRXJ with DAH and Pair-Logical AGP (SN-LRXJ-DAH-AGP).

    Layered swap-network ansatz that:
      - prepares HF reference,
      - executes a Fermionic swap network over spatial orbitals (pair-logical routing),
      - applies per-pair generators: same-spin XY, ZZ/Jastrow, density-assisted hopping (DAH),
        pair-hopping (AGP-like via DoubleExcitation), spin-difference ZZ, and onsite ZZ.

    Effective per-pair angles use a smooth hierarchical kernel basis over spatial distance.

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (sizes via allowed getters)
        n_layers (int, optional): number of layers. Default: 2
        use_fermionic_swaps (bool, optional): use FermionicSWAP(pi) instead of SWAP. Default: True
        trotter_steps_dah (int, optional): symmetric Trotter substeps for DAH. Default: 2
        include_zz (bool, optional): include (Z_a+Z_b)(Z_c+Z_d) couplings. Default: True
        include_spin_diff (bool, optional): include (Z_a-Z_b)(Z_c-Z_d). Default: True
        include_onsite (bool, optional): include onsite Z_{pα}Z_{pβ}. Default: True
        kernel_scales (Optional[List[float]], optional): Gaussian kernel length-scales over |p-q|.
            Default: [1.0, 2.0, 4.0]. Global kernel (constant) is always added automatically.
        routing_shift (bool, optional): odd-layer pairing shift in swap network. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        use_fermionic_swaps: bool = True,
        trotter_steps_dah: int = 2,
        include_zz: bool = True,
        include_spin_diff: bool = True,
        include_onsite: bool = True,
        kernel_scales: Optional[List[float]] = None,
        routing_shift: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spatial: int = self.n_qubits // 2

        # spin-mapped wires: p_alpha=2*p, p_beta=2*p+1
        self.alpha_wires: List[int] = [2 * p for p in range(self.n_spatial)]
        self.beta_wires: List[int] = [2 * p + 1 for p in range(self.n_spatial)]

        # electrons (prefer active if available)
        get_ae = getattr(self.hamiltonian, "get_active_electrons", None)
        self.n_electrons: int = int(get_ae()) if callable(get_ae) else int(self.hamiltonian.get_electrons())

        # hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.use_fermionic_swaps: bool = bool(use_fermionic_swaps)
        self.trotter_steps_dah: int = max(1, int(trotter_steps_dah))
        self.include_zz: bool = bool(include_zz)
        self.include_spin_diff: bool = bool(include_spin_diff)
        self.include_onsite: bool = bool(include_onsite)
        self.routing_shift: bool = bool(routing_shift)

        # hierarchical kernels (constant + Gaussians over |p-q|)
        if kernel_scales is None or len(kernel_scales) == 0:
            kernel_scales = [1.0, 2.0, 4.0]
        self.kernel_scales: List[float] = list(kernel_scales)
        # number of kernels R = 1 (global) + len(scales)
        self.n_kernels: int = 1 + len(self.kernel_scales)

        # parameter layout per layer: [beta(R), gamma(R), zeta(R), kappa(R), mu(R), eta(1)]
        self.params_per_layer: int = 5 * self.n_kernels + 1
        self.n_params: int = self.n_layers * self.params_per_layer

        # store recommended default initialization (chemistry-informed small angles)
        self.recommended_init = self._build_recommended_init(
            beta=0.12,
            gamma=0.05,
            zeta=0.08,
            kappa=0.07,
            mu=0.03,
            eta=0.04,
        )

    def _hf_bitstring(self) -> List[int]:
        occ_spatial = max(0, min(self.n_spatial, self.n_electrons // 2))
        bits = [0] * self.n_qubits
        for p in range(occ_spatial):
            bits[2 * p] = 1
            bits[2 * p + 1] = 1
        return bits

    def _kernel_weights(self, p: int, q: int) -> List[float]:
        d = float(abs(p - q))
        weights = [1.0]
        for sigma in self.kernel_scales:
            if sigma <= 0.0:
                weights.append(0.0)
            else:
                weights.append(qml.numpy.exp(-0.5 * (d / sigma) ** 2))
        return weights

    def _idx_slices(self, layer: int) -> Dict[str, slice]:
        base = layer * self.params_per_layer
        R = self.n_kernels
        return {
            "beta": slice(base + 0, base + R),
            "gamma": slice(base + R, base + 2 * R),
            "zeta": slice(base + 2 * R, base + 3 * R),
            "kappa": slice(base + 3 * R, base + 4 * R),
            "mu": slice(base + 4 * R, base + 5 * R),
            "eta": slice(base + 5 * R, base + 5 * R + 1),
        }

    def _build_recommended_init(
        self, beta: float, gamma: float, zeta: float, kappa: float, mu: float, eta: float
    ):
        import numpy as _np

        R = self.n_kernels
        one_layer = [beta] * R + [gamma] * R + [zeta] * R + [kappa] * R + [mu] * R + [eta]
        return _np.array(one_layer * self.n_layers, dtype=float)

    @staticmethod
    def _apply_xy(angle: float, w0: int, w1: int) -> None:
        # exp(i angle (XX+YY)) via XX, YY with phi=-2*angle
        qml.IsingXX(phi=-2.0 * angle, wires=[w0, w1])
        qml.IsingYY(phi=-2.0 * angle, wires=[w0, w1])

    @staticmethod
    def _apply_zz(angle: float, w0: int, w1: int) -> None:
        # exp(i angle ZZ) via ZZ with phi=-2*angle
        qml.IsingZZ(phi=-2.0 * angle, wires=[w0, w1])

    def _apply_dah(self, zeta: float, wa: int, wb: int, wa_b: int, wb_b: int) -> None:
        S = self.trotter_steps_dah
        if S <= 0:
            return
        half_z = -zeta / S
        xy = zeta / S
        for _ in range(S):
            qml.RZ(phi=half_z, wires=wa)
            qml.RZ(phi=half_z, wires=wa_b)
            qml.RZ(phi=half_z, wires=wb)
            qml.RZ(phi=half_z, wires=wb_b)
            self._apply_xy(angle=xy, w0=wa, w1=wb)
            self._apply_xy(angle=xy, w0=wa_b, w1=wb_b)
            qml.RZ(phi=half_z, wires=wa)
            qml.RZ(phi=half_z, wires=wa_b)
            qml.RZ(phi=half_z, wires=wb)
            qml.RZ(phi=half_z, wires=wb_b)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define SN-LRXJ-DAH-AGP circuit.

        Parameter order per layer:
            [beta(R), gamma(R), zeta(R), kappa(R), mu(R), eta]
        """
        # HF init
        hf = self._hf_bitstring()
        if self.n_qubits > 0:
            qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        if self.n_spatial < 2:
            # only onsite ZZ if requested
            for _ell in range(self.n_layers):
                eta = params[self._idx_slices(_ell)["eta"]][0]
                if self.include_onsite:
                    qml.IsingZZ(phi=-2.0 * eta, wires=[self.alpha_wires[0], self.beta_wires[0]])
            return

        # layer loop
        for ell in range(self.n_layers):
            sl = self._idx_slices(ell)
            beta = params[sl["beta"]]  # (R,)
            gamma = params[sl["gamma"]]
            zeta = params[sl["zeta"]]
            kappa = params[sl["kappa"]]
            mu = params[sl["mu"]]
            eta = params[sl["eta"]][0]

            # current routing order (kept aligned alpha/beta)
            alpha_order = self.alpha_wires.copy()
            beta_order = self.beta_wires.copy()

            rounds = self.n_spatial - 1
            for t in range(rounds):
                start = 0 if (t % 2 == 0 or not self.routing_shift) else 1
                # pair over current order
                for i in range(start, self.n_spatial - 1, 2):
                    wa = alpha_order[i]
                    wb = alpha_order[i + 1]
                    wa_b = beta_order[i]
                    wb_b = beta_order[i + 1]

                    # spatial identities
                    p = wa // 2
                    q = wb // 2
                    if p > q:
                        p, q = q, p

                    # kernel weights for this pair
                    wvec = self._kernel_weights(p, q)

                    # effective angles from kernels
                    warr = qml.math.stack(wvec)
                    theta_xy = qml.math.dot(beta, warr)
                    gamma_zz = qml.math.dot(gamma, warr) if self.include_zz else 0.0
                    zeta_dah = qml.math.dot(zeta, warr)
                    kappa_pair = qml.math.dot(kappa, warr)
                    mu_sd = qml.math.dot(mu, warr) if self.include_spin_diff else 0.0

                    # XY same-spin (alpha, beta)
                    self._apply_xy(angle=theta_xy, w0=wa, w1=wb)
                    self._apply_xy(angle=theta_xy, w0=wa_b, w1=wb_b)

                    # ZZ Jastrow (Z_a+Z_b)(Z_c+Z_d)
                    self._apply_zz(angle=gamma_zz, w0=wa, w1=wb)
                    self._apply_zz(angle=gamma_zz, w0=wa, w1=wb_b)
                    self._apply_zz(angle=gamma_zz, w0=wa_b, w1=wb)
                    self._apply_zz(angle=gamma_zz, w0=wa_b, w1=wb_b)

                    # DAH
                    self._apply_dah(zeta=zeta_dah, wa=wa, wb=wb, wa_b=wa_b, wb_b=wb_b)

                    # Pair-hopping (AGP-like) as DoubleExcitation rotation between |1100> and |0011|
                    qml.DoubleExcitation(phi=2.0 * kappa_pair, wires=[wa, wa_b, wb, wb_b])

                    # Spin-difference ZZ: (Z_a - Z_b)(Z_c - Z_d)
                    self._apply_zz(angle=mu_sd, w0=wa, w1=wb)
                    self._apply_zz(angle=mu_sd, w0=wa_b, w1=wb_b)
                    self._apply_zz(angle=-mu_sd, w0=wa, w1=wb_b)
                    self._apply_zz(angle=-mu_sd, w0=wa_b, w1=wb)

                # apply swaps for this matching (keep alpha/beta aligned)
                for i in range(start, self.n_spatial - 1, 2):
                    wa = alpha_order[i]
                    wb = alpha_order[i + 1]
                    wa_b = beta_order[i]
                    wb_b = beta_order[i + 1]
                    if self.use_fermionic_swaps:
                        qml.FermionicSWAP(phi=float(qml.numpy.pi), wires=[wa, wb])
                        qml.FermionicSWAP(phi=float(qml.numpy.pi), wires=[wa_b, wb_b])
                    else:
                        qml.SWAP(wires=[wa, wb])
                        qml.SWAP(wires=[wa_b, wb_b])
                    # update logical orders
                    alpha_order[i], alpha_order[i + 1] = alpha_order[i + 1], alpha_order[i]
                    beta_order[i], beta_order[i + 1] = beta_order[i + 1], beta_order[i]

            # Onsite ZZ per spatial orbital (order-aligned keeps alpha/beta paired)
            if self.include_onsite:
                for idx in range(self.n_spatial):
                    self._apply_zz(angle=eta, w0=alpha_order[idx], w1=beta_order[idx])
