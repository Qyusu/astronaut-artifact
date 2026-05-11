from typing import Dict, List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings originating from upstream libs
warnings.filterwarnings(
    "ignore",
    message=".*__array_wrap__ must accept context and return_scalar.*",
    category=DeprecationWarning,
)


class OV2LSpinCoupledHeisPairHopMinResV2(BaseVQEAnsatz):
    """OV-2L-SpinCoupledHeis+PairHop-MinRes-v2 ansatz (number-independent parameters).

    This ansatz uses distance-binned, shared parameters so that the parameter count is
    independent of the system size. It preserves total particle number and S_z by construction
    using number-conserving XY couplings applied separately to alpha/beta spin wires and
    diagonal Z-phase imbalances. An optional Heisenberg-like spin-coupling fallback can be
    enabled for additional expressivity.

    Hyperparameters default to conservative values intended to yield robust accuracy across
    small molecules while keeping measurement and gate budgets practical.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        distances: Optional[Sequence[int]] = None,
        include_second_layer: bool = True,
        include_pair_hopping: bool = True,
        include_tau_layer: bool = True,
        enable_spin_coupling: bool = False,
        spin_coupling_distances: Optional[Sequence[int]] = None,
        distance_weighting: bool = True,
        # angle scaling factors (do not change the params array; only rescale usage)
        scale_alpha1: float = 1.0,
        scale_beta1: float = 1.0,
        scale_kappa: float = 1.0,
        scale_alpha2: float = 1.0,
        scale_beta2: float = 1.0,
        scale_tau: float = 1.0,
        scale_tauS: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core register info
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs: int = self.n_qubits
        self.n_spatial_orbs: int = max(1, self.n_spin_orbs // 2)

        # Distances to use (filter by feasibility for given M)
        default_distances = (1, 2, 4)
        if distances is None:
            distances = default_distances
        dset = tuple(sorted({int(d) for d in distances if 1 <= int(d) <= max(1, self.n_spatial_orbs - 1)}))
        if len(dset) == 0 and self.n_spatial_orbs > 1:
            dset = (1,)
        self.distances: Tuple[int, ...] = dset

        self.include_second_layer = bool(include_second_layer)
        self.include_pair_hopping = bool(include_pair_hopping)
        self.include_tau_layer = bool(include_tau_layer)
        self.enable_spin_coupling = bool(enable_spin_coupling)
        if spin_coupling_distances is None:
            scd = self.distances
        else:
            scd = tuple(
                sorted(
                    {
                        int(d)
                        for d in spin_coupling_distances
                        if 1 <= int(d) <= max(1, self.n_spatial_orbs - 1)
                    }
                )
            )
            if len(scd) == 0 and self.n_spatial_orbs > 1:
                scd = (1,)
        self.spin_coupling_distances: Tuple[int, ...] = scd
        self.distance_weighting = bool(distance_weighting)

        # Scale factors for internal use (do not alter 'params')
        self.scale_alpha1 = float(scale_alpha1)
        self.scale_beta1 = float(scale_beta1)
        self.scale_kappa = float(scale_kappa)
        self.scale_alpha2 = float(scale_alpha2)
        self.scale_beta2 = float(scale_beta2)
        self.scale_tau = float(scale_tau)
        self.scale_tauS = float(scale_tauS)

        # Build parameter layout (shared per distance bin). Keep count independent of n_qubits.
        # Order: [alpha1[d] for d] + [beta1[d] for d] + [kappa[d] for d] +
        #        [alpha2[d] for d] + [beta2[d] for d] + [tau[d] for d] + [tauS[d] for d]
        offsets: Dict[str, Dict[int, int]] = {
            "alpha1": {},
            "beta1": {},
            "kappa": {},
            "alpha2": {},
            "beta2": {},
            "tau": {},
            "tauS": {},
        }
        cursor = 0
        # Layer-1 shared parameters
        for d in self.distances:
            offsets["alpha1"][d] = cursor
            cursor += 1
        for d in self.distances:
            offsets["beta1"][d] = cursor
            cursor += 1
        # Pair-hopping
        if self.include_pair_hopping:
            for d in self.distances:
                offsets["kappa"][d] = cursor
                cursor += 1
        # Layer-2 shared parameters
        if self.include_second_layer:
            for d in self.distances:
                offsets["alpha2"][d] = cursor
                cursor += 1
            for d in self.distances:
                offsets["beta2"][d] = cursor
                cursor += 1
        # Tau-layer
        if self.include_tau_layer:
            for d in self.distances:
                offsets["tau"][d] = cursor
                cursor += 1
        # Optional spin-coupling
        if self.enable_spin_coupling:
            for d in self.spin_coupling_distances:
                offsets["tauS"][d] = cursor
                cursor += 1

        self._offsets: Dict[str, Dict[int, int]] = offsets
        self.n_params: int = max(0, cursor)

    # ---------- internal helpers ----------
    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _distance_weight(self, d: int) -> float:
        if not self.distance_weighting:
            return 1.0
        return 1.0 / float(max(1, d))

    def _apply_hf_state(self) -> None:
        """Prepare a closed-shell Hartree–Fock-like computational basis state.

        Strategy: occupy the first 'nelec' spin orbitals under an interleaved JW ordering
        (alpha=even, beta=odd). If active-electron info is available, prefer it.
        """
        nelec_active = self.hamiltonian.get_active_electrons()
        nelec_total = self.hamiltonian.get_electrons()
        nelec = int(nelec_active) if int(nelec_active) > 0 else int(nelec_total)
        nelec = max(0, min(nelec, self.n_spin_orbs))
        for w in range(nelec):
            qml.PauliX(wires=w)

    def _apply_number_diff_phase(self, beta_angle: float, p: int, q: int, weight: float) -> None:
        """Implements exp(-i beta (N_p - N_q)/2) via single-qubit RZ rotations.

        Mapping: N_p - N_q = (-Zpα - Zpβ + Zqα + Zqβ)/2.
        RZ(θ) = exp(-i θ Z/2). We need coefficients: p wires θ = -beta/2; q wires θ = +beta/2.
        A distance weight can be applied.
        """
        theta_p = -0.5 * beta_angle * weight
        theta_q = +0.5 * beta_angle * weight
        qa = self._alpha_wire(p)
        qb = self._beta_wire(p)
        ra = self._alpha_wire(q)
        rb = self._beta_wire(q)
        qml.RZ(phi=theta_p, wires=qa)
        qml.RZ(phi=theta_p, wires=qb)
        qml.RZ(phi=theta_q, wires=ra)
        qml.RZ(phi=theta_q, wires=rb)

    def _apply_pair_xy(self, phi: float, p: int, q: int, weight: float) -> None:
        """Number-conserving XY exchange applied to alpha and beta channels separately.
        Uses qml.IsingXY which implements exp(i phi/4 (XX+YY)). The same phi is used on
        both spin channels; a distance-based weight can be applied to damp long-range terms.
        """
        qa = self._alpha_wire(p)
        ra = self._alpha_wire(q)
        qb = self._beta_wire(p)
        rb = self._beta_wire(q)
        eff = phi * weight
        qml.IsingXY(phi=eff, wires=(qa, ra))
        qml.IsingXY(phi=eff, wires=(qb, rb))

    def _apply_heisenberg(self, theta: float, w1: int, w2: int, weight: float) -> None:
        """Heisenberg coupling exp(-i theta/4 (XX+YY+ZZ)) between two wires.
        Implemented as commuting products with phi = theta/2 for each Ising term.
        """
        phi = 0.5 * theta * weight
        qml.IsingXX(phi=phi, wires=(w1, w2))
        qml.IsingYY(phi=phi, wires=(w1, w2))
        qml.IsingZZ(phi=phi, wires=(w1, w2))

    def _pairs_for_distance(self, d: int) -> List[Tuple[int, int]]:
        M = self.n_spatial_orbs
        pairs: List[Tuple[int, int]] = []
        for p in range(0, max(0, M - d)):
            q = p + d
            pairs.append((p, q))
        return pairs

    def _layer_ov(self, alpha_angle: float, beta_angle: float, d: int) -> None:
        weight = self._distance_weight(d)
        # Split form: e^{-i alpha/2 P} e^{-i beta (N_p-N_q)/2} e^{-i alpha/2 P}
        for (p, q) in self._pairs_for_distance(d):
            self._apply_pair_xy(phi=0.5 * alpha_angle, p=p, q=q, weight=weight)
            self._apply_number_diff_phase(beta_angle=beta_angle, p=p, q=q, weight=weight)
            self._apply_pair_xy(phi=0.5 * alpha_angle, p=p, q=q, weight=weight)

    def _layer_kappa(self, kappa_angle: float, d: int) -> None:
        weight = self._distance_weight(d)
        for (p, q) in self._pairs_for_distance(d):
            self._apply_pair_xy(phi=kappa_angle, p=p, q=q, weight=weight)

    def _layer_tau(self, tau_angle: float, d: int) -> None:
        weight = self._distance_weight(d)
        for (p, q) in self._pairs_for_distance(d):
            self._apply_pair_xy(phi=tau_angle, p=p, q=q, weight=weight)

    def _layer_spin_coupling(self, thetaS: float, d: int) -> None:
        weight = self._distance_weight(d)
        for (p, q) in self._pairs_for_distance(d):
            # Apply Heisenberg on alpha pair and beta pair
            qa = self._alpha_wire(p)
            ra = self._alpha_wire(q)
            qb = self._beta_wire(p)
            rb = self._beta_wire(q)
            self._apply_heisenberg(theta=thetaS, w1=qa, w2=ra, weight=weight)
            self._apply_heisenberg(theta=thetaS, w1=qb, w2=rb, weight=weight)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-2L-SpinCoupledHeis+PairHop-MinRes-v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of length n_params.
                The layout is constructed in __init__ and stored in self._offsets.
                Do not modify 'params' inside this method.
        """
        # Prepare HF reference state
        self._apply_hf_state()

        # Early exit for trivial systems
        if self.n_spatial_orbs < 2 or self.n_params == 0:
            return

        off = self._offsets

        # Layer 1 (overlap-like) shared per distance
        for d in self.distances:
            a1_idx = off["alpha1"][d]
            b1_idx = off["beta1"][d]
            a1 = params[a1_idx] * self.scale_alpha1
            b1 = params[b1_idx] * self.scale_beta1
            self._layer_ov(alpha_angle=a1, beta_angle=b1, d=d)

        # Pair-hopping (shared per distance)
        if self.include_pair_hopping:
            for d in self.distances:
                k_idx = off["kappa"][d]
                kappa = params[k_idx] * self.scale_kappa
                self._layer_kappa(kappa_angle=kappa, d=d)

        # Layer 2 (shared per distance)
        if self.include_second_layer:
            for d in self.distances:
                a2_idx = off["alpha2"][d]
                b2_idx = off["beta2"][d]
                a2 = params[a2_idx] * self.scale_alpha2
                b2 = params[b2_idx] * self.scale_beta2
                self._layer_ov(alpha_angle=a2, beta_angle=b2, d=d)

        # Tau layer (Hermitian pair term via XY again; shared per distance)
        if self.include_tau_layer:
            for d in self.distances:
                t_idx = off["tau"][d]
                tau = params[t_idx] * self.scale_tau
                self._layer_tau(tau_angle=tau, d=d)

        # Optional spin-coupling fallback (Heisenberg-like), shared per distance
        if self.enable_spin_coupling:
            for d in self.spin_coupling_distances:
                s_idx = off["tauS"][d]
                thetaS = params[s_idx] * self.scale_tauS
                self._layer_spin_coupling(thetaS=thetaS, d=d)
