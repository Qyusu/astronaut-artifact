from typing import Optional, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2UG1JLRResGEMSparseSSAnsatz(BaseVQEAnsatz):
    """S2-UG1-J + LR-ResGEM + Sparse S·S Upgrades (parameter-sharing, size-independent)

    This ansatz shares parameters across symmetry-equivalent couplings so that the total
    number of trainable parameters is independent of the number of qubits. It prepares an HF
    reference, applies a small seeded occupied->virtual excitation, spin-separated Givens chains,
    Jastrow (ZZ) phases, residual GEM-style mirrored exchanges, and sparse Heisenberg (S·S) upgrades
    on a small set of spatial-orbital pairs.

    Hyperparameters (all have defaults):
        layers (int): number of repeating ResGEM layers (>=1). Default: 3.
        k_ref (int): number of occupied-virtual seed pairs. Default: 1.
        ss_k (int): number of spatial-orbital pairs upgraded by S·S. Default: 1.
        s_theta (Optional[List[float]]): layer scalars for exchange angles. Default: [1.0, 0.7, 0.5].
        rho (Optional[List[float]]): layer residual factors. Default: [0.25, 0.20, 0.10].
        s_lambda_mag (Optional[List[float]]): layer scalars for on-CAS mag-coupled Jastrow. Default: [1,1,1].
        s_lambda_dist (Optional[List[float]]): layer scalars for distance-grouped Jastrow. Default: [0.5,0.5,0.5].
        ss_pairs (Optional[List[Tuple[int,int]]]): explicit spatial orbital pairs for S·S. Default: auto NN.
        ancilla_mode (bool): placeholder for ancilla-assisted variants (not used in this implementation). Default: False.

    Trainable parameters (independent of system size):
        - seed_theta[0..k_ref-1]
        - seed_phi[0..k_ref-1]
        - theta_chain (UG chain within spin)
        - theta_bridge (longer-range exchange booster)
        - theta_nn_base (nearest-neighbor exchange, repeated per layer with s_theta)
        - theta_far_base (far-distance exchange, repeated per layer with s_theta)
        - lambda_nn_base (NN Jastrow ZZ)
        - lambda_far_base (far Jastrow ZZ)
        - alpha_ss_base (S·S Heisenberg upgrade strength, scaled per layer)

    Total n_params = 2*k_ref + 7 (independent of qubit count).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        *,
        layers: int = 3,
        k_ref: int = 1,
        ss_k: int = 1,
        s_theta: Optional[List[float]] = None,
        rho: Optional[List[float]] = None,
        s_lambda_mag: Optional[List[float]] = None,
        s_lambda_dist: Optional[List[float]] = None,
        ss_pairs: Optional[List[Tuple[int, int]]] = None,
        ancilla_mode: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Layer-wise scalars with defaults and safe trimming/padding
        L = max(1, int(layers))
        if s_theta is None:
            s_theta = [1.0, 0.7, 0.5]
        if rho is None:
            rho = [0.25, 0.20, 0.10]
        if s_lambda_mag is None:
            s_lambda_mag = [1.0] * 3
        if s_lambda_dist is None:
            s_lambda_dist = [0.5] * 3
        # trim or extend to L
        def fit_list(lst: List[float], L: int, pad: float) -> List[float]:
            if len(lst) >= L:
                return lst[:L]
            return lst + [pad] * (L - len(lst))

        self.layers = L
        self.s_theta = fit_list(s_theta, L, s_theta[-1])
        self.rho = fit_list(rho, L, rho[-1])
        self.s_lambda_mag = fit_list(s_lambda_mag, L, s_lambda_mag[-1])
        self.s_lambda_dist = fit_list(s_lambda_dist, L, s_lambda_dist[-1])

        # Occupation and spatial structure (spin-interleaved wires: p↑=2p, p↓=2p+1)
        so = self.hamiltonian.get_active_spin_orbitals()
        if so is None or so <= 0:
            so = self.n_qubits
        self.n_spin_orb = min(self.n_qubits, so)
        self.n_spatial = max(1, self.n_spin_orb // 2)

        ae = self.hamiltonian.get_active_electrons()
        if ae is None or ae <= 0:
            ae = self.hamiltonian.get_electrons()
        self.n_elec = int(ae) if ae is not None else min(self.n_spin_orb, 2)
        self.n_elec = max(0, min(self.n_elec, self.n_spin_orb))

        # Precompute spatial neighbor sets
        self.nn_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.n_spatial - 1)]
        self.nnn_pairs: List[Tuple[int, int]] = [(p, p + 2) for p in range(self.n_spatial - 2)]
        self.far_pairs: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            for q in range(p + 3, self.n_spatial):
                self.far_pairs.append((p, q))

        # Seed and S·S configuration
        self.k_ref = max(0, int(k_ref))
        self.ss_k = max(0, int(ss_k))
        if ss_pairs is not None and len(ss_pairs) > 0:
            cand = [(int(p), int(q)) for (p, q) in ss_pairs if 0 <= p < q < self.n_spatial]
        else:
            # default: take closest available spatial neighbors
            cand = list(self.nn_pairs)
            if len(cand) < self.ss_k:
                cand = cand + list(self.nnn_pairs)
            if len(cand) < self.ss_k:
                cand = cand + list(self.far_pairs)
        self.ss_pairs = cand[: self.ss_k]

        # Fixed parameter count (independent of qubits)
        #  seed_theta[k_ref] + seed_phi[k_ref] + 7 globals
        self.n_params = 2 * self.k_ref + 7

        # Ancilla mode placeholder (not used directly in this implementation)
        self.ancilla_mode = bool(ancilla_mode)

    # ---------------------------- helper utilities ----------------------------
    def _wire_up(self, p: int, spin: int) -> Optional[int]:
        # spin: 0 for alpha/up, 1 for beta/down
        w = 2 * p + spin
        return w if 0 <= w < self.n_spin_orb else None

    def _apply_exchange_on_spatial_pair(self, p: int, q: int, phi: float) -> None:
        # Apply exchange (XX+YY) via SingleExcitation on both spins, if wires exist
        pu = self._wire_up(p, 0)
        qu = self._wire_up(q, 0)
        pd = self._wire_up(p, 1)
        qd = self._wire_up(q, 1)
        if pu is not None and qu is not None:
            qml.SingleExcitation(phi=phi, wires=[pu, qu])
        if pd is not None and qd is not None:
            qml.SingleExcitation(phi=phi, wires=[pd, qd])

    def _apply_jastrow_on_spatial_pair(self, p: int, q: int, lam: float) -> None:
        # Jastrow-like ZZ on same-spin pairs between spatial orbitals p and q
        pu = self._wire_up(p, 0)
        qu = self._wire_up(q, 0)
        pd = self._wire_up(p, 1)
        qd = self._wire_up(q, 1)
        if pu is not None and qu is not None:
            qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pu, qu])
        if pd is not None and qd is not None:
            qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pd, qd])

    def _apply_ss_exact_on_spatial_pair(self, p: int, q: int, alpha: float) -> None:
        # Effective Heisenberg upgrades per spin channel: exp(-i (alpha/4) (XX+YY+ZZ))
        # Using commuting factorization into PauliRot on XX, YY, ZZ
        scale = alpha / 4.0
        pu = self._wire_up(p, 0)
        qu = self._wire_up(q, 0)
        pd = self._wire_up(p, 1)
        qd = self._wire_up(q, 1)
        if pu is not None and qu is not None:
            qml.PauliRot(theta=scale, pauli_word="XX", wires=[pu, qu])
            qml.PauliRot(theta=scale, pauli_word="YY", wires=[pu, qu])
            qml.PauliRot(theta=scale, pauli_word="ZZ", wires=[pu, qu])
        if pd is not None and qd is not None:
            qml.PauliRot(theta=scale, pauli_word="XX", wires=[pd, qd])
            qml.PauliRot(theta=scale, pauli_word="YY", wires=[pd, qd])
            qml.PauliRot(theta=scale, pauli_word="ZZ", wires=[pd, qd])

    def _prepare_hf_reference(self) -> None:
        # Fill lowest-energy spin orbitals |1> according to electron count
        for w in range(min(self.n_elec, self.n_spin_orb)):
            qml.PauliX(wires=w)

    # ---------------------------- main circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the parameter-sharing S2-UG1-J + LR-ResGEM + Sparse S·S ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
                Access by index; do not reassign or modify 'params'.
        """
        # 0) Hartree–Fock reference
        self._prepare_hf_reference()

        # Unpack parameters (fixed-size layout)
        idx = 0
        seed_theta = [params[idx + k] for k in range(self.k_ref)]
        idx += self.k_ref
        seed_phi = [params[idx + k] for k in range(self.k_ref)]
        idx += self.k_ref
        theta_chain = params[idx]; idx += 1
        theta_bridge = params[idx]; idx += 1
        theta_nn_base = params[idx]; idx += 1
        theta_far_base = params[idx]; idx += 1
        lambda_nn_base = params[idx]; idx += 1
        lambda_far_base = params[idx]; idx += 1
        alpha_ss_base = params[idx]; idx += 1
        # idx should equal self.n_params now

        # 1) Seeded occupied->virtual excitations and on-site pair ZZ (spin-adapted)
        nocc_sp = min(self.n_spatial, max(0, self.n_elec // 2))
        for k in range(self.k_ref):
            if nocc_sp <= 0 or self.n_spatial - nocc_sp <= 0:
                break
            i = min(k, max(0, nocc_sp - 1))
            a = nocc_sp + k
            if a >= self.n_spatial:
                a = self.n_spatial - 1
                if a == i:
                    continue
            # Single-excitation seeds per spin
            self._apply_exchange_on_spatial_pair(i, a, seed_theta[k])
            # On-site pair correlations (ZZ within spatial orbital)
            iu = self._wire_up(i, 0); idn = self._wire_up(i, 1)
            au = self._wire_up(a, 0); adn = self._wire_up(a, 1)
            if iu is not None and idn is not None:
                qml.PauliRot(theta=seed_phi[k], pauli_word="ZZ", wires=[iu, idn])
            if au is not None and adn is not None:
                qml.PauliRot(theta=seed_phi[k], pauli_word="ZZ", wires=[au, adn])

        # 2) U_G^up U_G^down chains (spin-separated Givens) with shared angle
        for (p, q) in self.nn_pairs:  # nearest-neighbor within each spin chain
            self._apply_exchange_on_spatial_pair(p, q, theta_chain)
        for (p, q) in self.nnn_pairs:  # light bridge to next-nearest
            self._apply_exchange_on_spatial_pair(p, q, theta_bridge)

        # 3) Jastrow (ZZ) phases shared across distances
        for (p, q) in self.nn_pairs:
            self._apply_jastrow_on_spatial_pair(p, q, lambda_nn_base)
        # Far-distance pooled
        for (p, q) in self.far_pairs:
            self._apply_jastrow_on_spatial_pair(p, q, lambda_far_base)

        # 4) Repeating LR-ResGEM layers with sparse S·S upgrades
        for ell in range(self.layers):
            st = float(self.s_theta[ell])
            rfac = float(self.rho[ell])
            slam_mag = float(self.s_lambda_mag[ell])
            slam_dist = float(self.s_lambda_dist[ell])

            ang_nn = 0.25 * st * theta_nn_base  # softer within layer
            ang_far = 0.25 * st * theta_far_base

            # 4a) forward exchange
            for (p, q) in self.nn_pairs:
                self._apply_exchange_on_spatial_pair(p, q, ang_nn)
            for (p, q) in self.far_pairs:
                self._apply_exchange_on_spatial_pair(p, q, ang_far)

            # 4b) sparse S·S upgrades
            if self.ss_pairs:
                alpha_l = st * alpha_ss_base
                for (p, q) in self.ss_pairs:
                    self._apply_ss_exact_on_spatial_pair(p, q, alpha_l)

            # 4c) Jastrow refresh (mag/near vs distance pooled)
            for (p, q) in self.nn_pairs:
                self._apply_jastrow_on_spatial_pair(p, q, slam_mag * lambda_nn_base)
            for (p, q) in self.far_pairs:
                self._apply_jastrow_on_spatial_pair(p, q, slam_dist * lambda_far_base)

            # 4d) residual back-rotation (stabilizes trainability)
            for (p, q) in self.nn_pairs:
                self._apply_exchange_on_spatial_pair(p, q, rfac * ang_nn)

        # No measurements here; expectation values handled externally.
        return None
