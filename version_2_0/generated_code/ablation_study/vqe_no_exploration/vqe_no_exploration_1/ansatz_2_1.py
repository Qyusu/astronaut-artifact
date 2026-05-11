from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPQEGJR2ppAnsatz(BaseVQEAnsatz):
    """SPQE-GJ-R2++ ansatz: Proximal SA-FLR2 with PES-Safe Sigmoid Gating

    This ansatz prepares the HF reference and applies a spin-adapted, gated
    pair-exchange (SA-FLR2) block with sigmoid gating and a lightweight
    phase-last Jastrow ZZ ladder. The sigmoid gate uses a temperature ramp
    tau_t to enable smooth pruning externally, while maintaining a fixed
    circuit structure here.

    Hyperparameter defaults follow the SPQE-GJ-R2++ prescriptions for stable,
    high-accuracy starts on statevector backends.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        r_max (Optional[int], default None): max SA-FLR2 rank; if None uses min(6, N_occ)
        beta_B (float, default 0.5): fraction controlling candidate pairs per group B = floor(beta_B * N_occ)
        include_jastrow (bool, default True): include final ZZ ladder and spin-phase
        include_spin_phase (bool, default True): include opposite RZ phase on alpha/beta
        tau0 (float, default 1.0): initial sigmoid temperature
        tau_max (float, default 100.0): maximum sigmoid temperature
        T_ramp (int, default 50): number of iterations to reach tau_max
        schedule (str, default 'exp'): 'exp' or 'linear' for tau ramp
        current_iter (int, default None): current iteration index; if None, set to T_ramp (i.e., tau ~ tau_max)
        epsilon_prune (float, default 1e-3): pruning threshold (used externally; here only for reference)

    Notes:
        - Parameter layout (flat vector params of length n_params):
          [ vartheta_0..vartheta_{r_max-1} | alpha_{(g,pa)} over groups & pairs | gamma ZZ ladder | phi_sigma ]
        - SA-FLR2 angles per pair at iteration t: theta_{g,pa} = sign(alpha) * sigma(tau_t * |alpha|) * vartheta_g
        - Pair selection: occupied-virtual pairs sorted by delta=a-p (nearest-Fermi first),
          interleaved across ranks g, with B = min( B_cap=2*N_occ, floor(beta_B*N_occ), ceil(|pairs|/r_max) ) per group.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        r_max: Optional[int] = None,
        beta_B: float = 0.5,
        include_jastrow: bool = True,
        include_spin_phase: bool = True,
        tau0: float = 1.0,
        tau_max: float = 100.0,
        T_ramp: int = 50,
        schedule: str = "exp",
        current_iter: Optional[int] = None,
        epsilon_prune: float = 1e-3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes from allowed accessors only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        active_so: int = self.hamiltonian.get_active_spin_orbitals()
        if active_so <= 0:
            active_so = self.hamiltonian.get_spin_orbitals()
        if active_so <= 0:
            active_so = self.n_qubits

        electrons: int = self.hamiltonian.get_active_electrons()
        if electrons <= 0:
            electrons = self.hamiltonian.get_electrons()

        # Spatial orbital count and closed-shell occ estimate
        self.n_alpha: int = self.n_qubits // 2
        self.n_beta: int = self.n_qubits - self.n_alpha
        n_spatial: int = self.n_alpha  # assume alpha-block then beta-block ordering
        N_occ: int = max(0, min(n_spatial, electrons // 2))
        N_virt: int = max(0, n_spatial - N_occ)

        # Hyperparameters
        self.beta_B: float = float(beta_B)
        self.include_jastrow: bool = bool(include_jastrow)
        self.include_spin_phase: bool = bool(include_spin_phase)
        self.tau0: float = float(tau0)
        self.tau_max: float = float(tau_max)
        self.T_ramp: int = int(T_ramp) if T_ramp > 0 else 1
        self.schedule: str = schedule if schedule in ("exp", "linear") else "exp"
        self.current_iter: int = int(current_iter) if current_iter is not None else self.T_ramp
        self.epsilon_prune: float = float(epsilon_prune)

        # Rank and per-rank candidate count
        if r_max is None:
            self.r_max: int = max(0, min(6, N_occ))
        else:
            self.r_max = max(0, min(int(r_max), N_occ))

        # Build occupied-virtual pair list and per-rank assignment
        # Pairs sorted by near-Fermi distance delta = a - p (smallest first)
        pairs: List[Tuple[int, int]] = []
        if N_occ > 0 and N_virt > 0:
            occ = list(range(N_occ))
            virt = list(range(N_occ, n_spatial))
            scored = [(p, a, a - p) for p in occ for a in virt]
            scored.sort(key=lambda x: x[2])
            pairs = [(p, a) for (p, a, _) in scored]

        # Determine B per rank (capped by available pairs per rank)
        B_cap: int = 2 * N_occ
        B_base: int = max(0, min(B_cap, int(self.beta_B * N_occ)))
        # Avoid zero if there are pairs
        if len(pairs) > 0 and B_base == 0:
            B_base = 1

        self.group_pairs: List[List[Tuple[int, int]]] = []
        if self.r_max > 0 and len(pairs) > 0:
            # Max feasible pairs per group ceiling
            per_group_ceiling = (len(pairs) + self.r_max - 1) // self.r_max
            B = max(0, min(B_base, per_group_ceiling))
            for g in range(self.r_max):
                g_list = pairs[g::self.r_max][:B]
                self.group_pairs.append(g_list)
        else:
            self.group_pairs = []
            self.r_max = 0

        # Parameter counts
        self.n_vartheta: int = self.r_max
        self.n_alpha_params: int = sum(len(gps) for gps in self.group_pairs)
        self.n_jastrow_gamma: int = (self.n_qubits - 1) if self.include_jastrow and self.n_qubits >= 2 else 0
        self.n_phi_sigma: int = 1 if (self.include_jastrow and self.include_spin_phase) else 0

        # Total parameters
        self.n_params: int = self.n_vartheta + self.n_alpha_params + self.n_jastrow_gamma + self.n_phi_sigma

        # Precompute convenient offsets
        off = 0
        self.slice_vartheta: slice = slice(off, off + self.n_vartheta)
        off += self.n_vartheta
        self.slice_alpha: slice = slice(off, off + self.n_alpha_params)
        off += self.n_alpha_params
        self.slice_gamma: slice = slice(off, off + self.n_jastrow_gamma)
        off += self.n_jastrow_gamma
        self.slice_phi: slice = slice(off, off + self.n_phi_sigma)

        # Cache for HF state info
        self._electrons: int = electrons
        self._n_qubits_state: int = self.n_qubits

    def _tau(self) -> float:
        # Sigmoid temperature schedule
        t = max(0, self.current_iter)
        x = min(1.0, float(t) / float(self.T_ramp))
        if self.schedule == "exp":
            return float(self.tau0) * (float(self.tau_max) / float(self.tau0)) ** x
        # linear
        return float(self.tau0) + (float(self.tau_max) - float(self.tau0)) * x

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPQE-GJ-R2++ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
                Layout:
                    - vartheta_g (r_max)
                    - alpha_{g,pa} over groups in order of self.group_pairs
                    - gamma (n_qubits-1) ZZ ladder (if enabled)
                    - phi_sigma (1) opposite spin-phase (if enabled)
        """
        # Prepare HF reference state
        # qml.qchem.hf_state is unavailable in this version; construct bitstring directly
        hf = qml.numpy.zeros(self._n_qubits_state, dtype=int)
        if self._electrons > 0:
            hf[: min(self._electrons, self._n_qubits_state)] = 1
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Extract parameter segments
        idx = 0
        varthetas = params[self.slice_vartheta] if self.n_vartheta > 0 else qml.numpy.array([])
        idx = self.slice_alpha.start

        # Sigmoid temperature
        tau_t = self._tau()

        # Apply SA-FLR2 gated pair-exchange per rank and pair (alpha and beta spins)
        alpha_ptr = 0
        beta_offset = self.n_alpha  # assume alpha block [0..n_alpha-1], beta block [n_alpha..n_qubits-1]

        for g, g_pairs in enumerate(self.group_pairs):
            theta_g = 0.0
            if self.n_vartheta > 0:
                theta_g = varthetas[g]
            for (p, a) in g_pairs:
                # Read alpha parameter
                alpha_val = params[self.slice_alpha.start + alpha_ptr]
                alpha_ptr += 1
                # Gated effective angle
                s = qml.numpy.sign(alpha_val)
                m = qml.numpy.abs(alpha_val)
                gate = 1.0 / (1.0 + qml.numpy.exp(-tau_t * m))
                theta_eff = s * gate * theta_g

                # Alpha spin excitation
                if 0 <= p < self.n_alpha and 0 <= a < self.n_alpha:
                    qml.SingleExcitation(phi=theta_eff, wires=[p, a])
                # Beta spin excitation (if wires available)
                pb = p + beta_offset
                ab = a + beta_offset
                if 0 <= pb < self.n_qubits and 0 <= ab < self.n_qubits:
                    qml.SingleExcitation(phi=theta_eff, wires=[pb, ab])

        # Phase-last Jastrow (lightweight ZZ ladder) and spin phase
        if self.include_jastrow:
            gammas = params[self.slice_gamma] if self.n_jastrow_gamma > 0 else qml.numpy.array([])
            # ZZ ladder along wire chain
            for i in range(self.n_qubits - 1):
                qml.IsingZZ(phi=gammas[i], wires=[i, i + 1])

            if self.include_spin_phase and self.n_phi_sigma == 1:
                phi_sigma = params[self.slice_phi][0]
                # Opposite Z phase on alpha vs beta to preserve spin adaptation
                for i in range(self.n_alpha):
                    qml.RZ(phi=phi_sigma, wires=i)
                for j in range(self.n_alpha, self.n_qubits):
                    qml.RZ(phi=-phi_sigma, wires=j)
        # End of circuit; no measurements here.
