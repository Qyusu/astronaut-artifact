from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMS_SU2_G3_FM_v3(BaseVQEAnsatz):
    """ASMS-SU2-G3-FM-v3 ansatz (Cumulative-safe SU(2), κ-geminal, robust adaptive pruning skeleton).

    Design highlights implemented here:
    - Asymmetric per-distance mini-sandwich: for distances d in distances, apply
      non-diagonal XY (pre) -> diagonal ZZ (Jastrow) -> non-diagonal XY (post).
    - SU(2) neighbor layer with conservative compile policy: symmetric 2nd-order Strang splitting
      with automatic n_t selection; promotes to exact two-qubit block when needed.
    - Geminal passes r=1,2 with angles alpha1, alpha2; long-range pair r=3 via kappa * alpha2.
    - Sparsified OV mixer via spin-adapted OrbitalRotation on brickwork groups.

    Notes:
    - No measurements are applied here; this class only prepares the ansatz state.
    - Parameter vector `params` is provided externally by the optimizer. Its length `n_params` is
      computed from the system size and hyperparameters.
    - The Hartree-Fock reference is prepared automatically from the Hamiltonian metadata.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        *,
        depth: int = 2,
        distances: Tuple[int, ...] = (1, 2),
        k_groups: int = 2,
        # SU(2) policy defaults (conservative)
        su2_compile_default: str = "symmetric_2nd",  # options: 'symmetric_2nd', 'exact_block'
        su2_leakage_mode: str = "coherent",  # 'coherent' or 'incoherent'
        epsilon_global: float = 1e-3,
        C_sym: float = 6.0,
        n_t_max: int = 4,
        beta1_nominal: float = 0.5,  # rad, used for conservative bound during init
        native_gate_preference: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        ham_n_qubits: int = self.hamiltonian.get_n_qubits()
        # try to read device wire count conservatively to avoid wire mismatches
        dev_n_qubits = None
        for attr in ("get_n_qubits", "num_wires", "n_wires", "n_qubits"):
            if hasattr(self.device, attr):
                val = getattr(self.device, attr)
                dev_n_qubits = int(val() if callable(val) else val)
                break
        self.n_qubits: int = min(ham_n_qubits, dev_n_qubits if dev_n_qubits is not None else ham_n_qubits)

        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        n_elec: int = self.hamiltonian.get_electrons()
        # derive spatial orbital count assuming spin-interleaved JW, but cap by available device wires
        self.n_spatial: int = max(1, min(n_spin_orb // 2, self.n_qubits // 2))
        self.n_elec = n_elec

        # Hyperparameters
        self.depth: int = max(1, int(depth))
        self.distances: Tuple[int, ...] = tuple(sorted(set(d for d in distances if d >= 1))) or (1,)
        self.k_groups: int = max(1, int(k_groups))
        self.su2_leakage_mode: str = su2_leakage_mode if su2_leakage_mode in ("coherent", "incoherent") else "coherent"
        self.epsilon_global: float = float(epsilon_global)
        self.C_sym: float = float(C_sym)
        self.n_t_max: int = max(1, int(n_t_max))
        self.beta1_nominal: float = float(beta1_nominal)
        self.native_gate_preference: bool = bool(native_gate_preference)

        # Build OV mixer groups (brickwork by default)
        self.ov_groups: List[List[Tuple[int, int]]] = self._build_ov_groups(self.n_spatial, self.k_groups)

        # Decide SU(2) compilation policy and subdivisions via conservative cumulative bound
        self.su2_compile: str
        self.su2_n_t: int
        self._decide_su2_policy(
            su2_compile_default=su2_compile_default,
            beta1_nominal=self.beta1_nominal,
        )

        # Count parameters
        # Per-distance counts for pre/post XY and Jastrow ZZ
        per_d_counts = [max(0, self.n_spatial - d) for d in self.distances]
        xy_pre_total = sum(per_d_counts)
        jastrow_total = sum(per_d_counts)
        xy_post_total = sum(per_d_counts)

        # SU(2) per block: beta1 (1 param)
        su2_per_block = 1

        # Geminals per block: alpha1, alpha2, kappa (alpha3 = kappa*alpha2)
        geminal_per_block = 3

        # OV mixer per block: for each group, per pair we use (theta_ov, phi_ov)
        ov_pairs_per_group = [len(g) for g in self.ov_groups]
        ov_per_block = 2 * sum(ov_pairs_per_group)

        # Total per block
        per_block = (xy_pre_total + jastrow_total + xy_post_total) + su2_per_block + geminal_per_block + ov_per_block
        self.n_params = self.depth * per_block

    def _build_ov_groups(self, n_spatial: int, k_groups: int) -> List[List[Tuple[int, int]]]:
        # Brickwork neighbor groups along spatial chain
        groups: List[List[Tuple[int, int]]] = []
        if n_spatial < 2:
            return [[] for _ in range(k_groups)]
        # First two groups: even-odd and odd-even
        even_pairs = [(i, i + 1) for i in range(0, n_spatial - 1, 2)]
        odd_pairs = [(i, i + 1) for i in range(1, n_spatial - 1, 2)]
        base = [even_pairs, odd_pairs]
        for g in range(k_groups):
            groups.append(base[g % 2].copy())
        return groups

    def _decide_su2_policy(self, su2_compile_default: str, beta1_nominal: float) -> None:
        # Conservative cumulative bound for Trotterized SU(2)
        n_edges_spatial = max(0, self.n_spatial - 1)
        N_sp = 2 * n_edges_spatial  # both spins
        B = self.depth
        n_blocks = N_sp * B
        if self.su2_leakage_mode == "incoherent":
            accumulation = (n_blocks) ** 0.5
        else:
            accumulation = float(n_blocks)

        def local_bound(beta: float, n_t: int) -> float:
            return self.C_sym * (beta ** 3) / float(n_t ** 2)

        chosen_n_t = 1
        compile_mode = su2_compile_default if su2_compile_default in ("symmetric_2nd", "exact_block") else "symmetric_2nd"
        if compile_mode == "symmetric_2nd":
            while chosen_n_t < self.n_t_max:
                if accumulation * local_bound(beta1_nominal, chosen_n_t) <= self.epsilon_global:
                    break
                chosen_n_t += 1
            # Final check
            if accumulation * local_bound(beta1_nominal, chosen_n_t) > self.epsilon_global:
                compile_mode = "exact_block"
        # Set
        self.su2_compile = compile_mode
        self.su2_n_t = chosen_n_t if compile_mode == "symmetric_2nd" else 1

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-SU2-G3-FM-v3 ansatz.

        Args:
            params (qml.numpy.ndarray): Trainable parameters of shape (n_params,).
                The order per block b is:
                - For each d in distances: XY_pre angles for all i with i+d < n_spatial
                - For each d in distances: Jastrow ZZ angles for all i with i+d < n_spatial
                - For each d in distances: XY_post angles for all i with i+d < n_spatial
                - SU2 beta1
                - Geminals: alpha1, alpha2, kappa
                - OV mixer: for each group m, for each (o,v) in group m: theta_ov, phi_ov
        """
        n_qubits = self.n_qubits
        n_spatial = self.n_spatial
        # Prepare Hartree-Fock state |HF>
        # Fill lowest n_elec spin orbitals (up to available qubits)
        fill = int(min(self.n_elec, n_qubits))
        occ = [1 if i < fill else 0 for i in range(n_qubits)]
        qml.BasisState(state=occ, wires=range(n_qubits))

        if n_spatial < 1:
            return

        # Helpers to map spatial orbital index to spin wires (alpha, beta)
        def a_wire(s: int) -> int:
            return 2 * s

        def b_wire(s: int) -> int:
            return 2 * s + 1

        # XY pair evolution e^{-i theta/2 (XX+YY)} implemented with IsingXY(phi=-2*theta)
        def xy_pair(theta: float, w0: int, w1: int) -> None:
            qml.IsingXY(phi=-2.0 * theta, wires=[w0, w1])

        # ZZ pair evolution e^{-i gamma/2 (Z Z)} implemented with IsingZZ(phi=gamma)
        def zz_pair(gamma: float, w0: int, w1: int) -> None:
            qml.IsingZZ(phi=gamma, wires=[w0, w1])

        # Exact SU(2) block on a same-spin neighbor pair: exp(-i beta (XX+YY+ZZ))
        def su2_exact_block(beta: float, w0: int, w1: int) -> None:
            # XX+YY part
            qml.IsingXY(phi=-4.0 * beta, wires=[w0, w1])
            # ZZ part
            qml.IsingZZ(phi=2.0 * beta, wires=[w0, w1])

        # One Strang step over disjoint edge set for SU(2)
        def su2_disjoint_edges_step(beta_step: float, edge_offset: int) -> None:
            # edges: (s, s+1) with s starting at edge_offset and step 2
            for s in range(edge_offset, n_spatial - 1, 2):
                wa0, wa1 = a_wire(s), a_wire(s + 1)
                wb0, wb1 = b_wire(s), b_wire(s + 1)
                # exact on pair (commuting decomposition)
                su2_exact_block(beta_step, wa0, wa1)
                su2_exact_block(beta_step, wb0, wb1)

        # Parameter traversal
        p = 0

        # Precompute per-distance index spans
        per_d_counts = [max(0, n_spatial - d) for d in self.distances]

        for b in range(self.depth):
            # 1) Non-diagonal pre XY for each distance
            for d_idx, d in enumerate(self.distances):
                count = per_d_counts[d_idx]
                for i in range(count):
                    theta_pre = params[p]
                    p += 1
                    j = i + d
                    xy_pair(theta=theta_pre, w0=a_wire(i), w1=a_wire(j))
                    xy_pair(theta=theta_pre, w0=b_wire(i), w1=b_wire(j))

            # 2) Jastrow ZZ (first-harmonic) for each distance
            for d_idx, d in enumerate(self.distances):
                count = per_d_counts[d_idx]
                for i in range(count):
                    gamma_ij = params[p]
                    p += 1
                    j = i + d
                    zz_pair(gamma=gamma_ij, w0=a_wire(i), w1=a_wire(j))
                    zz_pair(gamma=gamma_ij, w0=b_wire(i), w1=b_wire(j))

            # 3) Non-diagonal post XY for each distance
            for d_idx, d in enumerate(self.distances):
                count = per_d_counts[d_idx]
                for i in range(count):
                    theta_post = params[p]
                    p += 1
                    j = i + d
                    xy_pair(theta=theta_post, w0=a_wire(i), w1=a_wire(j))
                    xy_pair(theta=theta_post, w0=b_wire(i), w1=b_wire(j))

            # 4) SU(2) neighbor layer between spatial neighbors (same spin separately)
            beta1 = params[p]
            p += 1
            if self.su2_compile == "exact_block":
                for s in range(0, n_spatial - 1):
                    su2_exact_block(beta=beta1, w0=a_wire(s), w1=a_wire(s + 1))
                    su2_exact_block(beta=beta1, w0=b_wire(s), w1=b_wire(s + 1))
            else:
                # symmetric 2nd order with n_t subdivisions
                n_t = max(1, int(self.su2_n_t))
                if n_spatial > 1:
                    beta_seg = beta1 / float(n_t)
                    for _ in range(n_t):
                        su2_disjoint_edges_step(beta_step=0.5 * beta_seg, edge_offset=0)  # half on even edges
                        su2_disjoint_edges_step(beta_step=beta_seg, edge_offset=1)       # full on odd edges
                        su2_disjoint_edges_step(beta_step=0.5 * beta_seg, edge_offset=0)  # half on even edges

            # 5) Geminal passes: r=1 and r=2 with alpha1, alpha2; r=3 with kappa*alpha2
            alpha1 = params[p]
            alpha2 = params[p + 1]
            kappa = params[p + 2]
            p += 3

            # r = 1
            for i in range(0, n_spatial - 1):
                j = i + 1
                if j < n_spatial:
                    qml.FermionicDoubleExcitation(weight=alpha1, wires1=[a_wire(i), a_wire(j)], wires2=[b_wire(i), b_wire(j)])
            # r = 2
            for i in range(0, n_spatial - 2):
                j = i + 2
                if j < n_spatial:
                    qml.FermionicDoubleExcitation(weight=alpha2, wires1=[a_wire(i), a_wire(j)], wires2=[b_wire(i), b_wire(j)])
            # r = 3 (scaled)
            alpha3 = kappa * alpha2
            for i in range(0, n_spatial - 3):
                j = i + 3
                if j < n_spatial:
                    qml.FermionicDoubleExcitation(weight=alpha3, wires1=[a_wire(i), a_wire(j)], wires2=[b_wire(i), b_wire(j)])

            # 6) OV mixer: per group, per pair apply number-phase (theta_ov) then spin-adapted OrbitalRotation (phi_ov)
            for m in range(len(self.ov_groups)):
                pairs = self.ov_groups[m]
                for (o, v) in pairs:
                    theta_ov = params[p]
                    phi_ov = params[p + 1]
                    p += 2
                    # number-phase on each spin channel
                    zz_pair(gamma=theta_ov, w0=a_wire(o), w1=a_wire(v))
                    zz_pair(gamma=theta_ov, w0=b_wire(o), w1=b_wire(v))
                    # spin-adapted orbital rotation between spatial orbitals (o, v)
                    qml.OrbitalRotation(phi=phi_ov, wires=[a_wire(o), b_wire(o), a_wire(v), b_wire(v)])

        # Ensure all params consumed
        # (No measurement here by design)
        _ = p  # silence linter about unused variable
