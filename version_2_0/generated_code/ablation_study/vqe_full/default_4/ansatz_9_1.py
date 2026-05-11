from typing import cast, List, Tuple, Optional, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2UG1JResGEMSparseSSABrhoAnsatz(BaseVQEAnsatz):
    """S2-UG1-J + ResGEM + Sparse-SS Upgrades (Layerwise-Scaled ABrho) ansatz.

    Structure (independent of number of qubits; uses distance on spatial orbitals):
      - HF reference preparation
      - Geminal seed (K_ref pairs): spin-tied XY(i<->a) + on-site ZZ Jastrow on i and a
      - Layer-1 UG per spin (nearest-neighbour XY with tied angles across spins)
      - Layer-1 spin-summed ZZ Jastrow (nearest and far distances)
      - Resonating-geminal micro-layer on longer distances (d in {2..3, >=4})
      - Deeper layers (ell=2..L): ABrho block with tied base angles and per-layer scalars
      - Sparse SU(2) pragmatic upgrades on selected |P-Q|=2 edges
      - Bridge terms between occupied and virtual spaces across all layers with per-layer scalars

    Notes:
      - Distances are defined on spatial-orbital indices P,Q (spin-adjacent ordering assumed: wires 2P,2P+1).
      - "Spin-summed" ZZ Jastrow is implemented via ZZ couplings on same-spin pairs (up-up and down-down).
      - Upgrades are pragmatic (XY + ZZ density terms). Exact S·S is exposed via the upgrade_mode flag but
        defaults to pragmatic (exact not implemented here).

    Hyperparameters are auto-set to reasonable defaults for chemical systems.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        K_ref: Optional[int] = None,
        upgrade_k: int = 1,
        upgrade_mode: str = "pragmatic",  # options: "pragmatic", "none" (exact not implemented)
        rho: Optional[List[float]] = None,  # length L-1, ABrho backpass scale per deeper layer
        include_micro_layer: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        if self.n_spin_orb is None or self.n_spin_orb <= 0:
            # fallback to n_qubits as typical for spin-orbitals
            self.n_spin_orb = self.n_qubits
        # Ensure the ansatz never addresses wires that don't exist on the device
        # (avoid WireError by capping spin orbitals to available qubits)
        if self.n_spin_orb > self.n_qubits:
            self.n_spin_orb = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orb // 2)
        self.n_elec: int = int(self.hamiltonian.get_electrons())
        self.n_docc: int = max(0, min(self.n_spatial, self.n_elec // 2))
        self.n_singly: int = self.n_elec % 2

        # Layering / scalars
        self.L: int = max(1, int(L))
        if rho is None:
            # Slightly under-uncompute on backpass for stability
            self.rho: List[float] = [0.5 for _ in range(max(0, self.L - 1))]
        else:
            self.rho = list(rho)[: max(0, self.L - 1)]
            if len(self.rho) < max(0, self.L - 1):
                self.rho += [0.5] * (self.L - 1 - len(self.rho))

        # Seeds: default K_ref pairs
        if K_ref is None:
            self.K_ref: int = max(0, min(2, self.n_docc, self.n_spatial - self.n_docc))
        else:
            self.K_ref = max(0, min(int(K_ref), self.n_docc, self.n_spatial - self.n_docc))

        # Upgrades configuration
        self.upgrade_k: int = max(0, int(upgrade_k))
        self.upgrade_mode: str = upgrade_mode if upgrade_mode in ("pragmatic", "none") else "pragmatic"
        self.include_micro_layer: bool = bool(include_micro_layer)

        # Wire helpers (spin-adjacent ordering assumed)
        def up_idx(p: int) -> int:
            return 2 * p

        def dn_idx(p: int) -> int:
            return 2 * p + 1

        self._up = up_idx
        self._dn = dn_idx

        # Build spatial sets
        occ_spatial = list(range(self.n_docc))
        virt_spatial = list(range(self.n_docc, self.n_spatial))

        # Seed pairs (i -> a) mapping
        self.seed_pairs: List[Tuple[int, int]] = []
        for k in range(self.K_ref):
            i = occ_spatial[k]
            a = virt_spatial[k]
            self.seed_pairs.append((i, a))

        # Distance-grouped pairs across spatial orbitals
        self.edges_all: Dict[str, List[Tuple[int, int]]] = {"d1": [], "d23": [], "d4p": []}
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                d = q - p
                if d == 1:
                    self.edges_all["d1"].append((p, q))
                elif d in (2, 3):
                    self.edges_all["d23"].append((p, q))
                else:
                    self.edges_all["d4p"].append((p, q))

        # UG1 edges: nearest neighbour XY per spin (spin-tied parameters per edge)
        self.ug1_edges: List[Tuple[int, int]] = list(self.edges_all["d1"])  # (P, P+1)

        # Jastrow buckets for layer-1 and deeper layers
        self.jastrow_nn_edges: List[Tuple[int, int]] = list(self.edges_all["d1"])  # nearest neighbours
        self.jastrow_far_edges: List[Tuple[int, int]] = list(self.edges_all["d23"]) + list(
            self.edges_all["d4p"]
        )

        # Resonating-geminal micro-layer groups
        self.micro_edges_23: List[Tuple[int, int]] = list(self.edges_all["d23"]) if self.include_micro_layer else []
        self.micro_edges_4p: List[Tuple[int, int]] = list(self.edges_all["d4p"]) if self.include_micro_layer else []

        # Sparse upgrade edges (choose |P-Q|=2, at most upgrade_k incident per node, greedy)
        self.upgrade_edges: List[Tuple[int, int]] = []
        if self.upgrade_k > 0 and self.upgrade_mode != "none":
            deg: Dict[int, int] = {p: 0 for p in range(self.n_spatial)}
            for (p, q) in self.edges_all["d23"]:
                if abs(q - p) == 2 and deg[p] < self.upgrade_k and deg[q] < self.upgrade_k:
                    self.upgrade_edges.append((p, q))
                    deg[p] += 1
                    deg[q] += 1

        # Bridge edges across occupied/virtual regions (two buckets b=1 near-boundary, b=2 far)
        self.bridge_E1: List[Tuple[int, int]] = []
        self.bridge_E2: List[Tuple[int, int]] = []
        if self.n_docc > 0 and self.n_spatial - self.n_docc > 0:
            # Near-boundary bridge
            self.bridge_E1.append((self.n_docc - 1, self.n_docc))
            # Far bridge
            p_far = max(0, self.n_docc - 1)
            q_far = self.n_spatial - 1
            if (p_far, q_far) not in self.bridge_E1 and p_far < q_far and p_far < self.n_docc and q_far >= self.n_docc:
                self.bridge_E2.append((p_far, q_far))

        # Parameter indexing layout
        self.n_params: int = 0
        self.idx_seed_theta: List[int] = []
        self.idx_seed_phi: List[int] = []
        self.idx_ug1: List[int] = []
        self.idx_l1_jastrow_nn: Optional[int] = None
        self.idx_l1_jastrow_far: Optional[int] = None
        self.idx_micro_23: Optional[int] = None
        self.idx_micro_4p: Optional[int] = None
        self.idx_theta_d: Dict[str, Optional[int]] = {"d1": None, "d23": None, "d4p": None}
        self.idx_lambda_mag: Dict[str, Optional[int]] = {"nn": None, "far": None}
        self.idx_lambda_dist: Dict[str, Optional[int]] = {"d1": None, "d23": None, "d4p": None}
        self.idx_s_theta: List[int] = []  # per-layer scalars for layers 2..L
        self.idx_s_lambda_mag: List[int] = []
        self.idx_s_lambda_dist: List[int] = []
        self.idx_upgrades: List[int] = []  # one per upgrade edge (shared across deeper layers)
        self.idx_bridge_Theta: Dict[int, Optional[int]] = {1: None, 2: None}
        self.idx_bridge_Lambda: Dict[int, Optional[int]] = {1: None, 2: None}
        self.idx_s_Theta: List[int] = []  # per-layer, layers 1..L
        self.idx_s_Lambda: List[int] = []

        # Seed params
        for _ in range(self.K_ref):
            self.idx_seed_theta.append(self.n_params)
            self.n_params += 1
        for _ in range(self.K_ref):
            self.idx_seed_phi.append(self.n_params)
            self.n_params += 1

        # UG1 params (one per nearest-neighbour edge, spin-tied)
        for _ in self.ug1_edges:
            self.idx_ug1.append(self.n_params)
            self.n_params += 1

        # Layer-1 Jastrow (two buckets if applicable)
        if len(self.jastrow_nn_edges) > 0:
            self.idx_l1_jastrow_nn = self.n_params
            self.n_params += 1
        if len(self.jastrow_far_edges) > 0:
            self.idx_l1_jastrow_far = self.n_params
            self.n_params += 1

        # Micro-layer zeta parameters
        if len(self.micro_edges_23) > 0:
            self.idx_micro_23 = self.n_params
            self.n_params += 1
        if len(self.micro_edges_4p) > 0:
            self.idx_micro_4p = self.n_params
            self.n_params += 1

        # Base deeper-layer angles: theta_d for d in {d1, d23, d4p}
        for key in ("d1", "d23", "d4p"):
            if len(self.edges_all[key]) > 0:
                self.idx_theta_d[key] = self.n_params
                self.n_params += 1

        # Base deeper-layer Jastrow magnitudes (nn, far)
        if len(self.jastrow_nn_edges) > 0:
            self.idx_lambda_mag["nn"] = self.n_params
            self.n_params += 1
        if len(self.jastrow_far_edges) > 0:
            self.idx_lambda_mag["far"] = self.n_params
            self.n_params += 1

        # Base deeper-layer Jastrow per distance (d1, d23, d4p)
        for key in ("d1", "d23", "d4p"):
            if len(self.edges_all[key]) > 0:
                self.idx_lambda_dist[key] = self.n_params
                self.n_params += 1

        # Per-layer scalars for deeper layers (layers 2..L)
        for _ in range(max(0, self.L - 1)):
            self.idx_s_theta.append(self.n_params)
            self.n_params += 1
            self.idx_s_lambda_mag.append(self.n_params)
            self.n_params += 1
            self.idx_s_lambda_dist.append(self.n_params)
            self.n_params += 1

        # Upgrades (one angle per selected edge)
        for _ in self.upgrade_edges:
            self.idx_upgrades.append(self.n_params)
            self.n_params += 1

        # Bridge base angles (Theta_b for XY, Lambda_b for ZZ) for b=1,2 if edges exist
        if len(self.bridge_E1) > 0:
            self.idx_bridge_Theta[1] = self.n_params
            self.n_params += 1
            self.idx_bridge_Lambda[1] = self.n_params
            self.n_params += 1
        if len(self.bridge_E2) > 0:
            self.idx_bridge_Theta[2] = self.n_params
            self.n_params += 1
            self.idx_bridge_Lambda[2] = self.n_params
            self.n_params += 1

        # Bridge scalars per layer (layers 1..L)
        if len(self.bridge_E1) + len(self.bridge_E2) > 0:
            for _ in range(self.L):
                self.idx_s_Theta.append(self.n_params)
                self.n_params += 1
                self.idx_s_Lambda.append(self.n_params)
                self.n_params += 1

    def circuit(self, params) -> None:
        """Define the S2-UG1-J + ResGEM + Sparse-SS ABrho ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,)
        """
        # Helper lambdas for gates
        def xy_pair(P: int, Q: int, angle: float) -> None:
            # Implement exp(-i/2 * angle * (XX+YY)) per spin via IsingXY(phi=-2*angle)
            if 0 <= P < self.n_spatial and 0 <= Q < self.n_spatial:
                qml.IsingXY(phi=-2.0 * angle, wires=[self._up(P), self._up(Q)])
                qml.IsingXY(phi=-2.0 * angle, wires=[self._dn(P), self._dn(Q)])

        def zz_pair_same_spin(P: int, Q: int, angle: float) -> None:
            # Spin-summed diagonal via same-spin ZZs: exp(-i * angle/2 * ZZ) per same-spin pair
            if 0 <= P < self.n_spatial and 0 <= Q < self.n_spatial:
                qml.IsingZZ(phi=angle, wires=[self._up(P), self._up(Q)])
                qml.IsingZZ(phi=angle, wires=[self._dn(P), self._dn(Q)])

        def onsite_zz(P: int, angle: float) -> None:
            # On-site up-down ZZ: exp(-i * angle/2 * Z_up Z_dn)
            qml.IsingZZ(phi=angle, wires=[self._up(P), self._dn(P)])

        # 0) Prepare HF reference |Phi_HF>
        n_double = self.n_docc
        for w in range(2 * n_double):
            qml.X(wires=w)
        if self.n_singly == 1 and 2 * n_double < self.n_spin_orb:
            qml.X(wires=2 * n_double)  # place the single electron in spin-up of next spatial orbital

        # 1) Geminal seed layer
        for k, (i, a) in enumerate(self.seed_pairs):
            th = params[self.idx_seed_theta[k]]
            ph = params[self.idx_seed_phi[k]]
            xy_pair(i, a, angle=th)
            onsite_zz(i, angle=ph)
            onsite_zz(a, angle=ph)

        # 2) Layer-1 UG per spin (nearest-neighbour XY, spin-tied per edge)
        for e_idx, (p, q) in enumerate(self.ug1_edges):
            th = params[self.idx_ug1[e_idx]]
            xy_pair(p, q, angle=th)

        # 3) Layer-1 spin-summed ZZ Jastrow
        if self.idx_l1_jastrow_nn is not None:
            lam_nn = params[self.idx_l1_jastrow_nn]
            for (p, q) in self.jastrow_nn_edges:
                zz_pair_same_spin(p, q, angle=lam_nn)
        if self.idx_l1_jastrow_far is not None:
            lam_far = params[self.idx_l1_jastrow_far]
            for (p, q) in self.jastrow_far_edges:
                zz_pair_same_spin(p, q, angle=lam_far)

        # 4) Resonating-geminal micro-layer on longer distances
        if self.idx_micro_23 is not None:
            z23 = params[self.idx_micro_23]
            for (p, q) in self.micro_edges_23:
                xy_pair(p, q, angle=z23)
        if self.idx_micro_4p is not None:
            z4p = params[self.idx_micro_4p]
            for (p, q) in self.micro_edges_4p:
                xy_pair(p, q, angle=z4p)

        # 5) Deeper layers (ell = 2..L): ABrho with scalars and optional upgrades
        for ell in range(2, self.L + 1):
            s_idx = ell - 2  # index into per-layer scalars arrays
            s_theta = params[self.idx_s_theta[s_idx]] if len(self.idx_s_theta) > s_idx else 1.0
            s_lmag = params[self.idx_s_lambda_mag[s_idx]] if len(self.idx_s_lambda_mag) > s_idx else 1.0
            s_ldist = params[self.idx_s_lambda_dist[s_idx]] if len(self.idx_s_lambda_dist) > s_idx else 1.0
            rho_ell = self.rho[s_idx] if s_idx < len(self.rho) else 0.5

            # XY forward pass by distance groups with base angles theta_d
            for key, edges in self.edges_all.items():
                idx = self.idx_theta_d[key]
                if idx is None:
                    continue
                base_th = params[idx]
                ang = s_theta * base_th
                for (p, q) in edges:
                    xy_pair(p, q, angle=ang)

            # Sparse upgrades (pragmatic): XY + same-spin ZZ density term
            if self.upgrade_mode == "pragmatic" and len(self.upgrade_edges) > 0:
                for u_i, (p, q) in enumerate(self.upgrade_edges):
                    chi = params[self.idx_upgrades[u_i]]
                    xy_pair(p, q, angle=chi)
                    zz_pair_same_spin(p, q, angle=chi)

            # Jastrow magnitude buckets (nn, far)
            if self.idx_lambda_mag["nn"] is not None:
                lam_nn_b = s_lmag * params[self.idx_lambda_mag["nn"]]
                for (p, q) in self.jastrow_nn_edges:
                    zz_pair_same_spin(p, q, angle=lam_nn_b)
            if self.idx_lambda_mag["far"] is not None:
                lam_far_b = s_lmag * params[self.idx_lambda_mag["far"]]
                for (p, q) in self.jastrow_far_edges:
                    zz_pair_same_spin(p, q, angle=lam_far_b)

            # Jastrow per distance (additive family)
            for key, edges in self.edges_all.items():
                idx = self.idx_lambda_dist[key]
                if idx is None:
                    continue
                lam_d = s_ldist * params[idx]
                for (p, q) in edges:
                    zz_pair_same_spin(p, q, angle=lam_d)

            # ABrho backpass: apply inverse-signed XY with rho scaling
            for key, edges in self.edges_all.items():
                idx = self.idx_theta_d[key]
                if idx is None:
                    continue
                base_th = params[idx]
                ang_back = -rho_ell * s_theta * base_th  # xy_pair uses exp(-i/2 angle (XX+YY))
                for (p, q) in edges:
                    xy_pair(p, q, angle=ang_back)

        # 6) Bridge terms across all layers ell=1..L
        if len(self.idx_s_Theta) > 0 or len(self.idx_s_Lambda) > 0:
            for ell in range(1, self.L + 1):
                sT = params[self.idx_s_Theta[ell - 1]] if len(self.idx_s_Theta) >= ell else 1.0
                sL = params[self.idx_s_Lambda[ell - 1]] if len(self.idx_s_Lambda) >= ell else 1.0

                # Bucket b=1 (near boundary)
                if self.idx_bridge_Theta[1] is not None:
                    th1 = sT * params[self.idx_bridge_Theta[1]]
                    for (p, q) in self.bridge_E1:
                        xy_pair(p, q, angle=th1)
                if self.idx_bridge_Lambda[1] is not None:
                    la1 = sL * params[self.idx_bridge_Lambda[1]]
                    for (p, q) in self.bridge_E1:
                        zz_pair_same_spin(p, q, angle=la1)

                # Bucket b=2 (far)
                if self.idx_bridge_Theta[2] is not None:
                    th2 = sT * params[self.idx_bridge_Theta[2]]
                    for (p, q) in self.bridge_E2:
                        xy_pair(p, q, angle=th2)
                if self.idx_bridge_Lambda[2] is not None:
                    la2 = sL * params[self.idx_bridge_Lambda[2]]
                    for (p, q) in self.bridge_E2:
                        zz_pair_same_spin(p, q, angle=la2)
