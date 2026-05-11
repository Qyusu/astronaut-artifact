from typing import Dict, List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class LSOVSU2DBWhitenedHeisMuResV3(BaseVQEAnsatz):
    """LS-OVSU2-DB-WhitenedHeis-µRes-v3 ansatz (number-independent parameters).

    Architecture
    - Front OV SU(2) layer on selected distances (two-color split per pair):
      [exp(-i a/2 P) exp(-i b (N_p-N_q)/2) exp(-i a/2 P)].
    - Post-OV delocalizer: distance-binned kappa with structured low-rank site profile
      kappa_{p,d} = kappa_g[d] + sum_k c_k * v_{d,k} * basis_k(p), with fixed basis_k(p)
      (keeps parameter count independent of system size).
    - Layer-2 SU(2) (distance-binned) with per-bin whitening mix [A~,B~] -> [alpha,beta].
    - Ultra-sparse residuals: two microblocks (even/odd coloring) per distance bin.
    - Heisenberg projector per bin (alpha and beta channels separately).

    Notes
    - Mapping: interleaved JW wires (alpha=2p, beta=2p+1). All operations preserve N and S_z.
    - Whitening W_d is implemented as a fixed linear mix parameterized by whiten_lambda; gradients
      flow only through base parameters (robust default policy).
    - Parameter count is independent of the number of qubits.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        distances: Optional[Sequence[int]] = None,
        front_distances: Optional[Sequence[int]] = None,
        # whitening controls (frozen linear mix)
        whiten_lambda: float = 0.1,
        whiten_scale_alpha: float = 1.0,
        whiten_scale_beta: float = 1.0,
        # structured low-rank delocalizer
        r_site: int = 1,
        basis_sigma_frac: float = 0.35,
        # enable/disable blocks
        enable_delocalizer: bool = True,
        enable_layer2: bool = True,
        enable_residuals: bool = True,
        enable_heisenberg: bool = True,
        # scaling of trainable parameters (for robust defaults)
        scale_A1: float = 0.12,
        scale_B1: float = 0.08,
        scale_kappa_g: float = 0.015,
        scale_c_site: float = 0.04,
        scale_v_dk: float = 0.04,
        scale_A2: float = 0.06,
        scale_B2: float = 0.04,
        scale_mu: float = 0.03,
        scale_tau: float = 0.01,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Registry dimensions
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs: int = self.n_qubits
        self.n_spatial_orbs: int = max(1, self.n_spin_orbs // 2)

        # Distances
        default_D = (1, 2)
        default_D_front = (1,)
        if distances is None:
            distances = default_D
        if front_distances is None:
            front_distances = default_D_front
        self.distances: Tuple[int, ...] = tuple(
            sorted({int(d) for d in distances if 1 <= int(d) <= max(1, self.n_spatial_orbs - 1)})
        )
        if len(self.distances) == 0 and self.n_spatial_orbs > 1:
            self.distances = (1,)
        self.front_distances: Tuple[int, ...] = tuple(
            sorted({int(d) for d in front_distances if 1 <= int(d) <= max(1, self.n_spatial_orbs - 1)})
        )
        if len(self.front_distances) == 0 and self.n_spatial_orbs > 1:
            self.front_distances = (1,)

        # Block enables
        self.enable_delocalizer = bool(enable_delocalizer)
        self.enable_layer2 = bool(enable_layer2)
        self.enable_residuals = bool(enable_residuals)
        self.enable_heisenberg = bool(enable_heisenberg)

        # Whitening (frozen mix)
        self.whiten_lambda = float(whiten_lambda)
        self.whiten_scale_alpha = float(whiten_scale_alpha)
        self.whiten_scale_beta = float(whiten_scale_beta)

        # Scales
        self.scale_A1 = float(scale_A1)
        self.scale_B1 = float(scale_B1)
        self.scale_kappa_g = float(scale_kappa_g)
        self.scale_c_site = float(scale_c_site)
        self.scale_v_dk = float(scale_v_dk)
        self.scale_A2 = float(scale_A2)
        self.scale_B2 = float(scale_B2)
        self.scale_mu = float(scale_mu)
        self.scale_tau = float(scale_tau)

        # Low-rank site basis (fixed, keeps param count independent of M)
        self.r_site = max(0, int(r_site))
        self.basis_sigma_frac = float(basis_sigma_frac)
        self._basis_profiles: List[List[float]] = self._build_site_basis(
            r=self.r_site, M=self.n_spatial_orbs, sigma_frac=self.basis_sigma_frac
        )

        # Parameter layout (flat vector indices)
        # Groups:
        #  A1[d], B1[d]                                 -> 2*|D_front|
        #  kappa_g[d]                                   -> |D|
        #  c_site[k] (global), v_dk[d,k]                -> r + r*|D|
        #  A2[d], B2[d]                                 -> 2*|D|
        #  muA[d], muB[d] (residual microblocks)        -> 2*|D|
        #  tau[d] (Heisenberg)                          -> |D|
        offsets: Dict[str, Dict] = {
            "A1": {},
            "B1": {},
            "kappa_g": {},
            "c_site": {},
            "v_dk": {},  # nested dict: v_dk[d][k] -> idx
            "A2": {},
            "B2": {},
            "muA": {},
            "muB": {},
            "tau": {},
        }
        cursor = 0
        # Front layer
        for d in self.front_distances:
            offsets["A1"][d] = cursor
            cursor += 1
        for d in self.front_distances:
            offsets["B1"][d] = cursor
            cursor += 1
        # Delocalizer
        if self.enable_delocalizer:
            for d in self.distances:
                offsets["kappa_g"][d] = cursor
                cursor += 1
            for k in range(self.r_site):
                offsets["c_site"][k] = cursor
                cursor += 1
            vmap: Dict[int, Dict[int, int]] = {}
            for d in self.distances:
                vmap[d] = {}
                for k in range(self.r_site):
                    vmap[d][k] = cursor
                    cursor += 1
            offsets["v_dk"] = vmap
        # Layer-2
        if self.enable_layer2:
            for d in self.distances:
                offsets["A2"][d] = cursor
                cursor += 1
            for d in self.distances:
                offsets["B2"][d] = cursor
                cursor += 1
        # Residuals (two-color microblocks)
        if self.enable_residuals:
            for d in self.distances:
                offsets["muA"][d] = cursor
                cursor += 1
            for d in self.distances:
                offsets["muB"][d] = cursor
                cursor += 1
        # Heisenberg projector
        if self.enable_heisenberg:
            for d in self.distances:
                offsets["tau"][d] = cursor
                cursor += 1

        self._offsets: Dict[str, Dict] = offsets
        self.n_params: int = max(cursor, 1)

    # ---------------- internal utilities ----------------
    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _apply_hf(self) -> None:
        # Closed-shell HF-like: occupy first nelec spin orbitals
        nelec_active = int(self.hamiltonian.get_active_electrons())
        nelec_total = int(self.hamiltonian.get_electrons())
        nelec = nelec_active if nelec_active > 0 else nelec_total
        nelec = max(0, min(nelec, self.n_spin_orbs))
        for w in range(nelec):
            qml.PauliX(wires=w)

    def _pairs_d(self, d: int) -> List[Tuple[int, int]]:
        M = self.n_spatial_orbs
        res: List[Tuple[int, int]] = []
        for p in range(0, max(0, M - d)):
            res.append((p, p + d))
        return res

    def _numdiff_phase(self, beta, p: int, q: int) -> None:
        # Implement exp(-i beta (N_p - N_q)/2) via RZ on alpha/beta of sites p,q.
        # N_p-N_q = (-Z_pa - Z_pb + Z_qa + Z_qb)/2.
        th_p = -0.5 * beta
        th_q = +0.5 * beta
        qml.RZ(phi=th_p, wires=self._alpha_wire(p))
        qml.RZ(phi=th_p, wires=self._beta_wire(p))
        qml.RZ(phi=th_q, wires=self._alpha_wire(q))
        qml.RZ(phi=th_q, wires=self._beta_wire(q))

    def _pair_xy(self, phi, p: int, q: int) -> None:
        # XY exchange on alpha and beta channels.
        qml.IsingXY(phi=phi, wires=(self._alpha_wire(p), self._alpha_wire(q)))
        qml.IsingXY(phi=phi, wires=(self._beta_wire(p), self._beta_wire(q)))

    def _heis_two_qubit(self, theta, w1: int, w2: int) -> None:
        # exp(-i theta/4 (XX+YY+ZZ)) via commuting Ising terms with phi = theta/2.
        phi = 0.5 * theta
        qml.IsingXX(phi=phi, wires=(w1, w2))
        qml.IsingYY(phi=phi, wires=(w1, w2))
        qml.IsingZZ(phi=phi, wires=(w1, w2))

    def _build_site_basis(self, r: int, M: int, sigma_frac: float) -> List[List[float]]:
        # Build r smooth localized profiles over sites p=0..M-1 (fixed, not trainable).
        if r <= 0 or M <= 0:
            return []
        centers = [int(round((m + 1) * M / (r + 1))) - 1 for m in range(r)]
        sigma = max(1.0, sigma_frac * max(1.0, float(M)))
        profiles: List[List[float]] = []
        for c in centers:
            vec = []
            for p in range(M):
                x = float(p - c)
                val = math.exp(-0.5 * (x / sigma) ** 2)
                vec.append(float(val))
            # normalize to max 1 for stability
            vmax = max(1e-12, max(vec))
            vec = [v / vmax for v in vec]
            profiles.append(vec)
        return profiles

    # ---------------- layers ----------------
    def _layer_ov(self, alpha, beta, d: int) -> None:
        for (p, q) in self._pairs_d(d):
            self._pair_xy(phi=0.5 * alpha, p=p, q=q)
            self._numdiff_phase(beta=beta, p=p, q=q)
            self._pair_xy(phi=0.5 * alpha, p=p, q=q)

    def _layer_delocalizer(self, kappa_g, c_vec: List, v_d: List, d: int) -> None:
        # kappa_{p,d} = kappa_g + sum_k c_k * v_{d,k} * basis_k(p)
        M = self.n_spatial_orbs
        for (p, q) in self._pairs_d(d):
            kappa_p = kappa_g
            for k in range(len(self._basis_profiles)):
                if k < len(c_vec) and k < len(v_d):
                    kappa_p = kappa_p + c_vec[k] * v_d[k] * (self._basis_profiles[k][p] if p < M else 0.0)
            self._pair_xy(phi=kappa_p, p=p, q=q)

    def _layer_residuals(self, muA, muB, d: int) -> None:
        # Two-color sparse microblocks: even p then odd p
        for (p, q) in self._pairs_d(d):
            if (p % 2) == 0:
                self._pair_xy(phi=muA, p=p, q=q)
                # small accompanying number-difference to mimic SU(2) split
                self._numdiff_phase(beta=0.5 * muA, p=p, q=q)
        for (p, q) in self._pairs_d(d):
            if (p % 2) == 1:
                self._pair_xy(phi=muB, p=p, q=q)
                self._numdiff_phase(beta=0.5 * muB, p=p, q=q)

    def _layer_heisenberg(self, tau, d: int) -> None:
        for (p, q) in self._pairs_d(d):
            self._heis_two_qubit(theta=tau, w1=self._alpha_wire(p), w2=self._alpha_wire(q))
            self._heis_two_qubit(theta=tau, w1=self._beta_wire(p), w2=self._beta_wire(q))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the LS-OVSU2-DB-WhitenedHeis-µRes-v3 circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of length n_params.
        """
        # Reference state
        self._apply_hf()

        if self.n_spatial_orbs < 2:
            return

        off = self._offsets

        # Front OV layer (scaled)
        for d in self.front_distances:
            a1 = params[off["A1"][d]] * self.scale_A1
            b1 = params[off["B1"][d]] * self.scale_B1
            self._layer_ov(alpha=a1, beta=b1, d=d)

        # Delocalizer (structured, number-independent parameters)
        if self.enable_delocalizer and len(self.distances) > 0:
            # Collect global site coefficients and per-distance factors
            c_vec: List = []
            for k in range(self.r_site):
                if k in off["c_site"]:
                    c_vec.append(params[off["c_site"][k]] * self.scale_c_site)
            for d in self.distances:
                kappa_g = params[off["kappa_g"][d]] * self.scale_kappa_g
                v_d: List = []
                if isinstance(off["v_dk"], dict) and d in off["v_dk"]:
                    for k in range(self.r_site):
                        if k in off["v_dk"][d]:
                            v_d.append(params[off["v_dk"][d][k]] * self.scale_v_dk)
                self._layer_delocalizer(kappa_g=kappa_g, c_vec=c_vec, v_d=v_d, d=d)

        # Layer-2 with whitening mix
        if self.enable_layer2:
            lam = self.whiten_lambda
            for d in self.distances:
                A2 = params[off["A2"][d]]
                B2 = params[off["B2"][d]]
                alpha2 = (A2 + lam * B2) * self.whiten_scale_alpha * self.scale_A2
                beta2 = (B2 + lam * A2) * self.whiten_scale_beta * self.scale_B2
                self._layer_ov(alpha=alpha2, beta=beta2, d=d)

        # Sparse residual microblocks
        if self.enable_residuals:
            for d in self.distances:
                muA = params[off["muA"][d]] * self.scale_mu
                muB = params[off["muB"][d]] * self.scale_mu
                self._layer_residuals(muA=muA, muB=muB, d=d)

        # Heisenberg projector layer (conservative small tau)
        if self.enable_heisenberg:
            for d in self.distances:
                tau = params[off["tau"][d]] * self.scale_tau
                self._layer_heisenberg(tau=tau, d=d)
