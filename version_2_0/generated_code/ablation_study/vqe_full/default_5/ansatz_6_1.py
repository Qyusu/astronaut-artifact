from typing import cast, Dict, List, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ONBSU2XJH2XYAGPSZC(BaseVQEAnsatz):
    """ONB‑SU2‑XJ with Exact Spin‑Z Diagonals and Explicit Compilation/Optimizer Protocol.

    This ansatz implements the core idea with:
      - ONB-weighted spin-conserving XY edges between occupied/virtual spatial orbitals (two-spin species)
      - Exact per-pair Heisenberg micro-block (flip-flop XY + spin-Z primitive) scheduled by distance bins
      - Seniority-zero (AGP) pair-hop via FermionicDoubleExcitation on the same distance bins
      - Diagonal number-number couplings by distance bins, plus a compact intra-orbital diagonal

    Design choices ensure qubit-count independence by deriving all connectivity from the number of
    spatial orbitals only. Default hyperparameters target high accuracy with moderate cost.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper (methods used via get_*)
        L (int, optional): number of layers. Default 2 (per recommended setting).
        D (int or None, optional): number of distance bins. If None, set to min(5, ceil(log2 N_spat)),
            bounded by available distances (>=1). Default None.
        r_xy (int, optional): number of ONB vectors for XY edge weights. Default 4.
        r_zz (int, optional): number of additional diagonal ONB components. Default 0 (disabled by default).
        xy_connectivity (int, optional): number of virtual partners per occupied spatial orbital in E_xy. Default 2.
        exact_heisenberg (bool, optional): if True, set tau_d = xi_d/4 inside the circuit (no separate params).
            Default True.
        random_seed (int, optional): seed for deterministic ONB construction. Default 1234.

    Example:
        Instantiate and use within a VQE workflow compatible with qxmt.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        D: int | None = None,
        r_xy: int = 4,
        r_zz: int = 0,
        xy_connectivity: int = 2,
        exact_heisenberg: bool = True,
        random_seed: int = 1234,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spat: int = max(1, self.n_qubits // 2)  # number of spatial orbitals (assumes alpha/beta pairing)

        # Hyperparameters
        self.L: int = max(1, int(L))
        # Number of distance bins: cap by available distances (1..n_spat-1)
        if D is None:
            D_eff = int(np.ceil(np.log2(max(2, self.n_spat))))
            self.D: int = max(1, min(5, D_eff, max(1, self.n_spat - 1)))
        else:
            self.D: int = max(1, min(int(D), max(1, self.n_spat - 1)))
        self.xy_connectivity: int = max(1, int(xy_connectivity))
        self.exact_heisenberg: bool = bool(exact_heisenberg)
        self.random_seed: int = int(random_seed)

        # Build distance-binned spatial pairs B_d: d = 1..D (0-based index stored)
        self.pairs_by_bin: Dict[int, List[Tuple[int, int]]] = {d: [] for d in range(self.D)}
        for d in range(1, self.D + 1):
            bin_idx = d - 1
            for p in range(0, max(0, self.n_spat - d)):
                q = p + d
                self.pairs_by_bin[bin_idx].append((p, q))

        # Determine occupied/virtual split from electron count
        # Use active electrons if available; fall back to total electrons otherwise.
        nelec_active = self.hamiltonian.get_active_electrons()
        nelec_total = self.hamiltonian.get_electrons()
        nelec = int(nelec_active) if int(nelec_active) > 0 else int(nelec_total)
        n_occ_spat = max(0, min(self.n_spat, nelec // 2))
        n_virt_spat = max(0, self.n_spat - n_occ_spat)

        # E_xy: edges between occupied i and virtual a with limited connectivity
        self.edges_xy: List[Tuple[int, int]] = []  # list of (i, a) spatial indices
        self.edge_bin: List[int] = []  # bin index for each edge
        if n_occ_spat > 0 and n_virt_spat > 0:
            for i in range(n_occ_spat):
                for k in range(min(self.xy_connectivity, n_virt_spat)):
                    a = n_occ_spat + (i + k) % n_virt_spat
                    if a != i:
                        self.edges_xy.append((i, a))
                        dist = abs(a - i)
                        b = max(1, min(self.D, dist)) - 1
                        self.edge_bin.append(b)

        # ONB for XY edges: shape (|E_xy|, r_xy_eff) with orthonormal columns
        self.n_edges_xy: int = len(self.edges_xy)
        self.r_xy: int = max(0, min(int(r_xy), self.n_edges_xy)) if self.n_edges_xy > 0 else 0
        if self.r_xy > 0:
            rng = np.random.default_rng(self.random_seed)
            M = rng.standard_normal((self.n_edges_xy, self.r_xy))
            # Orthonormalize columns via QR
            Q, _ = np.linalg.qr(M)
            self.W_xy = qml.numpy.array(Q[:, : self.r_xy], dtype=qml.numpy.float64)
        else:
            self.W_xy = qml.numpy.zeros((self.n_edges_xy, 0), dtype=qml.numpy.float64)

        # Optional diagonal ONB across all spatial pairs (p<q)
        all_pairs: List[Tuple[int, int]] = []
        for d in range(self.D):
            all_pairs.extend(self.pairs_by_bin[d])
        self.all_pairs: List[Tuple[int, int]] = all_pairs
        self.n_all_pairs: int = len(self.all_pairs)
        self.r_zz: int = max(0, min(int(r_zz), self.n_all_pairs)) if self.n_all_pairs > 0 else 0
        if self.r_zz > 0:
            rng2 = np.random.default_rng(self.random_seed + 1)
            M2 = rng2.standard_normal((self.n_all_pairs, self.r_zz))
            Q2, _ = np.linalg.qr(M2)
            self.W_zz = qml.numpy.array(Q2[:, : self.r_zz], dtype=qml.numpy.float64)
        else:
            self.W_zz = qml.numpy.zeros((self.n_all_pairs, 0), dtype=qml.numpy.float64)

        # Parameter bookkeeping per layer
        # Order per layer:
        #   [phi_xy (r_xy), delta_xy (D), theta2_xy (D), xi (D), tau (D if not exact), kappa (D), lambda (D), eta (1), chi (r_zz)]
        params_per_layer = 0
        self._slice_phi = (0, self.r_xy)
        params_per_layer += self.r_xy
        self._slice_delta = (params_per_layer, params_per_layer + self.D)
        params_per_layer += self.D
        self._slice_theta2 = (params_per_layer, params_per_layer + self.D)
        params_per_layer += self.D
        self._slice_xi = (params_per_layer, params_per_layer + self.D)
        params_per_layer += self.D
        if not self.exact_heisenberg:
            self._slice_tau = (params_per_layer, params_per_layer + self.D)
            params_per_layer += self.D
        else:
            self._slice_tau = None
        self._slice_kappa = (params_per_layer, params_per_layer + self.D)
        params_per_layer += self.D
        self._slice_lambda = (params_per_layer, params_per_layer + self.D)
        params_per_layer += self.D
        self._slice_eta = (params_per_layer, params_per_layer + 1)
        params_per_layer += 1
        self._slice_chi = (params_per_layer, params_per_layer + self.r_zz)
        params_per_layer += self.r_zz

        self.params_per_layer: int = params_per_layer
        self.n_params: int = self.L * self.params_per_layer

    # ---------------------------- helpers ----------------------------
    @staticmethod
    def _a_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _b_wire(p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _xy_exchange(angle: qml.numpy.tensor, w1: int, w2: int) -> None:
        # Implements exp(i angle (XX+YY)) using IsingXX and IsingYY with commuting generators
        phi = -2.0 * angle
        qml.IsingXX(phi=phi, wires=[w1, w2])
        qml.IsingYY(phi=phi, wires=[w1, w2])

    @staticmethod
    def _num_phase_half(zeta: qml.numpy.tensor, w: int) -> None:
        # e^{i zeta/2 (n-1)} up to global phase equals RZ(zeta/2)
        qml.RZ(phi=0.5 * zeta, wires=w)

    @staticmethod
    def _zz_phase(coeff: qml.numpy.tensor, w1: int, w2: int) -> None:
        # Implements exp(i coeff Z⊗Z) using IsingZZ with phi = -2*coeff
        qml.IsingZZ(phi=-2.0 * coeff, wires=[w1, w2])

    def _apply_lambda_bin(self, lam: qml.numpy.tensor, d: int) -> None:
        # exp(i lam * sum_{(p,q) in B_d} (n_p-1)(n_q-1))
        # (n_p-1)(n_q-1) = 1/4 (Z_pα+Z_pβ)(Z_qα+Z_qβ) -> four ZZ terms with coeff = lam/4
        if lam == 0.0:
            return
        c = lam / 4.0
        for (p, q) in self.pairs_by_bin[d]:
            pa, pb = self._a_wire(p), self._b_wire(p)
            qa, qb = self._a_wire(q), self._b_wire(q)
            self._zz_phase(c, pa, qa)
            self._zz_phase(c, pa, qb)
            self._zz_phase(c, pb, qa)
            self._zz_phase(c, pb, qb)

    def _apply_eta_local(self, eta: qml.numpy.tensor) -> None:
        # Compact intra-orbital diagonal: approximate (n_p-1)^2 by local ZZ + single-qubit phases
        # This keeps diagonal expressivity while remaining lightweight.
        if eta == 0.0:
            return
        for p in range(self.n_spat):
            pa, pb = self._a_wire(p), self._b_wire(p)
            # ZZ term
            qml.IsingZZ(phi=-0.5 * eta, wires=[pa, pb])
            # Single-qubit Z phases
            qml.RZ(phi=0.5 * eta, wires=pa)
            qml.RZ(phi=0.5 * eta, wires=pb)

    def _apply_chi_diag(self, chi_vec: qml.numpy.ndarray) -> None:
        # Additional diagonal ONB: sum_j chi_j * sum_{p<q} z_j(p,q) (Zsum_p)(Zsum_q)
        if self.r_zz == 0:
            return
        # Accumulate per-pair coefficient then apply four ZZ terms per pair
        # coeff per pair for (Zsum_p)(Zsum_q) = sum_j chi_j * W_zz[pair, j]
        for idx_pair, (p, q) in enumerate(self.all_pairs):
            coeff_pair = 0.0
            for j in range(self.r_zz):
                coeff_pair = coeff_pair + chi_vec[j] * self.W_zz[idx_pair, j]
            if coeff_pair == 0.0:
                continue
            c = coeff_pair / 4.0
            pa, pb = self._a_wire(p), self._b_wire(p)
            qa, qb = self._a_wire(q), self._b_wire(q)
            self._zz_phase(c, pa, qa)
            self._zz_phase(c, pa, qb)
            self._zz_phase(c, pb, qa)
            self._zz_phase(c, pb, qb)

    def _apply_heisenberg_bin(self, xi: qml.numpy.tensor, tau: qml.numpy.tensor, d: int) -> None:
        # Per pair (i,j) in B_d: exact micro-block
        # Flip-flop: exp(i (xi/2) (XX+YY)) on cross-spin pairs (iα,jβ) and (iβ,jα)
        # Spin-Z primitive: exp(i tau (n_{iα}-n_{iβ})(n_{jα}-n_{jβ})) with ZZ combination
        if xi == 0.0 and tau == 0.0:
            return
        for (i, j) in self.pairs_by_bin[d]:
            ia, ib = self._a_wire(i), self._b_wire(i)
            ja, jb = self._a_wire(j), self._b_wire(j)
            if xi != 0.0:
                theta = 0.5 * xi
                self._xy_exchange(theta, ia, jb)
                self._xy_exchange(theta, ib, ja)
            if tau != 0.0:
                # (Z_ia Z_ja) and (Z_ib Z_jb): positive sign => coeff = +tau/4
                # cross terms negative sign => coeff = -tau/4
                # Implement via IsingZZ phi = -2*coeff
                qml.IsingZZ(phi=-0.5 * tau, wires=[ia, ja])  # +tau/4
                qml.IsingZZ(phi=+0.5 * tau, wires=[ia, jb])  # -tau/4
                qml.IsingZZ(phi=+0.5 * tau, wires=[ib, ja])  # -tau/4
                qml.IsingZZ(phi=-0.5 * tau, wires=[ib, jb])  # +tau/4

    def _layer_param_slices(self, layer: int) -> Tuple[int, int, int, int, int, int, int, int, int, int]:
        # Returns start/end indices for each block within params for this layer
        base = layer * self.params_per_layer
        s_phi = (base + self._slice_phi[0], base + self._slice_phi[1])
        s_delta = (base + self._slice_delta[0], base + self._slice_delta[1])
        s_theta2 = (base + self._slice_theta2[0], base + self._slice_theta2[1])
        s_xi = (base + self._slice_xi[0], base + self._slice_xi[1])
        if self._slice_tau is not None:
            s_tau = (base + self._slice_tau[0], base + self._slice_tau[1])
        else:
            s_tau = (-1, -1)
        s_kappa = (base + self._slice_kappa[0], base + self._slice_kappa[1])
        s_lambda = (base + self._slice_lambda[0], base + self._slice_lambda[1])
        s_eta = (base + self._slice_eta[0], base + self._slice_eta[1])
        s_chi = (base + self._slice_chi[0], base + self._slice_chi[1])
        return (*s_phi, *s_delta, *s_theta2, *s_xi, *s_tau, *s_kappa, *s_lambda, *s_eta, *s_chi)

    # ---------------------------- circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ONB‑SU2‑XJ‑H‑2XY‑AGP‑SZ‑C ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
                Do not reassign 'params' itself; index into it to use values.
        """
        # Hartree–Fock state preparation according to electron count
        nelec_active = self.hamiltonian.get_active_electrons()
        nelec_total = self.hamiltonian.get_electrons()
        nelec = int(nelec_active) if int(nelec_active) > 0 else int(nelec_total)
        bitstring = qml.numpy.zeros(self.n_qubits, dtype=int)
        fill = int(max(0, min(self.n_qubits, nelec)))
        if fill > 0:
            bitstring[:fill] = 1
        qml.BasisState(state=bitstring, wires=range(self.n_qubits))

        # Precompute helpers for XY ONB
        # Effective angle per XY edge e: theta_eff(e) = sum_j phi_j * W_xy[e,j] + delta_{bin(e)}
        for layer in range(self.L):
            (
                p0, p1,
                d0, d1,
                t0, t1,
                x0, x1,
                u0, u1,  # tau slice possibly (-1,-1) when exact_heisenberg
                k0, k1,
                l0, l1,
                e0, e1,
                c0, c1,
            ) = self._layer_param_slices(layer)

            # Slices
            phi_vec = params[p0:p1] if self.r_xy > 0 else qml.numpy.zeros(0, dtype=qml.numpy.float64)
            delta_bins = params[d0:d1]
            theta2_bins = params[t0:t1]
            xi_bins = params[x0:x1]
            if self._slice_tau is None:
                tau_bins = None
            else:
                tau_bins = params[u0:u1]
            kappa_bins = params[k0:k1]
            lambda_bins = params[l0:l1]
            eta_val = params[e0:e1][0]
            chi_vec = params[c0:c1] if self.r_zz > 0 else qml.numpy.zeros(0, dtype=qml.numpy.float64)

            # First XY pass with per-edge effective angles and number-bias phases
            if self.n_edges_xy > 0:
                # Compute theta_eff per edge
                for edge_idx, (i, a) in enumerate(self.edges_xy):
                    b = self.edge_bin[edge_idx]
                    theta_eff = delta_bins[b]
                    if self.r_xy > 0:
                        # contribution from ONB components
                        for j in range(self.r_xy):
                            theta_eff = theta_eff + phi_vec[j] * self.W_xy[edge_idx, j]
                    # pre number-phase on both spins participating in the XY
                    ia, ib = self._a_wire(i), self._b_wire(i)
                    aa, ab = self._a_wire(a), self._b_wire(a)
                    self._num_phase_half(theta_eff, ia)
                    self._num_phase_half(theta_eff, aa)
                    self._xy_exchange(theta_eff, ia, aa)
                    self._num_phase_half(theta_eff, ia)
                    self._num_phase_half(theta_eff, aa)

                    self._num_phase_half(theta_eff, ib)
                    self._num_phase_half(theta_eff, ab)
                    self._xy_exchange(theta_eff, ib, ab)
                    self._num_phase_half(theta_eff, ib)
                    self._num_phase_half(theta_eff, ab)

            # Diagonal lambda by bins
            for d in range(self.D):
                lam_d = lambda_bins[d]
                self._apply_lambda_bin(lam_d, d)

            # Compact intra-orbital diagonal (eta)
            self._apply_eta_local(eta_val)

            # Extra diagonal ONB (chi)
            self._apply_chi_diag(chi_vec)

            # Heisenberg micro-blocks per bin
            for d in range(self.D):
                xi_d = xi_bins[d]
                if tau_bins is not None:
                    tau_d = tau_bins[d]
                else:
                    # exact pairing: tau = xi/4
                    tau_d = 0.25 * xi_d
                self._apply_heisenberg_bin(xi_d, tau_d, d)

            # Seniority-zero pair-hop (AGP-style) per bin using double excitation template
            for d in range(self.D):
                kappa_d = kappa_bins[d]
                if kappa_d == 0.0:
                    continue
                for (p, q) in self.pairs_by_bin[d]:
                    pa, pb = self._a_wire(p), self._b_wire(p)
                    qa, qb = self._a_wire(q), self._b_wire(q)
                    # Exponentiates pair transfer between spatial orbitals p and q
                    qml.FermionicDoubleExcitation(weight=kappa_d, wires1=[pa, pb], wires2=[qa, qb])

            # Second XY pass grouped by distance bins with bin angles theta2_bins
            if self.n_edges_xy > 0:
                for edge_idx, (i, a) in enumerate(self.edges_xy):
                    b = self.edge_bin[edge_idx]
                    theta2 = theta2_bins[b]
                    ia, ib = self._a_wire(i), self._b_wire(i)
                    aa, ab = self._a_wire(a), self._b_wire(a)
                    self._xy_exchange(theta2, ia, aa)
                    self._xy_exchange(theta2, ib, ab)
