from typing import cast, Dict, List, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FSNONBSU2EchoRhoSigmaHexCR(BaseVQEAnsatz):
    """FSN‑ONB‑SU2 with DAH Echo, compressed H_ex.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Default 2.
        D (int | None, optional): number of distance bins; if None uses min(5, ceil(log2 m)). Default None.
        r_xy (int, optional): ONB rank for XY edges (per layer shared). Default 6.
        xy_connectivity (int, optional): #virtual partners per occupied in E_xy. Default 2.
        hex_mode (str, optional): 'auto', 'exact', or 'compressed'. Default 'auto'.
        r_hex_zz (int, optional): rank for low-rank ZZ compression in H_ex (per bin). Default 6.
        topk_alpha (int, optional): top‑K factor for exchange pairs in compressed H_ex (K=alpha*m). Default 2.
        random_seed (int, optional): RNG seed for ONB. Default 1234.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        D: int | None = None,
        r_xy: int = 6,
        xy_connectivity: int = 2,
        hex_mode: str = "auto",
        r_hex_zz: int = 6,
        topk_alpha: int = 2,
        random_seed: int = 1234,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spat: int = max(1, self.n_qubits // 2)

        self.L: int = max(1, int(L))
        if D is None:
            D_eff = int(np.ceil(np.log2(max(2, self.n_spat))))
            self.D: int = max(1, min(5, D_eff, max(1, self.n_spat - 1)))
        else:
            self.D: int = max(1, min(int(D), max(1, self.n_spat - 1)))
        self.xy_connectivity: int = max(1, int(xy_connectivity))
        self.hex_mode: str = hex_mode.lower()
        if self.hex_mode not in {"auto", "exact", "compressed"}:
            self.hex_mode = "auto"
        self.r_hex_zz: int = max(0, int(r_hex_zz))
        self.topk_alpha: int = max(1, int(topk_alpha))
        self.random_seed: int = int(random_seed)

        # Distance-binned spatial pairs B_d
        self.pairs_by_bin: Dict[int, List[Tuple[int, int]]] = {d: [] for d in range(self.D)}
        for d in range(1, self.D + 1):
            idx = d - 1
            for p in range(0, max(0, self.n_spat - d)):
                q = p + d
                self.pairs_by_bin[idx].append((p, q))

        # Occupied/virtual split from electrons
        nelec_active = int(self.hamiltonian.get_active_electrons())
        nelec_total = int(self.hamiltonian.get_electrons())
        nelec = nelec_active if nelec_active > 0 else nelec_total
        n_occ_spat = max(0, min(self.n_spat, nelec // 2))
        n_virt_spat = max(0, self.n_spat - n_occ_spat)

        # XY edges between occupied and virtual with limited connectivity
        self.edges_xy: List[Tuple[int, int]] = []
        self.edge_bin: List[int] = []
        if n_occ_spat > 0 and n_virt_spat > 0:
            for i in range(n_occ_spat):
                for k in range(min(self.xy_connectivity, n_virt_spat)):
                    a = n_occ_spat + (i + k) % n_virt_spat
                    if a != i:
                        self.edges_xy.append((i, a))
                        dist = abs(a - i)
                        b = max(1, min(self.D, dist)) - 1
                        self.edge_bin.append(b)
        self.n_edges_xy: int = len(self.edges_xy)

        # ONB for XY edges
        self.r_xy: int = max(0, min(int(r_xy), self.n_edges_xy)) if self.n_edges_xy > 0 else 0
        if self.r_xy > 0:
            rng = np.random.default_rng(self.random_seed)
            M = rng.standard_normal((self.n_edges_xy, self.r_xy))
            Q, _ = np.linalg.qr(M)
            self.W_xy = qml.numpy.array(Q[:, : self.r_xy], dtype=qml.numpy.float64)
        else:
            self.W_xy = qml.numpy.zeros((self.n_edges_xy, 0), dtype=qml.numpy.float64)

        # FSN-like disjoint matchings over XY edges (greedy coloring)
        self.matchings: List[List[int]] = []  # list of rounds; each contains edge indices
        remaining = list(range(self.n_edges_xy))
        while remaining:
            used_nodes = set()
            round_edges: List[int] = []
            keep_next: List[int] = []
            for ei in remaining:
                u, v = self.edges_xy[ei]
                if (u not in used_nodes) and (v not in used_nodes):
                    round_edges.append(ei)
                    used_nodes.add(u)
                    used_nodes.add(v)
                else:
                    keep_next.append(ei)
            self.matchings.append(round_edges)
            remaining = keep_next
        self.T: int = len(self.matchings)

        # Low-rank ZZ ONB per bin for compressed H_ex
        self.W_hex_zz: List[qml.numpy.ndarray] = []
        rng2 = np.random.default_rng(self.random_seed + 7)
        for d in range(self.D):
            pairs = self.pairs_by_bin[d]
            npairs = len(pairs)
            r = max(0, min(self.r_hex_zz, npairs)) if npairs > 0 else 0
            if r > 0:
                Mz = rng2.standard_normal((npairs, r))
                Qz, _ = np.linalg.qr(Mz)
                self.W_hex_zz.append(qml.numpy.array(Qz[:, :r], dtype=qml.numpy.float64))
            else:
                self.W_hex_zz.append(qml.numpy.zeros((npairs, 0), dtype=qml.numpy.float64))

        # Parameter layout per layer
        off = 0
        self._slice_phi = (off, off + self.r_xy)
        off += self.r_xy
        self._slice_delta = (off, off + self.D)
        off += self.D
        self._slice_rho = (off, off + self.D)
        off += self.D
        self._slice_sigma = (off, off + self.D)
        off += self.D
        self._slice_theta2 = (off, off + self.D)
        off += self.D
        self._slice_xi = (off, off + self.D)
        off += self.D
        self._slice_kappa = (off, off + self.D)
        off += self.D
        self._slice_lambda = (off, off + self.D)
        off += self.D
        self._slice_eta = (off, off + 1)
        off += 1
        self.params_per_layer: int = off
        self.n_params: int = self.L * self.params_per_layer

    # ---- wire helpers ----
    @staticmethod
    def _a_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _b_wire(p: int) -> int:
        return 2 * p + 1

    # ---- primitives ----
    @staticmethod
    def _xy_exchange(angle: qml.numpy.tensor, w1: int, w2: int) -> None:
        phi = -2.0 * angle
        qml.IsingXX(phi=phi, wires=[w1, w2])
        qml.IsingYY(phi=phi, wires=[w1, w2])

    @staticmethod
    def _echo_num_phase(zeta: qml.numpy.tensor, u: int, v: int) -> None:
        pa, pb = 2 * u, 2 * u + 1
        qa, qb = 2 * v, 2 * v + 1
        ang = 0.5 * zeta
        qml.RZ(phi=ang, wires=pa)
        qml.RZ(phi=ang, wires=pb)
        qml.RZ(phi=ang, wires=qa)
        qml.RZ(phi=ang, wires=qb)

    def _apply_lambda_bin(self, lam: qml.numpy.tensor, d: int) -> None:
        c = lam / 4.0
        for (p, q) in self.pairs_by_bin[d]:
            pa, pb = self._a_wire(p), self._b_wire(p)
            qa, qb = self._a_wire(q), self._b_wire(q)
            qml.IsingZZ(phi=-2.0 * c, wires=[pa, qa])
            qml.IsingZZ(phi=-2.0 * c, wires=[pa, qb])
            qml.IsingZZ(phi=-2.0 * c, wires=[pb, qa])
            qml.IsingZZ(phi=-2.0 * c, wires=[pb, qb])

    def _apply_eta_local(self, eta: qml.numpy.tensor) -> None:
        for p in range(self.n_spat):
            pa, pb = self._a_wire(p), self._b_wire(p)
            qml.IsingZZ(phi=-0.5 * eta, wires=[pa, pb])
            qml.RZ(phi=0.5 * eta, wires=pa)
            qml.RZ(phi=0.5 * eta, wires=pb)

    def _apply_hex_pair(self, xi: qml.numpy.tensor, i: int, j: int) -> None:
        ia, ib = self._a_wire(i), self._b_wire(i)
        ja, jb = self._a_wire(j), self._b_wire(j)
        # S·S via flip-flop + spin-Z primitive
        theta = 0.5 * xi
        self._xy_exchange(theta, ia, jb)
        self._xy_exchange(theta, ib, ja)
        tau = 0.25 * xi
        qml.IsingZZ(phi=-0.5 * tau, wires=[ia, ja])
        qml.IsingZZ(phi=+0.5 * tau, wires=[ia, jb])
        qml.IsingZZ(phi=+0.5 * tau, wires=[ib, ja])
        qml.IsingZZ(phi=-0.5 * tau, wires=[ib, jb])
        # Multiply by exp(-i xi/4 n_i n_j)
        rz_phi = -0.25 * xi
        qml.RZ(phi=rz_phi, wires=ia)
        qml.RZ(phi=rz_phi, wires=ib)
        qml.RZ(phi=rz_phi, wires=ja)
        qml.RZ(phi=rz_phi, wires=jb)
        zz_phi = xi / 8.0
        qml.IsingZZ(phi=zz_phi, wires=[ia, ja])
        qml.IsingZZ(phi=zz_phi, wires=[ia, jb])
        qml.IsingZZ(phi=zz_phi, wires=[ib, ja])
        qml.IsingZZ(phi=zz_phi, wires=[ib, jb])

    def _apply_hex_bin(self, xi: qml.numpy.tensor, d: int) -> None:
        pairs = self.pairs_by_bin[d]
        m = self.n_spat
        mode = self.hex_mode
        if mode == "auto":
            mode = "exact" if m <= 6 else "compressed"
        if mode == "exact":
            for (i, j) in pairs:
                self._apply_hex_pair(xi, i, j)
        else:
            # compressed: top-K exchange pairs + low-rank ZZ modes
            K = min(self.topk_alpha * m, len(pairs))
            for (i, j) in pairs[:K]:
                self._apply_hex_pair(xi, i, j)
            Wz = self.W_hex_zz[d]
            for col in range(Wz.shape[1]):
                for idx_pair, (p, q) in enumerate(pairs):
                    w = xi * Wz[idx_pair, col]
                    c = w / 4.0
                    pa, pb = self._a_wire(p), self._b_wire(p)
                    qa, qb = self._a_wire(q), self._b_wire(q)
                    qml.IsingZZ(phi=-2.0 * c, wires=[pa, qa])
                    qml.IsingZZ(phi=-2.0 * c, wires=[pa, qb])
                    qml.IsingZZ(phi=-2.0 * c, wires=[pb, qa])
                    qml.IsingZZ(phi=-2.0 * c, wires=[pb, qb])

    def _layer_slices(self, layer: int) -> Tuple[int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int]:
        base = layer * self.params_per_layer
        s_phi = (base + self._slice_phi[0], base + self._slice_phi[1])
        s_delta = (base + self._slice_delta[0], base + self._slice_delta[1])
        s_rho = (base + self._slice_rho[0], base + self._slice_rho[1])
        s_sigma = (base + self._slice_sigma[0], base + self._slice_sigma[1])
        s_theta2 = (base + self._slice_theta2[0], base + self._slice_theta2[1])
        s_xi = (base + self._slice_xi[0], base + self._slice_xi[1])
        s_kappa = (base + self._slice_kappa[0], base + self._slice_kappa[1])
        s_lambda = (base + self._slice_lambda[0], base + self._slice_lambda[1])
        s_eta = (base + self._slice_eta[0], base + self._slice_eta[1])
        return (*s_phi, *s_delta, *s_rho, *s_sigma, *s_theta2, *s_xi, *s_kappa, *s_lambda, *s_eta)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """FSN‑ONB‑SU2‑Echoρσ‑HexCR ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        nelec_active = int(self.hamiltonian.get_active_electrons())
        nelec_total = int(self.hamiltonian.get_electrons())
        nelec = nelec_active if nelec_active > 0 else nelec_total
        bitstring = qml.numpy.zeros(self.n_qubits, dtype=int)
        fill = int(max(0, min(self.n_qubits, nelec)))
        if fill > 0:
            bitstring[:fill] = 1
        qml.BasisState(state=bitstring, wires=range(self.n_qubits))

        for layer in range(self.L):
            (
                p0, p1,
                d0, d1,
                r0, r1,
                s0, s1,
                t0, t1,
                x0, x1,
                k0, k1,
                l0, l1,
                e0, e1,
            ) = self._layer_slices(layer)

            phi_vec = params[p0:p1] if self.r_xy > 0 else qml.numpy.zeros(0, dtype=qml.numpy.float64)
            delta_bins = params[d0:d1]
            rho_bins = params[r0:r1]
            sigma_bins = params[s0:s1]
            theta2_bins = params[t0:t1]
            xi_bins = params[x0:x1]
            kappa_bins = params[k0:k1]
            lambda_bins = params[l0:l1]
            eta_val = params[e0:e1][0]

            # First FSN pass with DAH echo
            for round_edges in self.matchings:
                for ei in round_edges:
                    u, v = self.edges_xy[ei]
                    b = self.edge_bin[ei]
                    theta_eff = delta_bins[b]
                    for j in range(self.r_xy):
                        theta_eff = theta_eff + phi_vec[j] * self.W_xy[ei, j]
                    zeta = qml.numpy.tanh(rho_bins[b]) * theta_eff + sigma_bins[b]
                    self._echo_num_phase(zeta, u, v)
                    self._xy_exchange(theta_eff, self._a_wire(u), self._a_wire(v))
                    self._xy_exchange(theta_eff, self._b_wire(u), self._b_wire(v))
                    self._echo_num_phase(zeta, u, v)

            # Diagonal Jastrow per bin
            for d in range(self.D):
                self._apply_lambda_bin(lambda_bins[d], d)

            # Local diagonal
            self._apply_eta_local(eta_val)

            # SU(2)-exact exchange per bin (exact or compressed)
            for d in range(self.D):
                self._apply_hex_bin(xi_bins[d], d)

            # Pair-hop (AGP-style) per bin
            for d in range(self.D):
                kappa_d = kappa_bins[d]
                for (p, q) in self.pairs_by_bin[d]:
                    pa, pb = self._a_wire(p), self._b_wire(p)
                    qa, qb = self._a_wire(q), self._b_wire(q)
                    qml.FermionicDoubleExcitation(weight=kappa_d, wires1=[pa, pb], wires2=[qa, qb])

            # Second FSN XY pass with per-bin angle
            for round_edges in self.matchings:
                for ei in round_edges:
                    u, v = self.edges_xy[ei]
                    b = self.edge_bin[ei]
                    theta2 = theta2_bins[b]
                    self._xy_exchange(theta2, self._a_wire(u), self._a_wire(v))
                    self._xy_exchange(theta2, self._b_wire(u), self._b_wire(v))
