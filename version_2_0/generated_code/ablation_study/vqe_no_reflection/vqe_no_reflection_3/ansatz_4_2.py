from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil, log2


class DB_r2J_2PH_kD_NN(BaseVQEAnsatz):
    """FLO-2XY-r2J + 2×PH + k-Deloc + NN-Booster (DB-r2J-2PH-kD-NN).

    Layer order:
        U_pair^(2) • U_XY^NN • U_k-Deloc • U_XY^(2) • U_J^r2 • U_pair^(1) • U_XY^(1) • U_FLO • |HF> (applied right-to-left in circuit code)

    Graphs are built in a size-agnostic manner using degree-capped ring-like topologies.
    Parameters scale O(M) with M spatial orbitals; device-agnostic.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        mapping (str, optional): 'bk' or 'jw' (informational). Default 'bk'.
        s_flo (Optional[int], optional): FLO virtuals per occupied; default min(3, ceil(log2(M))).
        delta_flo (int, optional): FLO degree cap. Default 3.
        delta_main (int, optional): XY graph degree cap. Default 3.
        delta_j (int, optional): Jastrow graph degree cap. Default 3.
        delta_pair (int, optional): Pair-hopping matching degree cap. Default 1.
        tau_pair (float, optional): Pair-hopping screening threshold (informational). Default 0.2.
        use_active_space (bool, optional): Prefer active-space sizes. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        s_flo: Optional[int] = None,
        delta_flo: int = 3,
        delta_main: int = 3,
        delta_j: int = 3,
        delta_pair: int = 1,
        tau_pair: float = 0.2,
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from allowed API
        n_spin = (
            self.hamiltonian.get_active_spin_orbitals()
            if use_active_space
            else self.hamiltonian.get_spin_orbitals()
        )
        if not n_spin or n_spin <= 0:
            n_spin = self.hamiltonian.get_spin_orbitals()
        if not n_spin or n_spin <= 0:
            n_spin = self.hamiltonian.get_n_qubits()

        self.n_qubits = int(n_spin)
        self.M = int(self.n_qubits // 2)

        nelec = (
            self.hamiltonian.get_active_electrons()
            if use_active_space
            else self.hamiltonian.get_electrons()
        )
        if not nelec or nelec <= 0:
            nelec = self.hamiltonian.get_electrons()
        self.nelec = int(nelec)
        self.n_occ_spatial = max(0, min(self.M, self.nelec // 2))

        # Hyperparameters
        self.mapping = mapping.lower()
        self.delta_flo = int(delta_flo)
        self.delta_main = int(delta_main)
        self.delta_j = int(delta_j)
        self.delta_pair = int(delta_pair)
        self.tau_pair = float(tau_pair)
        self.s_flo = (
            int(s_flo)
            if s_flo is not None
            else max(1, min(3, ceil(max(1.0, log2(self.M if self.M > 0 else 1)))))
        )

        # Wire helpers: spatial p -> spin wires (alpha=2p, beta=2p+1)
        self._wa = lambda p: 2 * p
        self._wb = lambda p: 2 * p + 1

        # Build graphs
        self.flo_edges: List[Tuple[int, int]] = self._build_flo_edges()
        self.xy_edges: List[Tuple[int, int]] = self._build_degree_capped_ring(self.delta_main)
        self.j_edges: List[Tuple[int, int]] = self._build_degree_capped_ring(self.delta_j)
        self.ph_bins: List[int] = self._build_bins()
        self.ph_pairs_by_bin: Dict[int, List[Tuple[int, int]]] = {
            d: self._build_ph_pairs_for_bin(d) for d in self.ph_bins
        }
        self.kdeloc_levels: List[int] = [d for d in self.ph_bins]

        # Parameter count
        n_flo = len(self.flo_edges)
        n_xy = len(self.xy_edges)
        n_bins = len(self.ph_bins)
        n_k = len(self.kdeloc_levels)
        n_r2j = 4 * self.M + 2  # mu[M], nu[M], u[M], v[M], alpha, beta

        self.n_params = n_flo + n_xy + n_bins + n_r2j + n_xy + n_k + 1 + n_bins

    # ----- graph builders -----
    def _build_flo_edges(self) -> List[Tuple[int, int]]:
        occs = list(range(self.n_occ_spatial))
        virs = list(range(self.n_occ_spatial, self.M))
        deg_occ = {i: 0 for i in occs}
        deg_vir = {a: 0 for a in virs}
        edges: List[Tuple[int, int]] = []
        if not occs or not virs:
            return edges
        for i in occs:
            picked = 0
            cand = sorted(virs, key=lambda x: (abs(x - i), x))
            for a in cand:
                if deg_occ[i] >= self.delta_flo:
                    break
                if deg_vir[a] >= self.delta_flo:
                    continue
                edges.append((i, a))
                deg_occ[i] += 1
                deg_vir[a] += 1
                picked += 1
                if picked >= self.s_flo:
                    break
        return edges

    def _build_degree_capped_ring(self, degree_cap: int) -> List[Tuple[int, int]]:
        deg = {p: 0 for p in range(self.M)}
        edges: List[Tuple[int, int]] = []
        for d in range(1, self.M):
            added = False
            for p in range(self.M - d):
                q = p + d
                if deg[p] >= degree_cap or deg[q] >= degree_cap:
                    continue
                edges.append((p, q))
                deg[p] += 1
                deg[q] += 1
                added = True
            if not added:
                break
        return edges

    def _build_bins(self) -> List[int]:
        bins: List[int] = []
        d = 1
        while d < self.M:
            bins.append(d)
            d *= 2
        return bins

    def _build_ph_pairs_for_bin(self, dist: int) -> List[Tuple[int, int]]:
        used = {p: 0 for p in range(self.M)}
        pairs: List[Tuple[int, int]] = []
        for p in range(self.M - dist):
            q = p + dist
            if used[p] >= self.delta_pair or used[q] >= self.delta_pair:
                continue
            pairs.append((p, q))
            used[p] += 1
            used[q] += 1
        return pairs

    # ----- layer applications -----
    def _apply_flo(self, thetas: List[float]) -> None:
        for theta, (i, a) in zip(thetas, self.flo_edges):
            qml.SingleExcitation(phi=theta, wires=[self._wa(i), self._wa(a)])
            qml.SingleExcitation(phi=theta, wires=[self._wb(i), self._wb(a)])

    def _apply_xy_layer(self, thetas: List[float]) -> None:
        for theta, (p, q) in zip(thetas, self.xy_edges):
            qml.SingleExcitation(phi=theta, wires=[self._wa(p), self._wa(q)])
            qml.SingleExcitation(phi=theta, wires=[self._wb(p), self._wb(q)])

    def _apply_ph_layer(self, etas_by_bin: List[float]) -> None:
        for eta, d in zip(etas_by_bin, self.ph_bins):
            for (p, q) in self.ph_pairs_by_bin.get(d, []):
                # Implements S_p^† S_q + h.c. as a double excitation between (qα,qβ) ↔ (pα,pβ)
                qml.FermionicDoubleExcitation(
                    weight=eta, wires1=[self._wb(q), self._wa(q)], wires2=[self._wb(p), self._wa(p)]
                )

    def _apply_jastrow_r2(
        self,
        mu: List[float],
        nu: List[float],
        u: List[float],
        v: List[float],
        alpha: float,
        beta: float,
    ) -> None:
        for (p, q) in self.j_edges:
            zeta_pq = (mu[p] + mu[q]) + alpha * u[p] * u[q]
            xi_pq = (nu[p] + nu[q]) + beta * v[p] * v[q]
            # same-spin: +(zeta+xi), cross-spin: +(zeta-xi); scale by 1/2 to map into ZZ phases
            phi_c = 0.5 * zeta_pq
            phi_s = 0.5 * xi_pq
            qml.IsingZZ(phi=phi_c + phi_s, wires=[self._wa(p), self._wa(q)])
            qml.IsingZZ(phi=phi_c + phi_s, wires=[self._wb(p), self._wb(q)])
            qml.IsingZZ(phi=phi_c - phi_s, wires=[self._wa(p), self._wb(q)])
            qml.IsingZZ(phi=phi_c - phi_s, wires=[self._wb(p), self._wa(q)])

    def _apply_k_deloc(self, kappas: List[float]) -> None:
        # Approximate dual-basis delocalizer: butterfly mixing by distances 2^l, spin paired
        for kappa, dist in zip(kappas, self.kdeloc_levels):
            for p in range(self.M - dist):
                q = p + dist
                qml.SingleExcitation(phi=kappa, wires=[self._wa(p), self._wa(q)])
                qml.SingleExcitation(phi=kappa, wires=[self._wb(p), self._wb(q)])

    def _apply_nn_booster(self, lam: float) -> None:
        # Single-angle nearest-neighbor XY booster, open chain
        for p in range(self.M - 1):
            q = p + 1
            qml.SingleExcitation(phi=lam, wires=[self._wa(p), self._wa(q)])
            qml.SingleExcitation(phi=lam, wires=[self._wb(p), self._wb(q)])

    # ----- main circuit -----
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DB-r2J-2PH-kD-NN circuit.

        Params ordering:
          [ FLO | XY(1) | PH(1) bins | mu[M] | nu[M] | u[M] | v[M] | alpha | beta |
            XY(2) | k-Deloc levels | lambda_NN | PH(2) bins ]
        """
        # Prepare Hartree-Fock reference |HF> in spin-orbital order
        for w in range(min(self.nelec, self.n_qubits)):
            qml.X(wires=w)

        idx = 0
        n_flo = len(self.flo_edges)
        n_xy = len(self.xy_edges)
        n_bins = len(self.ph_bins)
        n_k = len(self.kdeloc_levels)

        # FLO
        if n_flo > 0:
            flo = params[idx : idx + n_flo]
            self._apply_flo(list(flo))
            idx += n_flo

        # XY(1)
        if n_xy > 0:
            xy1 = params[idx : idx + n_xy]
            self._apply_xy_layer(list(xy1))
            idx += n_xy

        # PH(1)
        if n_bins > 0:
            ph1 = params[idx : idx + n_bins]
            self._apply_ph_layer(list(ph1))
            idx += n_bins

        # Jastrow rank-2: mu, nu, u, v, alpha, beta
        if self.M > 0:
            mu = list(params[idx : idx + self.M]); idx += self.M
            nu = list(params[idx : idx + self.M]); idx += self.M
            up = list(params[idx : idx + self.M]); idx += self.M
            vp = list(params[idx : idx + self.M]); idx += self.M
            alpha = params[idx]; idx += 1
            beta = params[idx]; idx += 1
            self._apply_jastrow_r2(mu=mu, nu=nu, u=up, v=vp, alpha=alpha, beta=beta)

        # XY(2)
        if n_xy > 0:
            xy2 = params[idx : idx + n_xy]
            self._apply_xy_layer(list(xy2))
            idx += n_xy

        # k-Deloc
        if n_k > 0:
            kappas = params[idx : idx + n_k]
            self._apply_k_deloc(list(kappas))
            idx += n_k

        # NN booster (single angle)
        if self.M > 1:
            lam = params[idx]; idx += 1
            self._apply_nn_booster(lam=lam)
        else:
            idx += 1 if (self.M >= 0) else 0

        # PH(2)
        if n_bins > 0:
            ph2 = params[idx : idx + n_bins]
            self._apply_ph_layer(list(ph2))
            idx += n_bins

        # No measurements here.
