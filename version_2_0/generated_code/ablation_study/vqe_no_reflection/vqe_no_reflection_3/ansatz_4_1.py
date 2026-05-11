from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil, floor, log2


class DB_lrJc_2PH(BaseVQEAnsatz):
    """FLO-2XY-lrJ + Jcorr + 2×PH + k-Deloc (DB-lrJc-2PH) ansatz.

    Layer order:
        U_pair^(2) • U_k-Deloc • U_XY^(2) • U_J^corr • U_J^lr • U_pair^(1) • U_XY^(1) • U_FLO • |HF>

    Hyperparameters default to size- and system-agnostic choices; edges are constructed
    from spatial-orbital index geometry (ring-like) with degree caps for O(M) parameters.

    Mapping option is provided for semantics; the circuit is built from native qubit gates
    (particle-conserving XY/DoubleExc and ZZ-Jastrow), and is device-agnostic.

    Args:
        device: execution device (provided by framework)
        hamiltonian: MolecularHamiltonian instance
        mapping (str, optional): 'bk' (default) or 'jw'; informational only for now
        s_flo (Optional[int], optional): number of virtuals per occupied in FLO screening;
            default set to min(3, ceil(log2(M))).
        delta_flo (int, optional): degree cap per node for FLO edges. Default 3.
        delta_main (int, optional): degree cap per node for main XY graph O*. Default 3.
        delta_j (int, optional): degree cap per node for Jastrow graphs. Default 3.
        delta_pair (int, optional): degree cap per node (matching) for PH bins. Default 1.
        tau_pair (float, optional): screening threshold (informational). Default 0.2.
        kcorr (Optional[int], optional): number of corrective Jastrow pairs; default ceil(0.5*M).
        use_active_space (bool, optional): use active space sizes if available. Default True.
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
        kcorr: Optional[int] = None,
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes via allowed API only
        n_spin = (
            self.hamiltonian.get_active_spin_orbitals()
            if use_active_space
            else self.hamiltonian.get_spin_orbitals()
        )
        if n_spin is None or n_spin <= 0:
            # Fallback to minimum qubits if active info is unavailable
            n_spin = self.hamiltonian.get_spin_orbitals()
        if n_spin is None or n_spin <= 0:
            n_spin = self.hamiltonian.get_n_qubits()

        self.n_qubits = int(n_spin)
        self.M = int(self.n_qubits // 2)  # number of spatial orbitals

        # electron count
        nelec = (
            self.hamiltonian.get_active_electrons() if use_active_space else self.hamiltonian.get_electrons()
        )
        if nelec is None or nelec <= 0:
            nelec = self.hamiltonian.get_electrons()
        self.nelec = int(nelec)
        self.n_occ_spatial = max(0, min(self.M, self.nelec // 2))

        # hyperparameters with size-aware defaults
        self.mapping = mapping.lower()
        self.delta_flo = int(delta_flo)
        self.delta_main = int(delta_main)
        self.delta_j = int(delta_j)
        self.delta_pair = int(delta_pair)
        self.tau_pair = float(tau_pair)
        self.s_flo = int(s_flo) if s_flo is not None else max(1, min(3, ceil(max(1.0, log2(self.M)))))
        self.kcorr = int(kcorr) if kcorr is not None else max(1, ceil(0.5 * self.M))

        # Precompute graph structures
        # Spatial-to-spin wire map: p -> (alpha=2p, beta=2p+1)
        def a(p: int) -> int:
            return 2 * p

        def b(p: int) -> int:
            return 2 * p + 1

        self._wa = a
        self._wb = b

        # 1) FLO edges: screened occ-vir pairs with degree caps
        self.flo_edges: List[Tuple[int, int]] = self._build_flo_edges()

        # 2) Main XY graph O*: degree-capped ring + next-nearest etc.
        self.xy_edges: List[Tuple[int, int]] = self._build_degree_capped_ring(self.delta_main)

        # 4) Low-rank Jastrow graph J*: degree-capped ring-like
        self.j_lr_edges: List[Tuple[int, int]] = self._build_degree_capped_ring(self.delta_j)

        # 5) Corrective sparse Jastrow Jcorr*: additional edges not in J*, up to kcorr
        self.j_corr_edges: List[Tuple[int, int]] = self._build_jcorr_edges(max_pairs=self.kcorr)

        # 3,8) Pair-hopping bins: distances {1,2,4,...}
        self.ph_bins: List[int] = self._build_bins()
        self.ph_pairs_by_bin: Dict[int, List[Tuple[int, int]]] = {
            d: self._build_ph_pairs_for_bin(d) for d in self.ph_bins
        }

        # 7) k-Deloc levels: butterfly mixing distances {1,2,4,...}
        self.kdeloc_levels: List[int] = [d for d in self.ph_bins]  # reuse same distances

        # Count parameters
        n_flo = len(self.flo_edges)
        n_xy = len(self.xy_edges)
        n_mu_nu = 2 * self.M  # mu_p and nu_p
        n_jcorr = 2 * len(self.j_corr_edges)  # delta_zeta per pair + delta_xi per pair
        n_ph = 2 * len(self.ph_bins)  # per bin per layer (two layers)
        n_kdeloc = len(self.kdeloc_levels)

        self.n_params = n_flo + 2 * n_xy + n_mu_nu + n_jcorr + n_kdeloc + n_ph

    def _build_flo_edges(self) -> List[Tuple[int, int]]:
        # Build screened occ-vir pairs by proximity with degree caps
        occs = list(range(self.n_occ_spatial))
        virs = list(range(self.n_occ_spatial, self.M))
        deg_occ = {i: 0 for i in occs}
        deg_vir = {a: 0 for a in virs}
        edges: List[Tuple[int, int]] = []
        if not occs or not virs:
            return edges
        for i in occs:
            # choose up to s_flo virtuals biased to near indices
            chosen = 0
            # candidate virtuals sorted by |a - i| then by a
            cand = sorted(virs, key=lambda x: (abs(x - i), x))
            for a in cand:
                if deg_occ[i] >= self.delta_flo:
                    break
                if deg_vir[a] >= self.delta_flo:
                    continue
                edges.append((i, a))
                deg_occ[i] += 1
                deg_vir[a] += 1
                chosen += 1
                if chosen >= self.s_flo:
                    break
        return edges

    def _build_degree_capped_ring(self, degree_cap: int) -> List[Tuple[int, int]]:
        # Construct edges with increasing distances while respecting degree cap per node
        deg = {p: 0 for p in range(self.M)}
        edges: List[Tuple[int, int]] = []
        # iterate distances 1,2,3,... until no additions possible
        for d in range(1, self.M):
            added_any = False
            for p in range(self.M - d):
                q = p + d
                if deg[p] >= degree_cap or deg[q] >= degree_cap:
                    continue
                edges.append((p, q))
                deg[p] += 1
                deg[q] += 1
                added_any = True
            if not added_any:
                break
        return edges

    def _build_jcorr_edges(self, max_pairs: int) -> List[Tuple[int, int]]:
        # Start from edges not in j_lr_edges, prefer larger distances, with degree cap delta_j
        base_set = set(self.j_lr_edges)
        deg = {p: 0 for p in range(self.M)}
        # initialize degrees from base graph
        for (p, q) in base_set:
            deg[p] += 0  # keep for completeness
            deg[q] += 0
        edges: List[Tuple[int, int]] = []
        if self.M <= 1 or max_pairs <= 0:
            return edges
        candidates: List[Tuple[int, int, int]] = []  # (dist, p, q)
        for p in range(self.M):
            for q in range(p + 1, self.M):
                if (p, q) in base_set:
                    continue
                candidates.append((q - p, p, q))
        # prefer larger distances, then smaller p
        candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
        for _, p, q in candidates:
            if len(edges) >= max_pairs:
                break
            if deg[p] >= self.delta_j or deg[q] >= self.delta_j:
                continue
            edges.append((p, q))
            deg[p] += 1
            deg[q] += 1
        return edges

    def _build_bins(self) -> List[int]:
        # D_PH distances: powers of two up to M-1
        bins: List[int] = []
        d = 1
        while d < self.M:
            bins.append(d)
            d *= 2
        return bins

    def _build_ph_pairs_for_bin(self, dist: int) -> List[Tuple[int, int]]:
        # Greedy matching with degree cap per node (delta_pair)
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

    def _apply_xy_layer(self, thetas: List[float]) -> None:
        # Apply spin-paired XY via SingleExcitation on alpha and beta for each spatial edge
        for angle, (p, q) in zip(thetas, self.xy_edges):
            qml.SingleExcitation(phi=angle, wires=[self._wa(p), self._wa(q)])
            qml.SingleExcitation(phi=angle, wires=[self._wb(p), self._wb(q)])

    def _apply_flo_layer(self, thetas: List[float]) -> None:
        # Apply FLO single-excitation rotations on screened occ-vir edges, spin paired
        for angle, (i, a) in zip(thetas, self.flo_edges):
            qml.SingleExcitation(phi=angle, wires=[self._wa(i), self._wa(a)])
            qml.SingleExcitation(phi=angle, wires=[self._wb(i), self._wb(a)])

    def _apply_ph_layer(self, etas_by_bin: List[float]) -> None:
        # Apply singlet pair-hopping with one angle per bin distance
        for eta, d in zip(etas_by_bin, self.ph_bins):
            for (p, q) in self.ph_pairs_by_bin.get(d, []):
                # S_p^† S_q + h.c. as a double excitation between (qα,qβ) and (pα,pβ)
                qml.FermionicDoubleExcitation(
                    weight=eta,
                    wires1=[self._wb(q), self._wa(q)],
                    wires2=[self._wb(p), self._wa(p)],
                )

    def _apply_jastrow_lr(self, mu: List[float], nu: List[float]) -> None:
        # Low-rank Jastrow using ZZ entanglers; combine (mu_p+mu_q) and (nu_p+nu_q)
        for (p, q) in self.j_lr_edges:
            mu_sum = mu[p] + mu[q]
            nu_sum = nu[p] + nu[q]
            # charge Jastrow approx: distribute over four spin pairs
            phi_c = 0.5 * mu_sum
            # spin Jastrow approx: same-spin positive, cross-spin negative
            phi_s = 0.5 * nu_sum
            # same spin
            qml.IsingZZ(phi=phi_c + phi_s, wires=[self._wa(p), self._wa(q)])
            qml.IsingZZ(phi=phi_c + phi_s, wires=[self._wb(p), self._wb(q)])
            # cross spin
            qml.IsingZZ(phi=phi_c - phi_s, wires=[self._wa(p), self._wb(q)])
            qml.IsingZZ(phi=phi_c - phi_s, wires=[self._wb(p), self._wa(q)])

    def _apply_jastrow_corr(self, dz: List[float], dx: List[float]) -> None:
        # Corrective sparse Jastrow with per-pair deltas
        for (angle_z, angle_x), (p, q) in zip(zip(dz, dx), self.j_corr_edges):
            # same-spin ZZ with +delta_x, cross with -delta_x, all with +delta_z baseline
            phi_c = angle_z
            phi_s = angle_x
            qml.IsingZZ(phi=phi_c + phi_s, wires=[self._wa(p), self._wa(q)])
            qml.IsingZZ(phi=phi_c + phi_s, wires=[self._wb(p), self._wb(q)])
            qml.IsingZZ(phi=phi_c - phi_s, wires=[self._wa(p), self._wb(q)])
            qml.IsingZZ(phi=phi_c - phi_s, wires=[self._wb(p), self._wa(q)])

    def _apply_k_deloc(self, kappas: List[float]) -> None:
        # Butterfly-like delocalizer with tied angles by distance 2^l, spin paired
        for kappa, dist in zip(kappas, self.kdeloc_levels):
            for p in range(self.M - dist):
                q = p + dist
                qml.SingleExcitation(phi=kappa, wires=[self._wa(p), self._wa(q)])
                qml.SingleExcitation(phi=kappa, wires=[self._wb(p), self._wb(q)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DB-lrJc-2PH ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
                Ordering:
                  [ FLO | XY(1) | PH(1) bins | mu(0..M-1) | nu(0..M-1) | Jcorr_zeta (pairs) |
                    Jcorr_xi (pairs) | XY(2) | k-Deloc levels | PH(2) bins ]
        """
        # Prepare |HF> in spin-orbital order (1α,1β,...)
        for w in range(min(self.nelec, self.n_qubits)):
            qml.X(wires=w)

        idx = 0
        # FLO
        n_flo = len(self.flo_edges)
        if n_flo > 0:
            flo_thetas = params[idx : idx + n_flo]
            self._apply_flo_layer(list(flo_thetas))
            idx += n_flo

        # XY layer 1
        n_xy = len(self.xy_edges)
        if n_xy > 0:
            xy1 = params[idx : idx + n_xy]
            self._apply_xy_layer(list(xy1))
            idx += n_xy

        # Pair-hopping layer 1 (per bin)
        n_bins = len(self.ph_bins)
        if n_bins > 0:
            ph1 = params[idx : idx + n_bins]
            self._apply_ph_layer(list(ph1))
            idx += n_bins

        # Low-rank Jastrow (mu, nu)
        if self.M > 0:
            mu = params[idx : idx + self.M]
            idx += self.M
            nu = params[idx : idx + self.M]
            idx += self.M
            self._apply_jastrow_lr(list(mu), list(nu))

        # Corrective Jastrow (delta_zeta, delta_xi)
        n_jc_pairs = len(self.j_corr_edges)
        if n_jc_pairs > 0:
            dz = params[idx : idx + n_jc_pairs]
            idx += n_jc_pairs
            dx = params[idx : idx + n_jc_pairs]
            idx += n_jc_pairs
            self._apply_jastrow_corr(list(dz), list(dx))

        # XY layer 2
        if n_xy > 0:
            xy2 = params[idx : idx + n_xy]
            self._apply_xy_layer(list(xy2))
            idx += n_xy

        # k-Deloc
        n_k = len(self.kdeloc_levels)
        if n_k > 0:
            kappas = params[idx : idx + n_k]
            self._apply_k_deloc(list(kappas))
            idx += n_k

        # Pair-hopping layer 2
        if n_bins > 0:
            ph2 = params[idx : idx + n_bins]
            self._apply_ph_layer(list(ph2))
            idx += n_bins

        # End of circuit; no measurements here.
