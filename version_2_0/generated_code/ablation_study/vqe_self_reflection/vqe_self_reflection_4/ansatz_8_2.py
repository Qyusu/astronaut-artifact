from typing import Optional, List, Tuple, Dict, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DistanceBinnedDualMatchingSandwichesMinimalGaussianInputLowRankGeminalRefined(BaseVQEAnsatz):
    """Distance-Binned Dual-Matching Sandwiches + Minimal-Gaussian Input + Low-Rank Geminal Transfer (Refined)

    - Constant-depth motif using two disjoint matchings per distance bin (d=1,2,>=3) with shared angles.
    - Uses spin-adapted OrbitalRotation (Givens) and diagonal ZZ Jastrow terms.
    - Includes rank-3 global density coupling, optional pair-hop, low-rank geminal (r<=2),
      a single brickwork pass for distances 1..4, and sparse disjoint ring-exchange.

    Hyperparameters default to robust values inferred from the active space size.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        include_ring: bool = True,
        include_pair: bool = True,
        auto_r: bool = True,
        r_gem: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Active space info (only via allowed getters)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_so = self.hamiltonian.get_spin_orbitals()
        self.n_e = self.hamiltonian.get_electrons()
        self.n_spatial = max(1, self.n_so // 2)
        self.n_occ_spatial = min(self.n_spatial, (self.n_e + 1) // 2)

        # Map logical wire indices to the device's wire labels to avoid WireError
        self._dev_wires: List = self._get_device_wires_list()

        # Layer count: L = min(4, ceil(N_active/8)); dual-sandwich layers use indices 2..L => L_dual = max(0, L-1)
        if L is None:
            self.L = min(4, max(1, math.ceil(self.n_spatial / 8)))
        else:
            self.L = max(1, L)
        self.L_dual = max(0, self.L - 1)

        # Geminal rank (auto selection, limited to <=2)
        if auto_r:
            rg = 1 if (self.n_spatial >= 2 and (self.n_spatial - self.n_occ_spatial) >= 1) else 0
            self.r_gem = min(2, rg)
        else:
            rg = 0 if r_gem is None else int(r_gem)
            self.r_gem = max(0, min(2, rg))

        self.include_ring = bool(include_ring)
        self.include_pair = bool(include_pair)

        # Precompute HF reference state in interleaved spin ordering [a0,b0,a1,b1,...]
        self.hf_state = self._build_hf_state()

        # Precompute distance bins and two disjoint matchings per bin
        self.active_bins, self.bin_edges, self.bin_matchings = self._build_bins_and_matchings(self.n_spatial)

        # Rank-3 global density vectors v^(t) on spatial orbitals (normalized)
        self.vectors_rank3 = self._build_rank3_vectors()

        # Parameter count (shared angles per motif; constant per bin/distance)
        self.n_params = 0
        m = self.n_spatial

        # U_G^{min}: seed on d=1 and (if available) d=2
        if m >= 2:
            self.n_params += 1  # theta_g1
        if m >= 3:
            self.n_params += 1  # theta_g2

        # U_L1_full: per existing bin b in {d1,d2,d3p}: theta_A_b, lambda_b, theta_B_b
        for b in self.active_bins:
            self.n_params += 3

        # U_BW^{(1..4)}: one angle per distance if exists
        for k in range(1, 5):
            if m >= 1 + k:
                self.n_params += 1

        # U_rank3: three scalars
        self.n_params += 3

        # U_pair: single frontier pair-hop
        if self.include_pair and (self.n_occ_spatial >= 1) and (m - self.n_occ_spatial >= 1):
            self.n_params += 1
            self._use_pair = True
        else:
            self._use_pair = False

        # U_PD^{stir}: per bin (epsilon_b, lambda_stir_b)
        for _ in self.active_bins:
            self.n_params += 2

        # U_gem^{(r)}: r parameters
        if self.r_gem > 0:
            self.n_params += self.r_gem

        # U_ring: one shared angle if enough orbitals
        if self.include_ring and m >= 4:
            self.n_params += 1
            self._use_ring = True
        else:
            self._use_ring = False

        # U_bridges: one long-range exchange angle if d>=3 bin exists
        if "d3p" in self.active_bins:
            self.n_params += 1
            self._use_bridges = True
        else:
            self._use_bridges = False

        # Dual-matching sandwiches for layers 2..L: per layer and per bin (theta_A, lambda, theta_B)
        if self.L_dual > 0:
            self.n_params += 3 * len(self.active_bins) * self.L_dual

    # -------------------------- helpers --------------------------
    def _get_device_wires_list(self) -> List:
        # Prefer underlying PennyLane device wires if present
        for attr in ("qml_device", "dev", "device", "_device"):
            d = getattr(self.device, attr, None)
            if d is not None:
                w = getattr(d, "wires", None)
                if w is not None:
                    try:
                        return list(w)
                    except Exception:
                        pass
                nw = getattr(d, "num_wires", None)
                if isinstance(nw, int) and nw > 0:
                    return list(range(nw))
        # Fall back to wrapper wires
        if hasattr(self.device, "wires") and self.device.wires is not None:
            try:
                return list(self.device.wires)
            except Exception:
                pass
        # As a last resort, use reported qubit count
        if hasattr(self.device, "num_wires") and isinstance(self.device.num_wires, int) and self.device.num_wires > 0:
            return list(range(self.device.num_wires))
        return list(range(self.n_qubits))

    def _w(self, i: int):
        # map logical wire index to a valid device wire label without wraparound
        if 0 <= i < len(self._dev_wires):
            return self._dev_wires[i]
        return i

    def _build_hf_state(self) -> List[int]:
        bits = [0] * self.n_qubits
        e_left = self.n_e
        for p in range(self.n_spatial):
            if e_left <= 0:
                break
            bits[2 * p] = 1
            e_left -= 1
            if e_left <= 0:
                break
            bits[2 * p + 1] = 1
            e_left -= 1
        return bits

    def _norm(self, vec: List[float]) -> List[float]:
        s = math.sqrt(sum(x * x for x in vec)) if vec else 1.0
        if s == 0:
            return vec
        return [x / s for x in vec]

    def _build_rank3_vectors(self) -> List[List[float]]:
        m = self.n_spatial
        if m <= 0:
            return [[1.0], [1.0], [1.0]]
        v0 = self._norm([1.0] * m)
        v1 = self._norm([1.0 if (i % 2 == 0) else -1.0 for i in range(m)])
        v2 = [1.0 if i < self.n_occ_spatial else -1.0 for i in range(m)]
        v2 = self._norm(v2)
        return [v0, v1, v2]

    def _orbital_wires(self, p: int, q: int) -> List[int]:
        # Interleaved spin wires for two spatial orbitals p and q
        return [self._w(2 * p), self._w(2 * p + 1), self._w(2 * q), self._w(2 * q + 1)]

    def _apply_orbital_rotation_sweep(self, phi: float, edges: List[Tuple[int, int]]) -> None:
        for (p, q) in edges:
            qml.OrbitalRotation(phi=phi, wires=self._orbital_wires(p, q))

    def _apply_jastrow_edges(self, lam: float, edges: List[Tuple[int, int]]) -> None:
        if lam == 0.0:
            return
        for (p, q) in edges:
            pa, pb = 2 * p, 2 * p + 1
            qa, qb = 2 * q, 2 * q + 1
            qml.IsingZZ(phi=lam, wires=[self._w(pa), self._w(qa)])
            qml.IsingZZ(phi=lam, wires=[self._w(pa), self._w(qb)])
            qml.IsingZZ(phi=lam, wires=[self._w(pb), self._w(qa)])
            qml.IsingZZ(phi=lam, wires=[self._w(pb), self._w(qb)])

    def _edges_distance_all(self, m: int, k: int) -> List[Tuple[int, int]]:
        return [(i, i + k) for i in range(0, m - k)] if k >= 1 else []

    def _edges_distance_matching(self, m: int, k: int) -> List[Tuple[int, int]]:
        # Single non-overlapping sweep: step by 2 to avoid conflicts
        return [(i, i + k) for i in range(0, m - k, 2)] if k >= 1 else []

    def _greedy_matching(self, edges: List[Tuple[int, int]], m: int) -> List[Tuple[int, int]]:
        used = [False] * m
        sel: List[Tuple[int, int]] = []
        for (u, v) in edges:
            if not used[u] and not used[v]:
                sel.append((u, v))
                used[u] = True
                used[v] = True
        return sel

    def _two_disjoint_matchings(self, edges: List[Tuple[int, int]], m: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        e_sorted = sorted(edges, key=lambda e: (abs(e[0] - e[1]), e[0]))
        M1 = self._greedy_matching(e_sorted, m)
        e2 = [e for e in e_sorted if e not in M1]
        M2 = self._greedy_matching(e2, m)
        return M1, M2

    def _build_bins_and_matchings(self, m: int) -> Tuple[List[str], Dict[str, List[Tuple[int, int]]], Dict[str, Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]]]:
        edges_d1 = [(i, i + 1) for i in range(0, max(0, m - 1))]
        edges_d2 = [(i, i + 2) for i in range(0, max(0, m - 2))]
        edges_d3p: List[Tuple[int, int]] = []
        for i in range(m):
            for j in range(i + 3, m):
                edges_d3p.append((i, j))
        bin_edges: Dict[str, List[Tuple[int, int]]] = {}
        bin_matchings: Dict[str, Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]] = {}
        active_bins: List[str] = []
        if len(edges_d1) > 0:
            bin_edges["d1"] = edges_d1
            bin_matchings["d1"] = self._two_disjoint_matchings(edges_d1, m)
            active_bins.append("d1")
        if len(edges_d2) > 0:
            bin_edges["d2"] = edges_d2
            bin_matchings["d2"] = self._two_disjoint_matchings(edges_d2, m)
            active_bins.append("d2")
        if len(edges_d3p) > 0:
            bin_edges["d3p"] = edges_d3p
            bin_matchings["d3p"] = self._two_disjoint_matchings(edges_d3p, m)
            active_bins.append("d3p")
        return active_bins, bin_edges, bin_matchings

    def _apply_rank3_global_density(self, lambdas: List[float]) -> None:
        # Compile diagonal global densities via intra-orbital ZZ and bin-based ZZ couplings
        m = self.n_spatial
        if m <= 0:
            return
        v0, v1, v2 = self.vectors_rank3
        vecs = [v0, v1, v2]
        for t in range(3):
            lam_t = float(lambdas[t])
            if lam_t == 0.0:
                continue
            v = vecs[t]
            # Intra-orbital ZZ (alpha-beta) with weight v_p^2
            for p in range(m):
                wt = lam_t * (v[p] * v[p])
                if wt != 0.0:
                    qml.IsingZZ(phi=wt, wires=[self._w(2 * p), self._w(2 * p + 1)])
            # Inter-orbital ZZ scheduled on bin matchings, weighted by v_p v_q
            for b in self.active_bins:
                M1, M2 = self.bin_matchings[b]
                for (p, q) in (M1 + M2):
                    w = lam_t * (v[p] * v[q])
                    if w == 0.0:
                        continue
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q, 2 * q + 1
                    qml.IsingZZ(phi=w, wires=[self._w(pa), self._w(qa)])
                    qml.IsingZZ(phi=w, wires=[self._w(pa), self._w(qb)])
                    qml.IsingZZ(phi=w, wires=[self._w(pb), self._w(qa)])
                    qml.IsingZZ(phi=w, wires=[self._w(pb), self._w(qb)])

    def _apply_geminal(self, kappas: List[float]) -> None:
        # Low-rank geminal via singlet-preserving double excitations on frontier pairs
        if self.r_gem <= 0:
            return
        m = self.n_spatial
        i0 = self.n_occ_spatial - 1
        a0 = self.n_occ_spatial
        pairs: List[Tuple[int, int]] = []
        if i0 >= 0 and a0 < m:
            pairs.append((i0, a0))
        if self.r_gem >= 2 and (i0 - 1) >= 0 and (a0 + 1) < m:
            pairs.append((i0 - 1, a0 + 1))
        for s, (i, a) in enumerate(pairs):
            if s >= len(kappas):
                break
            ia, ib, aa, ab = 2 * i, 2 * i + 1, 2 * a, 2 * a + 1
            qml.DoubleExcitation(phi=float(kappas[s]), wires=[self._w(ia), self._w(ib), self._w(aa), self._w(ab)])

    def _apply_ring_exchange(self, zeta: float) -> None:
        # Disjoint 4-site rings over spatial orbitals (p,p+1,p+2,p+3)
        # Implemented via IsingXY sweeps on alpha/beta chains.
        m = self.n_spatial
        if m < 4:
            return
        for p in range(0, m - 3, 4):
            a, b, c, d = p, p + 1, p + 2, p + 3
            # (a,b) and (c,d)
            for w0, w1 in [(2 * a, 2 * b), (2 * a + 1, 2 * b + 1), (2 * c, 2 * d), (2 * c + 1, 2 * d + 1)]:
                qml.IsingXY(phi=zeta, wires=[self._w(w0), self._w(w1)])
            # then (b,c)
            for w0, w1 in [(2 * b, 2 * c), (2 * b + 1, 2 * c + 1)]:
                qml.IsingXY(phi=-zeta, wires=[self._w(w0), self._w(w1)])

    # -------------------------- circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit with shared parameters per distance bin and per motif.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Prepare HF reference
        qml.BasisEmbedding(features=self.hf_state, wires=[self._w(i) for i in range(self.n_qubits)])

        m = self.n_spatial
        idx = 0

        # U_G^{min}: short Givens seed on d=1 and d=2
        if m >= 2:
            theta_g1 = float(params[idx]); idx += 1
            M1_d1, M2_d1 = self.bin_matchings.get("d1", ([], []))
            self._apply_orbital_rotation_sweep(phi=theta_g1, edges=M1_d1)
            self._apply_orbital_rotation_sweep(phi=theta_g1, edges=M2_d1)
        if m >= 3:
            theta_g2 = float(params[idx]); idx += 1
            M1_d2, M2_d2 = self.bin_matchings.get("d2", ([], []))
            self._apply_orbital_rotation_sweep(phi=theta_g2, edges=M1_d2)
            self._apply_orbital_rotation_sweep(phi=theta_g2, edges=M2_d2)

        # U_L1_full: per bin (theta_A, lambda, theta_B)
        for b in self.active_bins:
            theta_A = float(params[idx]); idx += 1
            lam_b = float(params[idx]); idx += 1
            theta_B = float(params[idx]); idx += 1
            M1, M2 = self.bin_matchings[b]
            self._apply_orbital_rotation_sweep(phi=theta_A, edges=M1)
            # Jastrow on both matchings
            self._apply_jastrow_edges(lam=lam_b, edges=M1)
            self._apply_jastrow_edges(lam=lam_b, edges=M2)
            self._apply_orbital_rotation_sweep(phi=theta_B, edges=M2)

        # U_BW^{(1..4)}: one sweep per distance
        for k in range(1, 5):
            if m >= 1 + k:
                theta_k = float(params[idx]); idx += 1
                edges_k = self._edges_distance_matching(m, k)
                self._apply_orbital_rotation_sweep(phi=theta_k, edges=edges_k)

        # U_rank3: global density Jastrow
        lam_rank0 = float(params[idx]); idx += 1
        lam_rank1 = float(params[idx]); idx += 1
        lam_rank2 = float(params[idx]); idx += 1
        self._apply_rank3_global_density(lambdas=[lam_rank0, lam_rank1, lam_rank2])

        # U_pair: frontier singlet pair-hop
        if self._use_pair:
            kappa_pair = float(params[idx]); idx += 1
            i = self.n_occ_spatial - 1
            a = self.n_occ_spatial
            ia, ib, aa, ab = 2 * i, 2 * i + 1, 2 * a, 2 * a + 1
            qml.DoubleExcitation(phi=kappa_pair, wires=[self._w(ia), self._w(ib), self._w(aa), self._w(ab)])

        # U_PD^{stir}: per bin wrap (epsilon_b, lambda_stir_b)
        for b in self.active_bins:
            eps_b = float(params[idx]); idx += 1
            lam_stir = float(params[idx]); idx += 1
            M1, _M2 = self.bin_matchings[b]
            self._apply_orbital_rotation_sweep(phi=eps_b, edges=M1)
            self._apply_jastrow_edges(lam=lam_stir, edges=self.bin_edges[b])
            self._apply_orbital_rotation_sweep(phi=-eps_b, edges=M1)

        # U_gem^{(r)}: low-rank geminal transfers
        if self.r_gem > 0:
            kappas: List[float] = []
            for _ in range(self.r_gem):
                kappas.append(float(params[idx])); idx += 1
            self._apply_geminal(kappas=kappas)

        # U_ring: sparse disjoint ring exchange
        if self._use_ring:
            zeta = float(params[idx]); idx += 1
            self._apply_ring_exchange(zeta=zeta)

        # U_bridges: long-range exchange on a single matching in d>=3
        if self._use_bridges:
            theta_bridge = float(params[idx]); idx += 1
            M1_d3p, _M2_d3p = self.bin_matchings["d3p"]
            self._apply_orbital_rotation_sweep(phi=theta_bridge, edges=M1_d3p)

        # Dual-matching sandwiches for layers 2..L
        for _layer in range(self.L_dual):
            for b in self.active_bins:
                theta_A = float(params[idx]); idx += 1
                lam_b = float(params[idx]); idx += 1
                theta_B = float(params[idx]); idx += 1
                M1, M2 = self.bin_matchings[b]
                self._apply_orbital_rotation_sweep(phi=theta_A, edges=M1)
                self._apply_jastrow_edges(lam=lam_b, edges=M1)
                self._apply_jastrow_edges(lam=lam_b, edges=M2)
                self._apply_orbital_rotation_sweep(phi=theta_B, edges=M2)

        return
