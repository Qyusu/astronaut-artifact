from typing import List, Tuple, Dict, Optional, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JPGCRUXDCurv(BaseVQEAnsatz):
    """S2-BE-2J-PG-CRU-XDCurv ansatz with paired-Givens mixers, PT echo, Jastrow (CRU/direct),
    cross-diagonal curvature and optional twist. Designed to scale with problem size.

    Layer order:
      mixA -> PT(kappa) -> Jastrow_1 (m ranks, CRU/hybrid) -> PT(-lambda_echo*kappa)
      -> mixB -> exp(-i zeta sum_p (N_p-1)^2) -> cross-diagonal curvature (chi clusters)
      -> [twist] -> Jastrow_2 (m ranks) -> [twist]^dagger

    Notes:
      - N_p = (2 - Z_{pα} - Z_{pβ})/2 under JW mapping (spin-orbital wires: 2p,2p+1)
      - Jastrow direct compilation uses only RZ and IsingZZ (diagonal in Z)
      - Hybrid fallback: top r_cru ranks as direct; remaining ranks are sparse pairwise (limited degree)

    Args:
        device: Backend device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int): number of repeating layers L. Default 2
        ranks (int): number of Jastrow ranks m. Default 2
        r_cru (int): number of ranks compiled in direct (CRU-like) mode; the rest use sparse pairwise. Default 1
        u_vectors (Optional[np.ndarray]): optional shape (ranks, M_spatial) or (M_spatial,) for custom factors. Default None
        pt_range (int): spatial range for PT pairs (|p-q|<=pt_range). Default 1
        lambda_echo (float): echo attenuation for PT(-lambda_echo*kappa). Default 0.5
        use_twist (bool): include twist around second Jastrow bank. Default True
        jastrow_mode (str): 'hybrid'|'direct'|'sparse'. Default 'hybrid'
        sparse_degree (int): max inter-orbital neighbors per orbital used in sparse Jastrow. Default 4
        cross_clusters (int): number of chi clusters for cross-diagonal curvature. Default 2
        cross_pairs_per_cluster (int): number of (p,q) pairs per cluster. Default None -> 2*M_spatial//cross_clusters (at least 1)
        pair_threshold (float): threshold for dropping tiny ZZ couplings. Default 1e-6
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        ranks: int = 2,
        r_cru: int = 1,
        u_vectors: Optional[np.ndarray] = None,
        pt_range: int = 1,
        lambda_echo: float = 0.5,
        use_twist: bool = True,
        jastrow_mode: str = "hybrid",
        sparse_degree: int = 4,
        cross_clusters: int = 2,
        cross_pairs_per_cluster: Optional[int] = None,
        pair_threshold: float = 1e-6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # If spin-orbitals are exposed, only align when it does not exceed get_n_qubits()
        if hasattr(self.hamiltonian, "get_spin_orbitals"):
            try:
                so = int(self.hamiltonian.get_spin_orbitals())
                if 0 < so <= self.n_qubits:
                    self.n_qubits = so
            except Exception:
                pass
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Hyperparameters
        self.layers: int = int(max(1, layers))
        self.ranks: int = int(max(1, ranks))
        self.r_cru: int = int(max(0, min(r_cru, self.ranks)))
        self.pt_range: int = int(max(0, min(pt_range, max(0, self.n_spatial - 1))))
        self.lambda_echo: float = float(lambda_echo)
        self.use_twist: bool = bool(use_twist)
        self.jastrow_mode: str = jastrow_mode
        self.sparse_degree: int = int(max(0, sparse_degree))
        self.cross_clusters: int = int(max(0, cross_clusters))
        self.pair_threshold: float = float(pair_threshold)

        # Build u-vectors (defaults deterministic, accuracy-oriented)
        self.u_vectors: np.ndarray = self._init_u_vectors(u_vectors)

        # Precompute pair lists for mixers and PT
        self.mixA_pairs: List[Tuple[int, int]] = self._build_mixA_pairs()
        self.mixB_pairs: List[Tuple[int, int]] = self._build_mixB_pairs()
        self.pt_pairs: List[Tuple[int, int]] = self._build_pt_pairs()

        # Cross-diagonal curvature pairs clustered
        self.cross_clusters = int(max(0, min(self.cross_clusters, (self.n_spatial * (self.n_spatial - 1)) // 2 if self.n_spatial > 1 else 0)))
        self.cross_pairs_by_cluster: List[List[Tuple[int, int, float]]] = []  # (p,q,weight)
        if self.cross_clusters > 0 and self.ranks >= 2 and self.n_spatial > 1:
            cross_pairs_all = self._rank_cross_pairs()
            if cross_pairs_per_cluster is None:
                per = max(1, (2 * self.n_spatial) // max(1, self.cross_clusters))
            else:
                per = int(max(1, cross_pairs_per_cluster))
            K = min(len(cross_pairs_all), self.cross_clusters * per)
            selected = cross_pairs_all[:K]
            # Partition sequentially into clusters
            for c in range(self.cross_clusters):
                start = c * per
                end = min((c + 1) * per, K)
                self.cross_pairs_by_cluster.append(selected[start:end])
        else:
            self.cross_pairs_by_cluster = []
            self.cross_clusters = 0

        # Parameter counts per layer
        self._per_layer_counts = self._count_params_per_layer()
        self.n_params: int = self.layers * self._per_layer_counts["total"]

    # -------------------- Initialization helpers --------------------
    def _init_u_vectors(self, u_vectors: Optional[np.ndarray]) -> np.ndarray:
        M = self.n_spatial
        if u_vectors is not None:
            arr = np.array(u_vectors, dtype=float)
            if arr.ndim == 1:
                arr = np.tile(arr, (self.ranks, 1))
            # fit ranks
            if arr.shape[0] != self.ranks:
                if arr.shape[0] < self.ranks:
                    reps = int(np.ceil(self.ranks / arr.shape[0]))
                    arr = np.tile(arr, (reps, 1))[: self.ranks]
                else:
                    arr = arr[: self.ranks]
            # fit M
            if arr.shape[1] != M:
                vecs = []
                for k in range(self.ranks):
                    v = np.array(arr[k], dtype=float).reshape(-1)
                    if v.size < M:
                        reps = int(np.ceil(M / max(1, v.size)))
                        v = np.tile(v, reps)[:M]
                    else:
                        v = v[:M]
                    vecs.append(v)
                arr = np.vstack(vecs)
        else:
            # Deterministic defaults from electrons for strong initial accuracy
            n_el = int(self.hamiltonian.get_electrons())
            doubly = min(M, n_el // 2)
            singly = 1 if (n_el % 2 == 1 and doubly < M) else 0
            u1 = np.ones(M, dtype=float)  # uniform density mode
            # Initialize with -1 to avoid uninitialized entries
            u2 = np.full(M, -1.0, dtype=float)  # HF occupancy deviation
            if M > 0:
                if doubly > 0:
                    u2[:doubly] = 1.0
                if singly == 1 and doubly < M:
                    u2[doubly] = 0.0
            base = [u1]
            if self.ranks >= 2:
                base.append(u2)
            for k in range(2, self.ranks):
                base.append(np.cos(np.linspace(0, np.pi, M))) if (k % 2 == 0) else base.append(-u2)
            arr = np.vstack(base[: self.ranks])
        # Normalize to ||u|| ~ sqrt(M) to keep angles moderate
        for k in range(arr.shape[0]):
            norm = float(np.linalg.norm(arr[k]))
            if norm > 0:
                arr[k] = arr[k] * (np.sqrt(M) / norm)
        return arr

    def _build_mixA_pairs(self) -> List[Tuple[int, int]]:
        # Intra-spatial spin pair (alpha-beta) per orbital
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            a = 2 * p
            b = a + 1
            if b < self.n_qubits:
                pairs.append((a, b))
        return pairs

    def _build_mixB_pairs(self) -> List[Tuple[int, int]]:
        # Brickwork along spatial adjacency for alpha and beta chains
        pairs: List[Tuple[int, int]] = []
        # even brick
        for p in range(0, self.n_spatial - 1, 2):
            qa0, qa1 = 2 * p, 2 * (p + 1)
            qb0, qb1 = qa0 + 1, qa1 + 1
            if qa1 < self.n_qubits:
                pairs.append((qa0, qa1))
            if qb1 < self.n_qubits:
                pairs.append((qb0, qb1))
        # odd brick
        for p in range(1, self.n_spatial - 1, 2):
            qa0, qa1 = 2 * p, 2 * (p + 1)
            qb0, qb1 = qa0 + 1, qa1 + 1
            if qa1 < self.n_qubits:
                pairs.append((qa0, qa1))
            if qb1 < self.n_qubits:
                pairs.append((qb0, qb1))
        return pairs

    def _build_pt_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.pt_range <= 0:
            return pairs
        for d in range(1, self.pt_range + 1):
            for p in range(self.n_spatial - d):
                pairs.append((p, p + d))
        return pairs

    def _rank_cross_pairs(self) -> List[Tuple[int, int, float]]:
        # Build and sort cross weights from top two ranks
        u1 = self.u_vectors[0]
        u2 = self.u_vectors[1]
        lst: List[Tuple[int, int, float]] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                w = float(u1[p] * u2[q] + u2[p] * u1[q])
                if abs(w) > self.pair_threshold:
                    lst.append((p, q, w))
        lst.sort(key=lambda x: abs(x[2]), reverse=True)
        return lst

    def _count_params_per_layer(self) -> Dict[str, int]:
        mixA = len(self.mixA_pairs)
        mixB = len(self.mixB_pairs)
        pt = len(self.pt_pairs)
        j1 = self.ranks
        j2 = self.ranks
        zeta = 1
        twist = 1 if self.use_twist else 0
        cross = self.cross_clusters
        total = mixA + pt + j1 + mixB + zeta + cross + twist + j2
        return {
            "mixA": mixA,
            "pt": pt,
            "j1": j1,
            "mixB": mixB,
            "zeta": zeta,
            "cross": cross,
            "twist": twist,
            "j2": j2,
            "total": total,
        }

    def _hf_state(self) -> np.ndarray:
        n_el = int(self.hamiltonian.get_electrons())
        fill = min(self.n_qubits, n_el)
        state = np.zeros(self.n_qubits, dtype=int)
        state[:fill] = 1
        return state

    # -------------------- Gate application primitives --------------------
    def _apply_mixerA(self, angles: List[float]) -> None:
        for (theta, (i, j)) in zip(angles, self.mixA_pairs):
            qml.SingleExcitation(phi=theta, wires=[i, j])

    def _apply_mixerB(self, angles: List[float]) -> None:
        for (theta, (i, j)) in zip(angles, self.mixB_pairs):
            qml.SingleExcitation(phi=theta, wires=[i, j])

    def _apply_pt(self, kappas: List[float], scale: float = 1.0) -> None:
        for amp, (p, q) in zip(kappas, self.pt_pairs):
            a = 2 * p
            b = 2 * q
            w = [a, b, a + 1, b + 1]
            if max(w) < self.n_qubits:
                qml.DoubleExcitation(phi=scale * amp, wires=w)

    def _apply_penalty_zeta(self, zeta: float) -> None:
        # exp(-i zeta (N_p-1)^2) -> IsingZZ on (pα,pβ) with phi=zeta (global phase ignored)
        for p in range(self.n_spatial):
            a = 2 * p
            b = a + 1
            if b < self.n_qubits:
                qml.IsingZZ(phi=zeta, wires=[a, b])

    def _apply_twist(self, s: float) -> None:
        for q in range(self.n_qubits):
            qml.RY(phi=s, wires=q)

    def _apply_twist_dagger(self, s: float) -> None:
        for q in range(self.n_qubits):
            qml.RY(phi=-s, wires=q)

    # ----- Jastrow compilers -----
    def _apply_jastrow_direct(self, theta: float, u_vec: np.ndarray) -> None:
        if self.n_spatial == 0:
            return
        u = np.array(u_vec, dtype=float).reshape(-1)[: self.n_spatial]
        U_total = float(np.sum(u))
        # Single-Z terms
        for s in range(self.n_spatial):
            cZ = -U_total * float(u[s])
            a = 2 * s
            if a < self.n_qubits:
                qml.RZ(phi=2.0 * theta * cZ, wires=a)
            if a + 1 < self.n_qubits:
                qml.RZ(phi=2.0 * theta * cZ, wires=a + 1)
        # Intra-orbital ZZ
        for s in range(self.n_spatial):
            a = 2 * s
            b = a + 1
            if b < self.n_qubits:
                cZZ = 0.5 * float(u[s]) * float(u[s])
                if abs(cZZ) > self.pair_threshold:
                    qml.IsingZZ(phi=2.0 * theta * cZZ, wires=[a, b])
        # Inter-orbital ZZ
        for s in range(self.n_spatial):
            for t in range(s + 1, self.n_spatial):
                cZZ = 0.5 * float(u[s]) * float(u[t])
                if abs(cZZ) <= self.pair_threshold:
                    continue
                i0, i1, j0, j1 = 2 * s, 2 * s + 1, 2 * t, 2 * t + 1
                if j0 < self.n_qubits and i0 < self.n_qubits:
                    qml.IsingZZ(phi=2.0 * theta * cZZ, wires=[i0, j0])
                if j1 < self.n_qubits and i0 < self.n_qubits:
                    qml.IsingZZ(phi=2.0 * theta * cZZ, wires=[i0, j1])
                if j0 < self.n_qubits and i1 < self.n_qubits:
                    qml.IsingZZ(phi=2.0 * theta * cZZ, wires=[i1, j0])
                if j1 < self.n_qubits and i1 < self.n_qubits:
                    qml.IsingZZ(phi=2.0 * theta * cZZ, wires=[i1, j1])

    def _apply_NpNq_phase(self, theta_c: float, p: int, q: int) -> None:
        # Implement exp(-i theta_c N_p N_q)
        pa, pb = 2 * p, 2 * p + 1
        qa, qb = 2 * q, 2 * q + 1
        # Single-Z terms: -1/2 on each of four qubits -> RZ(phi=-theta_c)
        for w in (pa, pb, qa, qb):
            if w < self.n_qubits:
                qml.RZ(phi=-theta_c, wires=w)
        # ZZ terms: +1/4 on each cross pair -> IsingZZ(phi=theta_c/2)
        pairs = [(pa, qa), (pa, qb), (pb, qa), (pb, qb)]
        for (i, j) in pairs:
            if max(i, j) < self.n_qubits:
                qml.IsingZZ(phi=theta_c / 2.0, wires=[i, j])

    def _apply_jastrow_sparse(self, theta: float, u_vec: np.ndarray) -> None:
        if self.n_spatial == 0:
            return
        u = np.array(u_vec, dtype=float).reshape(-1)[: self.n_spatial]
        # Cheap intra terms
        for s in range(self.n_spatial):
            a = 2 * s
            b = a + 1
            if b < self.n_qubits:
                cZZ = 0.5 * float(u[s]) * float(u[s])
                if abs(cZZ) > self.pair_threshold:
                    qml.IsingZZ(phi=2.0 * theta * cZZ, wires=[a, b])
        # Inter-orbital limited-degree pairs
        if self.sparse_degree <= 0:
            return
        # For each p choose top sparse_degree q by |u_p u_q|
        chosen = set()
        for p in range(self.n_spatial):
            magnitudes = []
            up = float(u[p])
            for q in range(self.n_spatial):
                if q == p:
                    continue
                val = abs(up * float(u[q]))
                magnitudes.append((q, val))
            magnitudes.sort(key=lambda x: x[1], reverse=True)
            for idx in range(min(self.sparse_degree, len(magnitudes))):
                q, val = magnitudes[idx]
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                chosen.add((a, b))
        # Apply NpNq with coefficient 2 u_p u_q
        for (p, q) in sorted(chosen):
            coeff = 2.0 * float(u[p]) * float(u[q])
            if abs(coeff) <= self.pair_threshold:
                continue
            self._apply_NpNq_phase(theta_c=theta * coeff, p=p, q=q)

    def _apply_jastrow_rank(self, theta: float, u_vec: np.ndarray, direct: bool) -> None:
        if direct:
            self._apply_jastrow_direct(theta=theta, u_vec=u_vec)
        else:
            self._apply_jastrow_sparse(theta=theta, u_vec=u_vec)

    def _apply_cross_curvature(self, chis: List[float]) -> None:
        # For each cluster parameter, apply over its (p,q) pairs with weight w
        for chi, pairs in zip(chis, self.cross_pairs_by_cluster):
            if len(pairs) == 0:
                continue
            for (p, q, w) in pairs:
                theta_c = chi * float(w)
                if abs(theta_c) <= self.pair_threshold:
                    continue
                self._apply_NpNq_phase(theta_c=theta_c, p=p, q=q)

    # -------------------- Circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the S2-BE-2J-PG-CRU-XDCurv ansatz circuit.

        Parameter ordering per layer:
          [ mixA | PT(kappa) | Jastrow_1 (m) | mixB | zeta | cross (clusters) | (twist?) | Jastrow_2 (m) ]
        """
        # Reference state (HF)
        hf = self._hf_state()
        if hf.size > 0:
            qml.BasisState(state=hf, wires=range(self.n_qubits))

        idx = 0
        counts = self._per_layer_counts
        for _ in range(self.layers):
            # Mixer A
            n_mixA = counts["mixA"]
            if n_mixA > 0:
                self._apply_mixerA(angles=[params[idx + k] for k in range(n_mixA)])
                idx += n_mixA

            # PT main
            n_pt = counts["pt"]
            kappas_layer: List[float] = []
            if n_pt > 0:
                kappas_layer = [params[idx + k] for k in range(n_pt)]
                self._apply_pt(kappas=kappas_layer, scale=1.0)
                idx += n_pt

            # Jastrow bank 1
            # Mode selection per rank
            for k in range(self.ranks):
                th = params[idx]
                idx += 1
                if self.jastrow_mode == "direct":
                    direct = True
                elif self.jastrow_mode == "sparse":
                    direct = False
                else:
                    direct = (k < self.r_cru)
                self._apply_jastrow_rank(theta=th, u_vec=self.u_vectors[k], direct=direct)

            # PT echo reuse
            if n_pt > 0:
                self._apply_pt(kappas=kappas_layer, scale=-self.lambda_echo)

            # Mixer B
            n_mixB = counts["mixB"]
            if n_mixB > 0:
                self._apply_mixerB(angles=[params[idx + k] for k in range(n_mixB)])
                idx += n_mixB

            # Penalty
            zeta = params[idx]
            idx += 1
            self._apply_penalty_zeta(zeta=zeta)

            # Cross-diagonal curvature clusters
            if counts["cross"] > 0:
                chis = [params[idx + k] for k in range(counts["cross"])]
                idx += counts["cross"]
                self._apply_cross_curvature(chis=chis)

            # Twist and Jastrow bank 2
            if counts["twist"] == 1:
                s = params[idx]
                idx += 1
                self._apply_twist(s=s)
            for k in range(self.ranks):
                th = params[idx]
                idx += 1
                if self.jastrow_mode == "direct":
                    direct = True
                elif self.jastrow_mode == "sparse":
                    direct = False
                else:
                    direct = (k < self.r_cru)
                self._apply_jastrow_rank(theta=th, u_vec=self.u_vectors[k], direct=direct)
            if counts["twist"] == 1:
                self._apply_twist_dagger(s=s)

        # No measurements here per requirements
