from typing import List, Optional, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np
import warnings as _warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings
_warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)


class OVPBSU2SSBOPT(BaseVQEAnsatz):
    """OV-Prime SU(2) + Pre-Butterfly Pair Transport with Screened Seniority-Breaking Layer and Optimized Templates.

    A number-adaptive, mapping-agnostic ansatz that builds layers of SU(2) pair blocks between spatial-orbital pairs,
    preceded by a circulant (butterfly-like) delocalizer and optionally followed by a screened seniority-breaking (SSB)
    layer. Local phase dressing per main layer is included.

    Defaults are chosen to be accurate yet scalable and independent of the qubit count.

    Args:
        device: backend device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        L_main: number of main SU(2) layers (>=1). Default: 3
        delocalizer_distances: distances D for the circulant pre-transport; if None, use dyadic [1,2,4,...] < M. Default: None
        use_ssb: include a seniority-breaking layer of XY (single-excitation-like) mixers on OV edges. Default: True
        phase_dress: include per-layer Z-phase dressing on all spin orbitals. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 3,
        delocalizer_distances: Optional[List[int]] = None,
        use_ssb: bool = True,
        phase_dress: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.L_main: int = max(1, int(L_main))
        self.use_ssb: bool = bool(use_ssb)
        self.phase_dress: bool = bool(phase_dress)

        # derive number of spatial orbitals M from spin-orbital qubit count (assumes even number)
        self.M: int = max(1, self.n_qubits // 2)

        # distances for circulant delocalizer (D = [1,2,4,...] truncated), or sanitized custom list
        if delocalizer_distances is None:
            D: List[int] = []
            d = 1
            while d < self.M:
                D.append(d)
                d *= 2
        else:
            D = sorted({int(abs(x)) for x in delocalizer_distances if int(abs(x)) > 0})
        # truncate distances to valid range on ring
        self.distances: List[int] = [d for d in D if d < self.M]

        # precompute pair lists
        self.deloc_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: self._unique_ring_pairs(d) for d in self.distances
        }
        # main-layer OV pairings: two-colorable ring matchings alternating per layer
        self.ov_layers: List[List[Tuple[int, int]]] = [self._ring_matching(layer_idx) for layer_idx in range(self.L_main)]
        # SSB edges: reuse Layer-1 OV edges (stable, sparse)
        self.ssb_edges: List[Tuple[int, int]] = list(self.ov_layers[0]) if self.ov_layers else []

        # parameter counting
        n_kappa = len(self.distances)
        n_su2 = sum(3 * len(edges) for edges in self.ov_layers)
        n_ssb = len(self.ssb_edges) if self.use_ssb else 0
        n_phase = (self.L_main * self.n_qubits) if self.phase_dress else 0
        self.n_params: int = n_kappa + n_su2 + n_ssb + n_phase

    # ---------------------------- helpers ----------------------------
    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    def _unique_ring_pairs(self, d: int) -> List[Tuple[int, int]]:
        """Unique undirected pairs (p, (p+d) mod M) on a ring without duplicates."""
        seen = set()
        pairs: List[Tuple[int, int]] = []
        for p in range(self.M):
            q = (p + d) % self.M
            a, b = (p, q) if p < q else (q, p)
            if (a, b) not in seen and a != b:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _ring_matching(self, layer_idx: int) -> List[Tuple[int, int]]:
        """Two colorable perfect matching on a ring, alternating with the layer index."""
        edges: List[Tuple[int, int]] = []
        offset = layer_idx % 2
        for p in range(offset, self.M + offset, 2):
            a = p % self.M
            b = (p + 1) % self.M
            if a != b:
                edges.append((min(a, b), max(a, b)))
        # remove duplicates if any
        out: List[Tuple[int, int]] = []
        seen = set()
        for e in edges:
            if e not in seen:
                seen.add(e)
                out.append(e)
        return out

    def _apply_pair_Sx(self, theta: float, p: int, q: int) -> None:
        """Deterministic template for exp(-i theta Sx_{pq})."""
        pa = self._alpha_wire(p)
        pb = self._beta_wire(p)
        qa = self._alpha_wire(q)
        qb = self._beta_wire(q)
        # U_XY on alpha
        qml.IsingXX(phi=theta, wires=[pa, qa])
        qml.IsingYY(phi=theta, wires=[pa, qa])
        # U_XY on beta
        qml.IsingXX(phi=theta, wires=[pb, qb])
        qml.IsingYY(phi=theta, wires=[pb, qb])
        # ZZ composite
        qml.IsingZZ(phi=theta / 2.0, wires=[pa, pb])
        qml.IsingZZ(phi=theta / 2.0, wires=[qa, qb])
        qml.IsingZZ(phi=-theta / 2.0, wires=[pa, qb])
        qml.IsingZZ(phi=-theta / 2.0, wires=[qa, pb])

    def _apply_Sz(self, beta: float, p: int, q: int) -> None:
        """Local Z-phase implementation for exp(-i beta Sz_{pq})."""
        pa = self._alpha_wire(p)
        pb = self._beta_wire(p)
        qa = self._alpha_wire(q)
        qb = self._beta_wire(q)
        qml.RZ(phi=-beta / 2.0, wires=pa)
        qml.RZ(phi=-beta / 2.0, wires=pb)
        qml.RZ(phi=beta / 2.0, wires=qa)
        qml.RZ(phi=beta / 2.0, wires=qb)

    def _apply_SU2_block(self, a: float, b: float, g: float, p: int, q: int) -> None:
        self._apply_pair_Sx(theta=a, p=p, q=q)
        self._apply_Sz(beta=b, p=p, q=q)
        self._apply_pair_Sx(theta=g, p=p, q=q)

    def _prepare_hf(self) -> None:
        # active electrons preferred; fallback to total electrons
        n_e = None
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            pass
        if n_e is None:
            try:
                n_e = int(self.hamiltonian.get_electrons())
            except Exception:
                n_e = 0
        n_e = max(0, min(self.n_qubits, n_e))
        occ = _np.zeros(self.n_qubits, dtype=int)
        if n_e > 0:
            occ[:n_e] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-PBSU2+SSB-OPT ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        self._prepare_hf()
        idx = 0

        # Pre-butterfly pair transport (circulant delocalizer)
        for d in self.distances:
            kappa_d = params[idx]
            idx += 1
            for (p, q) in self.deloc_pairs_by_d[d]:
                self._apply_pair_Sx(theta=kappa_d, p=p, q=q)

        # Main SU(2) layers
        for layer_edges in self.ov_layers:
            for (p, q) in layer_edges:
                a = params[idx]
                b = params[idx + 1]
                g = params[idx + 2]
                idx += 3
                self._apply_SU2_block(a=a, b=b, g=g, p=p, q=q)

        # Screened seniority-breaking (single-excitation-like mixers) on OV edges
        if self.use_ssb and self.ssb_edges:
            for (p, q) in self.ssb_edges:
                theta_s = params[idx]
                idx += 1
                # XY mixer per spin channel (breaks pair seniority while conserving particle number per spin)
                qml.IsingXY(phi=theta_s, wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingXY(phi=theta_s, wires=[self._beta_wire(p), self._beta_wire(q)])

        # Per-layer Z phase dressing (applied after SSB, with L_main independent sets)
        if self.phase_dress:
            for _ in range(self.L_main):
                for w in range(self.n_qubits):
                    qml.RZ(phi=params[idx], wires=w)
                    idx += 1

        # params consumed
        return None
