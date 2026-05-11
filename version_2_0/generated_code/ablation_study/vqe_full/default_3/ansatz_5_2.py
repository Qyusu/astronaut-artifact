from typing import List, Optional, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np


class OVDTPBSU2(BaseVQEAnsatz):
    """OV-Front SU(2) with Distance-Binned Later Blocks and Pre-Circulant (OV-DT-PBSU2).

    Structure:
      |Psi(Theta)> = U_pre-circ(D, kappa_d) * [ Front OV SU(2) (untied) * Later layers (distance-binned) * per-layer Z phases ] |HF>

    - Pre-circulant: for dyadic distances d in D, applies exp(-i kappa_d Sx_{p,p+d}) to unique ring pairs.
    - Front layer (l=1): SU(2) blocks on nearest-neighbour ring matching with untied parameters per pair (alpha,beta,gamma).
    - Later layers (l>=2): for each distance d in D_late, applies SU(2) on a ring matching at that distance, with parameters tied by d within the layer
      (A_d^{(l)}, B_d^{(l)}, C_d^{(l)}).
    - Phase dressing: per-layer Z phases on every spin-orbital.

    Implementation details:
      - Sx_{pq} realized by qml.DoubleExcitation on wires [pα, pβ, qα, qβ].
      - Sz_{pq} realized by local RZ phases on the four wires.
      - Hartree–Fock state prepared from active electrons if available, else total electrons.

    Defaults chosen for stable/high-accuracy starts while remaining device-agnostic:
      - L_main = 3
      - Pre-circulant distances D_pre = dyadic [1,2,4,...] < M
      - Later-layer distances D_late = dyadic [1,2,4,...] < M
      - Phase dressing enabled

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian wrapper
        L_main: number of main SU(2) layers (>=1). Default 3.
        pre_distances: list of ring distances for pre-circulant; if None, dyadic set is used. Default None.
        late_distances: list of ring distances for later layers; if None, dyadic set is used. Default None.
        phase_dress: include per-layer Z phase dressing. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 3,
        pre_distances: Optional[List[int]] = None,
        late_distances: Optional[List[int]] = None,
        phase_dress: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.M: int = max(1, self.n_qubits // 2)  # number of spatial orbitals
        self.L_main: int = max(1, int(L_main))
        self.phase_dress: bool = bool(phase_dress)

        # Build default dyadic distance sets truncated to valid range (< M)
        def _dyadic(M: int) -> List[int]:
            out: List[int] = []
            d = 1
            while d < M:
                out.append(d)
                d *= 2
            return out

        if pre_distances is None:
            self.D_pre: List[int] = _dyadic(self.M)
        else:
            self.D_pre = sorted({int(abs(d)) for d in pre_distances if int(abs(d)) > 0 and int(abs(d)) < self.M})

        if late_distances is None:
            self.D_late: List[int] = _dyadic(self.M)
        else:
            self.D_late = sorted({int(abs(d)) for d in late_distances if int(abs(d)) > 0 and int(abs(d)) < self.M})

        # Precompute unique undirected pairs for each distance
        self._pairs_by_d_pre: Dict[int, List[Tuple[int, int]]] = {d: self._unique_ring_pairs(d) for d in self.D_pre}
        self._pairs_by_d_late_even: Dict[int, List[Tuple[int, int]]] = {d: self._distance_matching(d, offset=0) for d in self.D_late}
        self._pairs_by_d_late_odd: Dict[int, List[Tuple[int, int]]] = {d: self._distance_matching(d, offset=1) for d in self.D_late}

        # Front (OV) layer edges: nearest-neighbour matching with offset=0 (untied per pair)
        self.front_edges: List[Tuple[int, int]] = self._distance_matching(d=1, offset=0)

        # Parameter count
        # - Pre-circulant kappa_d (tied by distance): len(D_pre)
        n_kappa = len(self.D_pre)
        # - Front SU(2) untied (alpha,beta,gamma) per edge
        n_su2_front = 3 * len(self.front_edges)
        # - Later layers (l=2..L_main): distance-binned params per layer: 3 * len(D_late)
        n_su2_late = 0
        if self.L_main >= 2:
            n_su2_late = (self.L_main - 1) * 3 * len(self.D_late)
        # - Phase dressing per layer per spin-orbital
        n_phase = (self.L_main * self.n_qubits) if self.phase_dress else 0

        self.n_params: int = n_kappa + n_su2_front + n_su2_late + n_phase

    # ----------------- internal helpers -----------------
    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    def _unique_ring_pairs(self, d: int) -> List[Tuple[int, int]]:
        seen = set()
        pairs: List[Tuple[int, int]] = []
        for p in range(self.M):
            q = (p + d) % self.M
            a, b = (p, q) if p < q else (q, p)
            if a != b and (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _distance_matching(self, d: int, offset: int = 0) -> List[Tuple[int, int]]:
        # Build a maximal set of vertex-disjoint edges of distance d on a ring.
        # Use parity offset to alternate matchings. Works for any M (odd -> floor(M/2) edges).
        used = set()
        edges: List[Tuple[int, int]] = []
        start = offset % 2
        for p in range(start, self.M + start, 2):
            a = p % self.M
            b = (a + d) % self.M
            u, v = (a, b) if a < b else (b, a)
            if u == v:
                continue
            if u in used or v in used:
                continue
            used.add(u)
            used.add(v)
            edges.append((u, v))
        return edges

    def _apply_Sx(self, theta: float, p: int, q: int) -> None:
        # Pair-hopping via DoubleExcitation
        pa, pb, qa, qb = self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)
        qml.DoubleExcitation(phi=theta, wires=[pa, pb, qa, qb])

    def _apply_Sz(self, beta: float, p: int, q: int) -> None:
        # Local Z-phase version of exp(-i beta Sz_{pq}), Sz = 1/2(n_p - n_q)
        pa, pb, qa, qb = self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)
        qml.RZ(phi=-beta / 2.0, wires=pa)
        qml.RZ(phi=-beta / 2.0, wires=pb)
        qml.RZ(phi=beta / 2.0, wires=qa)
        qml.RZ(phi=beta / 2.0, wires=qb)

    def _apply_SU2(self, a: float, b: float, g: float, p: int, q: int) -> None:
        self._apply_Sx(theta=a, p=p, q=q)
        self._apply_Sz(beta=b, p=p, q=q)
        self._apply_Sx(theta=g, p=p, q=q)

    def _prepare_hf(self) -> None:
        # Prefer active electrons; fall back to total electrons; fill lowest spin orbitals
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

    # ----------------- circuit -----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the OV-DT-PBSU2 circuit.

        Param order (flat):
          [ kappa_d for d in D_pre ]
          + [ (alpha,beta,gamma) for each (p,q) in front_edges ]
          + for each layer l=2..L_main: [ A_d^{(l)}, B_d^{(l)}, C_d^{(l)} for d in D_late ]
          + if phase_dress: for l=1..L_main: [ phi_w^{(l)} for w in spin orbitals ]
        """
        self._prepare_hf()
        idx = 0

        # Pre-circulant: tied by distance
        for d in self.D_pre:
            kappa_d = params[idx]
            idx += 1
            for (p, q) in self._pairs_by_d_pre[d]:
                self._apply_Sx(theta=kappa_d, p=p, q=q)

        # Front layer (untied)
        for (p, q) in self.front_edges:
            a = params[idx]
            b = params[idx + 1]
            g = params[idx + 2]
            idx += 3
            self._apply_SU2(a=a, b=b, g=g, p=p, q=q)

        # Later layers (distance-binned)
        for l in range(2, self.L_main + 1):
            # alternate matching parity to diversify connectivity
            pairs_by_d = self._pairs_by_d_late_odd if (l % 2 == 1) else self._pairs_by_d_late_even
            for d in self.D_late:
                A_d = params[idx]
                B_d = params[idx + 1]
                C_d = params[idx + 2]
                idx += 3
                for (p, q) in pairs_by_d[d]:
                    self._apply_SU2(a=A_d, b=B_d, g=C_d, p=p, q=q)

        # Per-layer Z phase dressing
        if self.phase_dress:
            for _ in range(self.L_main):
                for w in range(self.n_qubits):
                    qml.RZ(phi=params[idx], wires=w)
                    idx += 1

        return None
