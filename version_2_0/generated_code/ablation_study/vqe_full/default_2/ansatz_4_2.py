from typing import List, Tuple, Optional, Sequence, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np  # kept for compatibility with surrounding code
from pennylane import numpy as qnp  # use autograd-compatible NumPy
import warnings

# route all internal math to autograd-compatible numpy to avoid ArrayBox casting issues
np = qnp

# suppress numpy 2.0 deprecation warnings about __array_wrap__ signature from dependencies
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class ABSFMPHOOVVAnsatz(BaseVQEAnsatz):
    """ABS‑FM‑PH+OO/VV (robust warm‑start) ansatz.

    Block structure (per block b):
      1) Spin-preserving XY mixers with Fourier modulation across distances D_mix
      2) Distance Jastrow e^{-i gamma_d n_i n_j} across D_density
      3) Thin pair-hopping between selected spatial pairs P_pairs
      4) OO/VV intra-space Givens mixers with Fourier modulation across D_oovv,
         globally gated by g_total_by_block[b]
      5) K sets of occupied-virtual (OV) exchanges over selected edges

    Hyperparameters are device- and size-agnostic with conservative defaults.
    Parameters (params) are optimized externally; we only index into them.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        D_mix: Optional[Sequence[int]] = None,
        D_density: Optional[Sequence[int]] = None,
        D_oovv: Optional[Sequence[int]] = None,
        P_max: Optional[int] = None,
        K: int = 1,
        k_edge: Optional[int] = None,
        mapping: str = "interleaved",  # 'interleaved' ([a_i,b_i]) or 'block' ([a..][b..])
        asym_alpha_scale: float = 1.0,
        asym_beta_scale: float = 1.0,
        g_total_default: float = 0.85,  # warm-start gate applied to OO/VV mixers
        seed_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        seed_ex_edges: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Use the minimum of device wires and Hamiltonian qubits to avoid wire mismatches.
        try:
            dev_wires = getattr(self.device, "wires", None)
            dev_num_wires = int(len(dev_wires)) if dev_wires is not None else None
        except Exception:
            dev_num_wires = None
        h_nq = int(self.hamiltonian.get_n_qubits())
        self.n_qubits: int = h_nq if dev_num_wires is None else min(h_nq, dev_num_wires)

        self.n_spin_orb: int = min(int(self.hamiltonian.get_spin_orbitals()), self.n_qubits)
        self.n_spatial: int = max(1, self.n_spin_orb // 2)
        self.n_elec: int = self.hamiltonian.get_electrons()

        # Blocks
        self.B: int = max(1, int(B))

        # Wire mapping
        self.mapping: str = mapping if mapping in ("interleaved", "block") else "interleaved"

        # Mixer asymmetry controls
        self.asym_alpha_scale: float = float(asym_alpha_scale)
        self.asym_beta_scale: float = float(asym_beta_scale)

        # Distances
        if D_mix is None:
            base = [1, 2]
            self.D_mix: List[int] = [d for d in base if d <= self.n_spatial - 1]
            if not self.D_mix:
                self.D_mix = [1] if self.n_spatial > 1 else []
        else:
            self.D_mix = [int(d) for d in D_mix if 1 <= int(d) <= max(1, self.n_spatial - 1)]

        if D_density is None:
            self.D_density: List[int] = [1] if self.n_spatial > 1 else []
        else:
            self.D_density = [int(d) for d in D_density if 1 <= int(d) <= max(1, self.n_spatial - 1)]

        if D_oovv is None:
            self.D_oovv: List[int] = [d for d in (1, 2) if d <= self.n_spatial - 1] if self.n_spatial > 2 else ([1] if self.n_spatial > 1 else [])
        else:
            self.D_oovv = [int(d) for d in D_oovv if 1 <= int(d) <= max(1, self.n_spatial - 1)]

        # Occupied / virtual partition (closed-shell warm-start)
        self.n_occ: int = max(0, min(self.n_spatial, self.n_elec // 2))
        self.n_virt: int = max(0, self.n_spatial - self.n_occ)

        # Pair-hopping pairs
        if P_max is None:
            p_cap = 3 if self.n_spatial <= 8 else 2
            self.P_max = min(p_cap, max(0, self.n_spatial - 1))
        else:
            self.P_max = max(0, int(P_max))
        self.pairs_P: List[Tuple[int, int]] = (
            list(seed_pairs) if seed_pairs is not None else self._default_pairs(self.P_max)
        )

        # OV exchange edges
        if k_edge is None:
            self.k_edge = min(6, max(1, self.n_spatial - 1))
        else:
            self.k_edge = max(0, int(k_edge))
        self.ex_edges: List[Tuple[int, int]] = (
            list(seed_ex_edges) if seed_ex_edges is not None else self._default_ex_edges(self.k_edge)
        )

        # OO/VV gating per block (can be updated by external warm-start controller)
        gate = float(g_total_default)
        self.g_total_by_block: List[float] = [gate for _ in range(self.B)]

        # Parameter count per block
        # Mixers: 3 per distance (theta_base, a_d, b_d)
        n_mix = 3 * len(self.D_mix)
        # Jastrow: 1 per distance (gamma_d)
        n_jastrow = len(self.D_density)
        # Pair-hopping: 1 per selected pair
        n_pair = len(self.pairs_P)
        # OO/VV mixers: for each distance, 3 params for OO and 3 for VV (Fourier modulations)
        n_oovv = 6 * len(self.D_oovv)
        # OV exchanges: per set K: (theta, phi) per edge
        n_ov = (2 * len(self.ex_edges)) * max(0, int(K))

        per_block = n_mix + n_jastrow + n_pair + n_oovv + n_ov
        self.K: int = max(0, int(K))

        self.n_params: int = self.B * per_block

    # -------------------------
    # Wire helpers and defaults
    # -------------------------
    def _wire_alpha(self, i: int) -> int:
        return 2 * i if self.mapping == "interleaved" else i

    def _wire_beta(self, i: int) -> int:
        return 2 * i + 1 if self.mapping == "interleaved" else i + self.n_spatial

    def _default_pairs(self, P: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial <= 1 or P <= 0:
            return pairs
        for d in range(1, self.n_spatial):
            for i in range(0, self.n_spatial - d):
                pairs.append((i, i + d))
                if len(pairs) >= P:
                    return pairs
        return pairs

    def _default_ex_edges(self, k: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_occ == 0 or self.n_virt == 0 or k <= 0:
            return edges
        for o in range(self.n_occ):
            for v in range(self.n_occ, self.n_spatial):
                edges.append((o, v))
                if len(edges) >= k:
                    return edges
        return edges

    def _prepare_hf(self) -> None:
        n_alpha = int(np.ceil(self.n_elec / 2))
        n_beta = int(np.floor(self.n_elec / 2))
        bits = np.zeros(self.n_qubits, dtype=int)
        for i in range(min(n_alpha, self.n_spatial)):
            bits[self._wire_alpha(i)] = 1
        for i in range(min(n_beta, self.n_spatial)):
            bits[self._wire_beta(i)] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

    # -------------------------
    # Gate primitives
    # -------------------------
    def _xy_same_spin(self, theta: float, i: int, j: int) -> None:
        ia, ja = self._wire_alpha(i), self._wire_alpha(j)
        ib, jb = self._wire_beta(i), self._wire_beta(j)
        if abs(self.asym_alpha_scale) > 0:
            t_a = self.asym_alpha_scale * theta
            qml.IsingXX(phi=t_a, wires=[ia, ja])
            qml.IsingYY(phi=t_a, wires=[ia, ja])
        if abs(self.asym_beta_scale) > 0:
            t_b = self.asym_beta_scale * theta
            qml.IsingXX(phi=t_b, wires=[ib, jb])
            qml.IsingYY(phi=t_b, wires=[ib, jb])

    def _density_phase_spatial(self, gamma: float, i: int, j: int) -> None:
        ia, ib = self._wire_alpha(i), self._wire_beta(i)
        ja, jb = self._wire_alpha(j), self._wire_beta(j)
        for p in (ia, ib):
            for q in (ja, jb):
                qml.RZ(phi=-0.5 * gamma, wires=p)
                qml.RZ(phi=-0.5 * gamma, wires=q)
                qml.IsingZZ(phi=0.5 * gamma, wires=[p, q])

    def _pair_hopping_xy(self, angle: float, p: int, q: int) -> None:
        pa, qa = self._wire_alpha(p), self._wire_alpha(q)
        pb, qb = self._wire_beta(p), self._wire_beta(q)
        qml.IsingXX(phi=angle, wires=[pa, qa])
        qml.IsingYY(phi=angle, wires=[pa, qa])
        qml.IsingXX(phi=angle, wires=[pb, qb])
        qml.IsingYY(phi=angle, wires=[pb, qb])

    def _givens_pair(self, theta: float, i: int, j: int) -> None:
        ia, ja = self._wire_alpha(i), self._wire_alpha(j)
        ib, jb = self._wire_beta(i), self._wire_beta(j)
        qml.SingleExcitation(phi=theta, wires=[ia, ja])
        qml.SingleExcitation(phi=theta, wires=[ib, jb])

    def _ov_exchange(self, theta: float, phi: float, o: int, v: int) -> None:
        oa, va = self._wire_alpha(o), self._wire_alpha(v)
        ob, vb = self._wire_beta(o), self._wire_beta(v)
        # Always apply RZ; zero angles are no-ops and avoid array truth-value checks
        qml.RZ(phi=phi, wires=oa)
        qml.RZ(phi=-phi, wires=va)
        qml.RZ(phi=phi, wires=ob)
        qml.RZ(phi=-phi, wires=vb)
        qml.SingleExcitation(phi=theta, wires=[oa, va])
        qml.SingleExcitation(phi=theta, wires=[ob, vb])

    # -------------------------
    # Circuit
    # -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Builds the ABS‑FM‑PH+OO/VV circuit.

        Args:
            params (qml.numpy.ndarray): flat array of length self.n_params.
        """
        self._prepare_hf()
        if self.B == 0:
            return

        Nsp = self.n_spatial
        two_pi_over_N = (2.0 * np.pi) / max(1, Nsp)
        idx = 0

        for b in range(self.B):
            # 1) XY mixers (Fourier modulated)
            for d in self.D_mix:
                theta_base = params[idx]; idx += 1
                a_d = params[idx]; idx += 1
                b_d = params[idx]; idx += 1
                for i in range(0, max(0, Nsp - d)):
                    angle = theta_base + a_d * np.cos(two_pi_over_N * i) + b_d * np.sin(two_pi_over_N * i)
                    self._xy_same_spin(theta=angle, i=i, j=i + d)

            # 2) Distance Jastrow
            for d in self.D_density:
                gamma_d = params[idx]; idx += 1
                for i in range(0, max(0, Nsp - d)):
                    self._density_phase_spatial(gamma=gamma_d, i=i, j=i + d)

            # 3) Pair-hopping
            for (p, q) in self.pairs_P:
                ang = params[idx]; idx += 1
                self._pair_hopping_xy(angle=ang, p=p, q=q)

            # 4) OO/VV mixers (Fourier modulated, gated)
            g_block = float(self.g_total_by_block[b]) if b < len(self.g_total_by_block) else 1.0
            # OO params per distance
            for d in self.D_oovv:
                # OO Fourier triplet
                omega_oo = params[idx]; a_oo = params[idx + 1]; b_oo = params[idx + 2]; idx += 3
                # VV Fourier triplet
                omega_vv = params[idx]; a_vv = params[idx + 1]; b_vv = params[idx + 2]; idx += 3

                # Occupied subspace size
                for i_occ in range(0, max(0, self.n_occ - d)):
                    angle_oo = g_block * (omega_oo + a_oo * np.cos((2.0 * np.pi / max(1, self.n_occ)) * i_occ) + b_oo * np.sin((2.0 * np.pi / max(1, self.n_occ)) * i_occ))
                    self._givens_pair(theta=angle_oo, i=i_occ, j=i_occ + d)

                # Virtual subspace indices and size
                for k_v in range(0, max(0, self.n_virt - d)):
                    j = self.n_occ + k_v
                    angle_vv = g_block * (omega_vv + a_vv * np.cos((2.0 * np.pi / max(1, self.n_virt)) * k_v) + b_vv * np.sin((2.0 * np.pi / max(1, self.n_virt)) * k_v))
                    self._givens_pair(theta=angle_vv, i=j, j=j + d)

            # 5) OV exchange layers
            for _m in range(self.K):
                for (o, v) in self.ex_edges:
                    th = params[idx]; ph = params[idx + 1]; idx += 2
                    self._ov_exchange(theta=th, phi=ph, o=o, v=v)

        # No measurements here.
