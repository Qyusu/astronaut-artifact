from typing import List, Optional, Tuple, Set, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DPTGOSPELv3(BaseVQEAnsatz):
    """DPT-GOSPEL-v3: Normalized soft-tied distance-binned paired ansatz
    with Fourier low-rank residuals and a data-driven circulant booster.

    Circuit layout per main layer (ℓ):
      - Paired XY on selected orbital pairs (distance-binned ring pairs) with angles
          theta_i^(ℓ) = s_xy[ℓ] * base_xy[i] + sum_t U_xy[ℓ,t] * v_t[i] + b_xy[ℓ, bin(i)]
      - Optional paired ZZ with analogous angles using (s_zz, U_zz, b_zz)
      - Per-qubit Z phases
    After L main layers, apply circulant booster tiers with shared κ_d per distance.

    The ansatz is independent of the device wire count (works for any n_qubits), and
    defaults are chosen to yield high accuracy on typical molecular systems by favoring
    short-range mixing, soft-tying, and low-frequency Fourier residuals.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers_main: number of main layers
        r_freqs: number of Fourier frequencies for residual basis per edge distance (gives 2*r basis)
        main_distances: ring distances for main paired layers; if None, auto-select short-range
        circulant_distances: distances for circulant booster (shared params per distance tier);
            if None, use logarithmic set not in main_distances
        include_ZZ: include paired ZZ couplings in the main layers
        initial_state: 'HF' (default) prepares HF in interleaved spin order; 'zero' keeps |0...0>
        base_xy_scale: base XY amplitude scale used for data-driven-like seeding by distance
        base_zz_scale: base ZZ amplitude scale used for seeding by distance
        orbital_order: optional permutation of [0..M-1] defining the orbital ring; None → natural
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_main: int = 2,
        r_freqs: int = 2,
        main_distances: Optional[List[int]] = None,
        circulant_distances: Optional[List[int]] = None,
        include_ZZ: bool = True,
        initial_state: str = "HF",
        base_xy_scale: float = 0.08,
        base_zz_scale: float = 0.02,
        orbital_order: Optional[List[int]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes via allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(0, self.n_qubits // 2)  # spatial orbitals

        # Hyperparameters
        self.layers_main: int = max(0, int(layers_main))
        self.r_freqs: int = max(0, int(r_freqs))
        self.include_ZZ: bool = bool(include_ZZ)
        self.initial_state: str = initial_state
        self.base_xy_scale: float = float(base_xy_scale)
        self.base_zz_scale: float = float(base_zz_scale)

        # Orbital order on a ring
        if orbital_order is not None and len(orbital_order) == self.M:
            self.orbital_order: List[int] = list(orbital_order)
        else:
            self.orbital_order = list(range(self.M))

        # Default distance sets
        if main_distances is None:
            if self.M >= 4:
                self.main_distances: List[int] = [1, 2]
            elif self.M >= 2:
                self.main_distances = [1]
            else:
                self.main_distances = []
        else:
            self.main_distances = self._sanitize_distances(main_distances)

        if circulant_distances is None:
            log_ds: List[int] = []
            d = 1
            max_d = max(1, self.M // 2)
            while d <= max_d:
                log_ds.append(d)
                d *= 2
            self.circ_distances: List[int] = [x for x in log_ds if x not in set(self.main_distances)]
        else:
            self.circ_distances = self._sanitize_distances(circulant_distances)

        # Precompute unique unordered main pairs by distance and indexing helpers
        self.main_pairs: List[Tuple[int, int]] = []
        self.pair_bins: List[int] = []  # bin index for each pair (index into main_distances)
        for di, d in enumerate(self.main_distances):
            pairs_d = self._unique_pairs_at_distance(d)
            self.main_pairs.extend(pairs_d)
            self.pair_bins.extend([di] * len(pairs_d))

        self.num_pairs: int = len(self.main_pairs)
        self.num_bins: int = len(self.main_distances)

        # Build Fourier-like residual basis over edge distances: v_{2t-1} = sin, v_{2t} = cos
        # Index uses the ring modular distance for the pair's bin.
        self.v_basis: List[List[float]] = []  # shape (2*r_freqs, num_pairs)
        if self.r_freqs > 0 and self.num_pairs > 0 and self.M > 0:
            import math

            for t in range(1, self.r_freqs + 1):
                vec_sin: List[float] = []
                vec_cos: List[float] = []
                for bin_idx in self.pair_bins:
                    d_val = self.main_distances[bin_idx]
                    angle = 2.0 * math.pi * float(t * d_val) / float(max(1, self.M))
                    vec_sin.append(math.sin(angle))
                    vec_cos.append(math.cos(angle))
                # Normalize to unit norm for stability
                def _normalize(v: List[float]) -> List[float]:
                    import math as _m

                    nrm = _m.sqrt(sum(x * x for x in v))
                    return [x / nrm if nrm > 1e-12 else x for x in v]

                self.v_basis.append(_normalize(vec_sin))
                self.v_basis.append(_normalize(vec_cos))
        self.num_basis: int = len(self.v_basis)

        # Data-driven-like base amplitudes per pair (distance-decaying defaults)
        self.base_xy: List[float] = []
        self.base_zz: List[float] = []
        for bin_idx in self.pair_bins:
            d_eff = self.main_distances[bin_idx]
            self.base_xy.append(self.base_xy_scale / float(1 + d_eff))
            self.base_zz.append(self.base_zz_scale / float(1 + d_eff))

        # Parameter count
        # Per-layer parameters:
        #   XY: s_xy (1) + U_xy (num_basis) + bin offsets b_xy (num_bins)
        #   ZZ (optional): s_zz (1) + U_zz (num_basis) + b_zz (num_bins)
        #   Phases: per-qubit Z phases (n_qubits)
        per_layer = 0
        per_layer += 1 + self.num_basis + self.num_bins  # XY
        if self.include_ZZ:
            per_layer += 1 + self.num_basis + self.num_bins
        per_layer += self.n_qubits  # local phases

        self.n_params = self.layers_main * per_layer + len(self.circ_distances)  # κ_d

    # -------------------- helpers --------------------
    def _sanitize_distances(self, distances: List[int]) -> List[int]:
        if self.M <= 1:
            return []
        max_d = self.M // 2
        seen: Set[int] = set()
        out: List[int] = []
        for d in distances:
            if not isinstance(d, int):
                continue
            if d < 1 or d > max_d:
                continue
            if d not in seen:
                seen.add(d)
                out.append(d)
        return out

    def _unique_pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        seen: Set[Tuple[int, int]] = set()
        if self.M <= 1:
            return pairs
        for p_idx in range(self.M):
            q_idx = (p_idx + d) % self.M
            p_orb = self.orbital_order[p_idx]
            q_orb = self.orbital_order[q_idx]
            a, b = (p_orb, q_orb) if p_orb < q_orb else (q_orb, p_orb)
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    @staticmethod
    def _alpha_wire(orb: int) -> int:
        return 2 * orb

    @staticmethod
    def _beta_wire(orb: int) -> int:
        return 2 * orb + 1

    def _prepare_reference(self) -> None:
        if self.initial_state.lower() == "zero":
            return
        ne = self.hamiltonian.get_active_electrons()
        if not isinstance(ne, int) or ne <= 0:
            ne = self.hamiltonian.get_electrons()
            if not isinstance(ne, int) or ne < 0:
                ne = 0
        ne = max(0, min(ne, self.n_qubits))
        occ = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        if ne > 0:
            occ[:ne] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def _apply_xy_pair(self, orb_p: int, orb_q: int, angle: float) -> None:
        ia = self._alpha_wire(orb_p)
        ja = self._alpha_wire(orb_q)
        ib = self._beta_wire(orb_p)
        jb = self._beta_wire(orb_q)
        qml.IsingXX(phi=angle, wires=[ia, ja])
        qml.IsingYY(phi=angle, wires=[ia, ja])
        qml.IsingXX(phi=angle, wires=[ib, jb])
        qml.IsingYY(phi=angle, wires=[ib, jb])

    def _apply_zz_pair(self, orb_p: int, orb_q: int, angle: float) -> None:
        ia = self._alpha_wire(orb_p)
        ja = self._alpha_wire(orb_q)
        ib = self._beta_wire(orb_p)
        jb = self._beta_wire(orb_q)
        qml.IsingZZ(phi=angle, wires=[ia, ja])
        qml.IsingZZ(phi=angle, wires=[ib, jb])

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the DPT-GOSPEL-v3 circuit.

        Params layout (flat): for each layer ℓ=0..L-1
            XY:   s_xy (1) | U_xy (num_basis) | b_xy (num_bins)
            ZZ:   s_zz (1) | U_zz (num_basis) | b_zz (num_bins)   [only if include_ZZ]
            PHI:  per-qubit RZ phases (n_qubits)
        After layers: circulant booster κ_d for each d in circ_distances.
        """
        self._prepare_reference()

        idx = 0
        # Prepack basis as a Python list of arrays for speed in Python loop
        v_basis = self.v_basis  # list[num_basis][num_pairs]

        for _layer in range(self.layers_main):
            # XY block parameters
            s_xy = params[idx]
            idx += 1
            U_xy = []
            for _ in range(self.num_basis):
                U_xy.append(params[idx])
                idx += 1
            b_xy = []
            for _ in range(self.num_bins):
                b_xy.append(params[idx])
                idx += 1

            # Apply XY pairs
            for i, (p, q) in enumerate(self.main_pairs):
                theta = s_xy * self.base_xy[i]
                # low-rank residuals
                for t in range(self.num_basis):
                    theta = theta + U_xy[t] * v_basis[t][i]
                # bin offset
                bin_idx = self.pair_bins[i]
                if self.num_bins > 0:
                    theta = theta + b_xy[bin_idx]
                self._apply_xy_pair(orb_p=p, orb_q=q, angle=theta)

            # ZZ block (optional)
            if self.include_ZZ:
                s_zz = params[idx]
                idx += 1
                U_zz = []
                for _ in range(self.num_basis):
                    U_zz.append(params[idx])
                    idx += 1
                b_zz = []
                for _ in range(self.num_bins):
                    b_zz.append(params[idx])
                    idx += 1

                for i, (p, q) in enumerate(self.main_pairs):
                    zeta = s_zz * self.base_zz[i]
                    for t in range(self.num_basis):
                        zeta = zeta + U_zz[t] * v_basis[t][i]
                    bin_idx = self.pair_bins[i]
                    if self.num_bins > 0:
                        zeta = zeta + b_zz[bin_idx]
                    self._apply_zz_pair(orb_p=p, orb_q=q, angle=zeta)

            # Per-qubit phases
            for w in range(self.n_qubits):
                phi = params[idx]
                idx += 1
                qml.RZ(phi=phi, wires=w)

        # Circulant booster tiers with shared kappa per distance
        for d in self.circ_distances:
            if self.M <= 1:
                break
            kappa_d = params[idx]
            idx += 1
            for p_idx in range(self.M):
                q_idx = (p_idx + d) % self.M
                p_orb = self.orbital_order[p_idx]
                q_orb = self.orbital_order[q_idx]
                self._apply_xy_pair(orb_p=p_orb, orb_q=q_orb, angle=kappa_d)
