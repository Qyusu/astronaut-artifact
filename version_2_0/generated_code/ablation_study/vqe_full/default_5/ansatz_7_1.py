from typing import List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class ONBSU2CollExIBR2XYAGPpar(BaseVQEAnsatz):
    """ONB-SU2-CollEx-IBR-2XY-AGPpar ansatz.

    Design highlights (independent of number of qubits):
    - Hartree-Fock initialization in the computational basis.
    - Per-qubit SU(2) local rotations (compiled ONB-SU2).
    - Intra-band (occupied/virtual) spatial Givens (qml.OrbitalRotation) between neighbors.
    - Two-pass IsingXY mixer between occupied and virtual orbitals with bin-tied parameters;
      first pass includes compiled scalar-Jastrow (ZZ) wrappers.
    - Diagonal Jastrow (density-density surrogate) via ZZ chains per spatial band + on-site phase.
    - Collective exchange hybrid fallback: top-K spatial pairs with Heisenberg-like compiled XX+YY+ZZ.
    - Parity-split AGP-style pair transport via DoubleExcitation on even/odd spatial sublattices.

    Default hyperparameters aim at high accuracy on typical small molecules while keeping depth moderate.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor
        layers (int, optional): number of repeated macro-layers. Default: 1
        r_xy (int, optional): rank for global XY weights in first pass. Default: 4
        n_xy_bins (int, optional): number of distance bins for XY passes. Default: 4
        n_bands (int, optional): number of spatial bands for diagonal/transport terms. Default: 4
        include_coll_ex (bool, optional): include collective exchange hybrid block. Default: True
        k_coll_ex (int, optional): number of explicit spatial pairs in the hybrid CollEx block. Default: 8
        include_parity_transport (bool, optional): include parity-split pair transport. Default: True
        include_local_su2 (bool, optional): include per-qubit SU(2) locals. Default: True
        include_intra_band_givens (bool, optional): include intra-band Givens pre-rotations. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 1,
        r_xy: int = 4,
        n_xy_bins: int = 4,
        n_bands: int = 4,
        include_coll_ex: bool = True,
        k_coll_ex: int = 8,
        include_parity_transport: bool = True,
        include_local_su2: bool = True,
        include_intra_band_givens: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes from API (must use get_* methods only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        # Use device qubit count for wires, but rely on spin-orbital count for chemistry layout sizing
        # Fall back safely if get_spin_orbitals returns inconsistent number
        if n_spin_orbs != self.n_qubits:
            # prefer the circuit wire count; keep spatial definition consistent
            n_spin_orbs = self.n_qubits
        self.M_spatial: int = max(1, n_spin_orbs // 2)
        ne_total: int = self.hamiltonian.get_electrons()
        # Clamp to valid ranges
        self.M_occ: int = max(0, min(self.M_spatial, ne_total // 2))
        self.M_virt: int = max(0, self.M_spatial - self.M_occ)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.r_xy: int = max(1, int(r_xy))
        self.n_xy_bins: int = max(1, min(int(n_xy_bins), self.M_spatial))
        self.n_bands: int = max(1, min(int(n_bands), self.M_spatial))
        self.include_coll_ex: bool = bool(include_coll_ex)
        self.k_coll_ex_req: int = max(0, int(k_coll_ex))
        self.include_parity_transport: bool = bool(include_parity_transport)
        self.include_local_su2: bool = bool(include_local_su2)
        self.include_intra_band_givens: bool = bool(include_intra_band_givens)

        # Precompute structure
        self._bands: List[Tuple[int, int]] = self._partition_bands(self.M_spatial, self.n_bands)
        self._givens_pairs_occ: List[Tuple[int, int]] = []
        self._givens_pairs_virt: List[Tuple[int, int]] = []
        if self.include_intra_band_givens:
            # neighbor pairs within occupied and virtual segments
            if self.M_occ >= 2:
                self._givens_pairs_occ = [(i, i + 1) for i in range(self.M_occ - 1)]
            if self.M_virt >= 2:
                base = self.M_occ
                self._givens_pairs_virt = [(base + i, base + i + 1) for i in range(self.M_virt - 1)]

        # Build XY edges between occupied and virtual for both spins
        self._xy_edges: List[Tuple[int, int, int, int]] = self._build_xy_edges()

        # CollEx pairs (hybrid: top-K by nearest distance, deterministic)
        self._collex_pairs: List[Tuple[int, int]] = []
        if self.include_coll_ex and self.M_spatial >= 2:
            all_pairs: List[Tuple[int, int, int]] = []  # (dist, i, j)
            for i in range(self.M_spatial - 1):
                for j in range(i + 1, self.M_spatial):
                    all_pairs.append((j - i, i, j))
            all_pairs.sort(key=lambda x: x[0])
            k_eff = max(0, min(self.k_coll_ex_req, len(all_pairs)))
            self._collex_pairs = [(i, j) for _, i, j in all_pairs[:k_eff]]

        # Parity-split transport neighbor pairs per band and parity
        self._parity_transport_pairs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        if self.include_parity_transport and self.M_spatial >= 4:
            # For each band and parity in {0,1}, take i and i+2 if inside band
            for b_idx, (b_start, b_end) in enumerate(self._bands):
                for parity in (0, 1):
                    plist: List[Tuple[int, int]] = []
                    # first index with desired parity inside band
                    i0 = b_start if (b_start % 2 == parity) else b_start + 1
                    for i in range(i0, b_end - 2, 2):
                        j = i + 2
                        if j < b_end:
                            plist.append((i, j))
                    self._parity_transport_pairs[(b_idx, parity)] = plist

        # Parameter accounting per layer
        per_layer = 0
        self._section_sizes: Dict[str, int] = {}
        if self.include_local_su2:
            self._section_sizes["su2"] = 3 * self.n_qubits
            per_layer += self._section_sizes["su2"]
        else:
            self._section_sizes["su2"] = 0

        n_givens = len(self._givens_pairs_occ) + len(self._givens_pairs_virt)
        if self.include_intra_band_givens and n_givens > 0:
            self._section_sizes["givens"] = n_givens
            per_layer += n_givens
        else:
            self._section_sizes["givens"] = 0

        # XY first pass: r_xy globals + n_bins deltas + n_bins wrappers
        self._section_sizes["xy1_globals"] = self.r_xy
        self._section_sizes["xy1_deltas"] = self.n_xy_bins
        self._section_sizes["xy1_wrap"] = self.n_xy_bins
        per_layer += self.r_xy + self.n_xy_bins + self.n_xy_bins

        # Diagonal Jastrow: n_bands lambdas + onsite eta
        self._section_sizes["diag_jastrow"] = self.n_bands + 1
        per_layer += self.n_bands + 1

        # CollEx: single shared parameter (hybrid mode); only if any pair exists
        if self.include_coll_ex and len(self._collex_pairs) > 0:
            self._section_sizes["collex"] = 1
            per_layer += 1
        else:
            self._section_sizes["collex"] = 0

        # Parity transport: 2*n_bands parameters (even/odd)
        if self.include_parity_transport:
            self._section_sizes["parity_transport"] = 2 * self.n_bands
            per_layer += 2 * self.n_bands
        else:
            self._section_sizes["parity_transport"] = 0

        # XY second pass: n_bins
        self._section_sizes["xy2_bins"] = self.n_xy_bins
        per_layer += self.n_xy_bins

        self.params_per_layer: int = per_layer
        self.n_params = self.layers * self.params_per_layer

    def _partition_bands(self, m_spatial: int, n_bands: int) -> List[Tuple[int, int]]:
        # Contiguous partition of spatial orbitals [0, m_spatial)
        bands: List[Tuple[int, int]] = []
        size = m_spatial // n_bands
        rem = m_spatial % n_bands
        start = 0
        for b in range(n_bands):
            extra = 1 if b < rem else 0
            end = start + size + extra
            bands.append((start, end))
            start = end
        return bands

    def _build_xy_edges(self) -> List[Tuple[int, int, int, int]]:
        # Edges (u, v, bin, dist) between occupied and virtual orbitals of the same spin
        edges: List[Tuple[int, int, int, int]] = []
        if self.M_occ == 0 or self.M_virt == 0:
            return edges
        for spin in (0, 1):
            for i in range(self.M_occ):
                for j in range(self.M_occ, self.M_spatial):
                    dist = (j - i)
                    bin_idx = min(max(dist - 1, 0), self.n_xy_bins - 1)
                    u = 2 * i + spin
                    v = 2 * j + spin
                    # guard against wire overflow if n_qubits is odd
                    if u < self.n_qubits and v < self.n_qubits:
                        edges.append((u, v, bin_idx, dist))
        return edges

    def _zz(self, phi: float, w0: int, w1: int) -> None:
        # Compiled ZZ: exp(i phi Z⊗Z) up to a global phase
        qml.CNOT(wires=[w0, w1])
        qml.RZ(phi=phi, wires=w1)
        qml.CNOT(wires=[w0, w1])

    def _hf_prepare(self) -> None:
        # Prepare Hartree-Fock state: first ne_total spin-orbitals occupied
        ne_total = self.hamiltonian.get_electrons()
        occ_bits = [1 if i < min(self.n_qubits, ne_total) else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ONB-SU2-CollEx-IBR-2XY-AGPpar ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
        """
        # Initialize reference state
        self._hf_prepare()

        # Fast accessors
        nQ = self.n_qubits
        M = self.M_spatial

        # Iterate layers
        p_idx = 0
        for _layer in range(self.layers):
            # Section: local SU(2)
            if self._section_sizes["su2"] > 0:
                for q in range(nQ):
                    phi = params[p_idx + 0]
                    theta = params[p_idx + 1]
                    omega = params[p_idx + 2]
                    qml.Rot(phi=phi, theta=theta, omega=omega, wires=q)
                    p_idx += 3

            # Section: intra-band Givens (neighbor spatial pairs in occupied and virtual blocks)
            if self._section_sizes["givens"] > 0:
                for (i, j) in self._givens_pairs_occ:
                    phi = params[p_idx]
                    p_idx += 1
                    w = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
                    if max(w) < nQ:
                        qml.OrbitalRotation(phi=phi, wires=w)
                for (i, j) in self._givens_pairs_virt:
                    phi = params[p_idx]
                    p_idx += 1
                    w = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
                    if max(w) < nQ:
                        qml.OrbitalRotation(phi=phi, wires=w)

            # Section: XY first pass (globals + per-bin deltas + per-bin wrappers)
            xy1_globals: List[float] = []
            for _ in range(self._section_sizes["xy1_globals"]):
                xy1_globals.append(params[p_idx])
                p_idx += 1
            xy1_deltas: List[float] = []
            for _ in range(self._section_sizes["xy1_deltas"]):
                xy1_deltas.append(params[p_idx])
                p_idx += 1
            xy1_wraps: List[float] = []
            for _ in range(self._section_sizes["xy1_wrap"]):
                xy1_wraps.append(params[p_idx])
                p_idx += 1

            # Apply XY1 with compiled wrappers
            if len(self._xy_edges) > 0:
                denom = (M + 1)
                for (u, v, b, dist) in self._xy_edges:
                    # θ_eff = sum_j φ_j cos((j+1)π·dist/(M+1)) + δ_b
                    theta_eff = 0.0
                    for j in range(self.r_xy):
                        theta_eff += xy1_globals[j] * math.cos((j + 1) * math.pi * dist / denom)
                    theta_eff += xy1_deltas[b]
                    # Wrapper ZZ (compiled Jastrow around XY)
                    self._zz(phi=xy1_wraps[b], w0=u, w1=v)
                    qml.IsingXY(phi=theta_eff, wires=[u, v])

            # Section: Diagonal Jastrow (ZZ chains per band) + onsite RZ
            if self._section_sizes["diag_jastrow"] > 0:
                # per-band lambda
                diag_lambdas: List[float] = []
                for _ in range(self.n_bands):
                    diag_lambdas.append(params[p_idx])
                    p_idx += 1
                # onsite phase
                eta = params[p_idx]
                p_idx += 1

                # Onsite phase
                for q in range(nQ):
                    qml.RZ(phi=eta, wires=q)
                # ZZ chains inside each band, per spin
                for b_idx, (b_start, b_end) in enumerate(self._bands):
                    lam = diag_lambdas[b_idx]
                    if b_end - b_start >= 2:
                        for s in (0, 1):
                            for i in range(b_start, b_end - 1):
                                w0 = 2 * i + s
                                w1 = 2 * (i + 1) + s
                                if w1 < nQ:
                                    self._zz(phi=lam, w0=w0, w1=w1)

            # Section: CollEx hybrid (Heisenberg-like) with a single shared strength
            if self._section_sizes["collex"] > 0 and len(self._collex_pairs) > 0:
                xi = params[p_idx]
                p_idx += 1
                for (i, j) in self._collex_pairs:
                    for s in (0, 1):
                        wa = 2 * i + s
                        wb = 2 * j + s
                        if max(wa, wb) < nQ:
                            qml.IsingXY(phi=xi, wires=[wa, wb])
                            self._zz(phi=xi, w0=wa, w1=wb)

            # Section: Parity-split AGP pair transport
            if self._section_sizes["parity_transport"] > 0:
                # Read 2*n_bands parameters ordered by bands then parity=0,1
                kappa: Dict[Tuple[int, int], float] = {}
                for b_idx in range(self.n_bands):
                    for parity in (0, 1):
                        kappa[(b_idx, parity)] = params[p_idx]
                        p_idx += 1
                for b_idx, _rng in enumerate(self._bands):
                    for parity in (0, 1):
                        ang = kappa[(b_idx, parity)]
                        for (i, j) in self._parity_transport_pairs.get((b_idx, parity), []):
                            wires = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
                            if max(wires) < nQ:
                                qml.DoubleExcitation(phi=ang, wires=wires)

            # Section: XY second pass (per-bin)
            xy2_bins: List[float] = []
            for _ in range(self._section_sizes["xy2_bins"]):
                xy2_bins.append(params[p_idx])
                p_idx += 1
            if len(self._xy_edges) > 0:
                for (u, v, b, _dist) in self._xy_edges:
                    qml.IsingXY(phi=xy2_bins[b], wires=[u, v])

        # end layers
        # no measurements here
