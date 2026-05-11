from typing import cast, List, Tuple, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class RSBBGFinalAnsatz(BaseVQEAnsatz):
    """RSBB-G (final): Ring-SPB Banded-Backflow with Two‑Electron Safeguard

    Palindromic echoed block per layer:  H(+Θ/2) · F(+Θ) · H(−Θ/2)
    with components (spin-tied / spin-scalar where applicable):
      - U_loc: per-orbital phase (RZ on both spins)
      - U_J: spin-scalar Jastrow ZZ phases binned by spatial distance
      - U_EX: same-spin XY (SingleExcitation) on a screened sparse edge set
      - U_BG: banded Givens (OrbitalRotation) with shared angle per band distance
      - U_SPB^{ring}: singlet pair-breaking doubles arranged in commuting rings (one angle per ring)
      - U_DAX: optional (disabled by default in this implementation)

    Defaults aim for high accuracy within O(N)–O(N^2) resources and are device-topology agnostic.

    Args:
        device: target device wrapper (unused here, but kept for BaseVQEAnsatz compatibility)
        hamiltonian: molecular hamiltonian handle (only get_* methods are used)
        L (int, optional): number of echoed layers. Default 2.
        deg_ex (int, optional): per-orbital degree cap for sparse same-spin exchange edges. Default 2.
        w (int or None, optional): band width for banded Givens. If None, auto = 2 (or N_orb-1 in 2e safeguard).
        jastrow_bins (int, optional): number of distance bins for Jastrow; effectively min(jastrow_bins, N_orb-1). Default 2.
        deg_spb (int, optional): occupied-pair ring degree (uses (i, i+d) for d=1..deg_spb within occupied). Default 1.
        K (int, optional): number of disjoint virtual pairs per SPB ring. Default 2.
        enable_dax (bool, optional): enable DAX operator (not implemented here, kept False). Default False.

    Note:
        - Hartree–Fock reference is prepared assuming closed-shell: first N_e/2 spatial orbitals doubly occupied.
        - Two-electron safeguard: if N_e_active == 2, SPB rings and DAX are disabled, and w is set to full span (N_orb-1).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        deg_ex: int = 2,
        w: int | None = None,
        jastrow_bins: int = 2,
        deg_spb: int = 1,
        K: int = 2,
        enable_dax: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        n_qubits_hint = self.hamiltonian.get_n_qubits()
        n_spin_orb_active = self.hamiltonian.get_active_spin_orbitals()
        n_spin_orb_total = self.hamiltonian.get_spin_orbitals()
        self.n_qubits = n_spin_orb_active if n_spin_orb_active else (n_spin_orb_total if n_spin_orb_total else n_qubits_hint)
        self.n_orb = max(1, self.n_qubits // 2)

        # Electrons and two-electron safeguard
        n_e_active = self.hamiltonian.get_active_electrons()
        n_e_total = self.hamiltonian.get_electrons()
        self.n_e = n_e_active if n_e_active else n_e_total
        if self.n_e is None:
            self.n_e = 0
        self.n_alpha = max(0, (self.n_e // 2))
        self.n_beta = max(0, (self.n_e // 2))
        self.n_occ = min(self.n_orb, self.n_alpha)  # closed-shell assumption
        two_e_safeguard = (self.n_e == 2)

        # Hyperparameters with safe defaults
        self.L = max(1, int(L))
        self.deg_ex = max(0, int(deg_ex))
        self.jastrow_bins = max(0, int(jastrow_bins))
        self.deg_spb = max(0, int(deg_spb))
        self.K = max(0, int(K))
        self.enable_dax = bool(enable_dax) and (not two_e_safeguard)

        # Effective band width w
        if two_e_safeguard:
            eff_w_default = max(0, self.n_orb - 1)
        else:
            eff_w_default = 2
        self.w = eff_w_default if (w is None) else max(0, min(int(w), max(0, self.n_orb - 1)))

        # Effective Jastrow bins limited by geometry
        self.J_bins_eff = min(self.jastrow_bins, max(0, self.n_orb - 1))

        # Precompute structures
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # U_J: distance-binned pairs per bin d=1..J_bins_eff
        self.jastrow_pairs: List[List[Tuple[int, int]]] = self._build_jastrow_pairs(self.J_bins_eff)

        # U_EX: sparse same-spin exchange edges E_ex
        self.ex_edges: List[Tuple[int, int]] = self._build_ex_edges(self.deg_ex)

        # U_BG: bands distances d=1..w
        self.band_distances: List[int] = list(range(1, self.w + 1))

        # U_SPB^{ring}: rings over occupied pairs and K disjoint virtual pairs per ring
        if two_e_safeguard:
            self.spb_rings: List[Dict] = []
        else:
            self.spb_rings = self._build_spb_rings(self.deg_spb, self.K)

        # U_DAX: disabled by default (kept for completeness)
        self.dax_terms: List[Tuple[int, int, int]] = []
        if self.enable_dax:
            # Minimal placeholder stencil: empty by default to avoid incorrect operator synthesis.
            # Extend here in the future when a reliable controlled-XY is available.
            self.dax_terms = []

        # Parameter counting per block
        P_loc = self.n_orb
        P_J = self.J_bins_eff
        P_EX = len(self.ex_edges)
        P_BG = len(self.band_distances)
        P_DAX = len(self.dax_terms)
        P_SPB = len(self.spb_rings)
        self.P_block = P_loc + P_J + P_EX + P_BG + P_DAX + P_SPB
        self.n_params = self.L * self.P_block if self.P_block > 0 else self.L

        # Build index slices within a block
        self._offsets = {}
        off = 0
        self._offsets["loc"] = (off, off + P_loc)
        off += P_loc
        self._offsets["jastrow"] = (off, off + P_J)
        off += P_J
        self._offsets["ex"] = (off, off + P_EX)
        off += P_EX
        self._offsets["bg"] = (off, off + P_BG)
        off += P_BG
        self._offsets["dax"] = (off, off + P_DAX)
        off += P_DAX
        self._offsets["spb"] = (off, off + P_SPB)

    def _build_jastrow_pairs(self, J_bins_eff: int) -> List[List[Tuple[int, int]]]:
        pairs_per_bin: List[List[Tuple[int, int]]] = []
        for d in range(1, J_bins_eff + 1):
            bin_pairs: List[Tuple[int, int]] = []
            for p in range(0, self.n_orb - d):
                q = p + d
                bin_pairs.append((p, q))
            pairs_per_bin.append(bin_pairs)
        return pairs_per_bin

    def _build_ex_edges(self, deg_ex: int) -> List[Tuple[int, int]]:
        edges = set()
        if deg_ex <= 0:
            return []
        for p in range(self.n_orb):
            for d in range(1, deg_ex + 1):
                q = p + d
                if q < self.n_orb:
                    a = (p, q) if p < q else (q, p)
                    edges.add(a)
                q2 = p - d
                if q2 >= 0:
                    a = (q2, p) if q2 < p else (p, q2)
                    edges.add(a)
        return sorted(edges)

    def _build_spb_rings(self, deg_spb: int, K: int) -> List[Dict]:
        rings: List[Dict] = []
        if deg_spb <= 0 or self.n_occ < 2 or (self.n_orb - self.n_occ) < 2 or K <= 0:
            return rings
        # Occupied pairs: (i, i+d_occ) for d_occ=1..deg_spb
        for d_occ in range(1, deg_spb + 1):
            for i in range(0, self.n_occ - d_occ):
                j = i + d_occ
                # Select up to K disjoint virtual pairs (a, b) from contiguous virtual region
                virt_start = self.n_occ
                virt_end = self.n_orb
                pairs: List[Tuple[int, int]] = []
                a = virt_start
                while a + 1 < virt_end and len(pairs) < K:
                    b = a + 1
                    pairs.append((a, b))
                    a += 2
                if pairs:
                    rings.append({"occ": (i, j), "virt_pairs": pairs})
        return rings

    def _apply_block(self, params_block: qml.numpy.ndarray, scale: float) -> None:
        # Unpack block slices
        i0, i1 = self._offsets["loc"]
        j0, j1 = self._offsets["jastrow"]
        e0, e1 = self._offsets["ex"]
        b0, b1 = self._offsets["bg"]
        d0, d1 = self._offsets["dax"]
        s0, s1 = self._offsets["spb"]

        # U_loc: per spatial orbital phase on both spins, with 1/2 inside definition
        # RZ_{pα}(φ_p/2) RZ_{pβ}(φ_p/2)
        for p in range(self.n_orb):
            phi_p = params_block[i0 + p] if (i1 - i0) > p else 0.0
            ang = scale * (phi_p / 2.0)
            qml.RZ(phi=ang, wires=self._alpha(p))
            qml.RZ(phi=ang, wires=self._beta(p))

        # U_J: spin-scalar ZZ, binned by distance. Each Pauli-ZZ uses IsingZZ with angle χ/2
        for d_idx, bin_pairs in enumerate(self.jastrow_pairs):
            if d_idx >= (j1 - j0):
                break
            chi_d = params_block[j0 + d_idx]
            zz_angle = scale * (chi_d / 2.0)
            for (p, q) in bin_pairs:
                qml.IsingZZ(phi=zz_angle, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=zz_angle, wires=[self._alpha(p), self._beta(q)])
                qml.IsingZZ(phi=zz_angle, wires=[self._beta(p), self._alpha(q)])
                qml.IsingZZ(phi=zz_angle, wires=[self._beta(p), self._beta(q)])

        # U_EX: same-spin XY via SingleExcitation on selected edges, shared angle per edge and spin channel
        for k, (p, q) in enumerate(self.ex_edges):
            if k >= (e1 - e0):
                break
            theta = scale * params_block[e0 + k]
            # alpha channel
            qml.SingleExcitation(phi=theta, wires=[self._alpha(p), self._alpha(q)])
            # beta channel
            qml.SingleExcitation(phi=theta, wires=[self._beta(p), self._beta(q)])

        # U_BG: Givens rotations (spin-adapted) with shared angle per distance band
        for d_idx, dist in enumerate(self.band_distances):
            if d_idx >= (b1 - b0):
                break
            gamma_d = scale * params_block[b0 + d_idx]
            for p in range(0, self.n_orb - dist):
                pa = self._alpha(p)
                pb = self._beta(p)
                qa = self._alpha(p + dist)
                qb = self._beta(p + dist)
                qml.OrbitalRotation(phi=gamma_d, wires=[pa, pb, qa, qb])

        # U_DAX: disabled (placeholder)
        if d1 - d0 > 0 and self.dax_terms:
            # Future: implement controlled-XY styles when available
            pass

        # U_SPB^{ring}: singlet pair-breaking doubles; one shared λ per ring over K disjoint (a,b)
        for r_idx, ring in enumerate(self.spb_rings):
            if r_idx >= (s1 - s0):
                break
            lam = scale * params_block[s0 + r_idx]
            i, j = ring["occ"]
            for (a, b) in ring["virt_pairs"]:
                # Singlet-combination via two DoubleExcitation with opposite sign (Trotterized)
                # Channel 1: iα, jβ -> aα, bβ
                qml.DoubleExcitation(phi=lam, wires=[self._alpha(i), self._beta(j), self._alpha(a), self._beta(b)])
                # Channel 2: iβ, jα -> aβ, bα with opposite sign
                qml.DoubleExcitation(phi=-lam, wires=[self._beta(i), self._alpha(j), self._beta(a), self._alpha(b)])

    def _prepare_hf_reference(self) -> None:
        # Closed-shell HF: fill first n_occ spatial orbitals with both spins
        for p in range(self.n_occ):
            qml.PauliX(wires=self._alpha(p))
            qml.PauliX(wires=self._beta(p))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the RSBB-G (final) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Updated externally; do not reassign.
        """
        # Prepare HF reference
        self._prepare_hf_reference()

        # Apply L echoed blocks with tied parameters and palindromic echo
        for ell in range(self.L):
            base = ell * self.P_block if self.P_block > 0 else 0
            p_block = params[base : base + self.P_block] if self.P_block > 0 else params[base : base + 1]
            # H(+Θ/2)
            self._apply_block(params_block=p_block, scale=0.5)
            # F(+Θ)
            self._apply_block(params_block=p_block, scale=1.0)
            # H(−Θ/2)
            self._apply_block(params_block=p_block, scale=-0.5)
