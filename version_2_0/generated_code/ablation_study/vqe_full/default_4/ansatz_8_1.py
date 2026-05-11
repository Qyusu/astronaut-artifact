from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress deprecation warnings related to NumPy 2.0 __array_wrap__ signature
warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)


class S2UG1CRUGABRhoAnsatz(BaseVQEAnsatz):
    """S2-UG1 + CRUG≥2 with Layerwise-Scaled ABρ (Spin‑adapted CAS HEA)

    A spin-adapted, active-space hardware-efficient ansatz implementing:
      - Hartree-Fock reference preparation
      - Seed pair excitations (UG seeds) and intra-orbital ZZ seeds
      - UG1 layer: XX+YY ring/chain within each spin sector with a tied angle
      - Layered CRUG with ABρ echo and S·S Jastrow per inter-orbital pair distance

    Design choices (concise):
      - Spatial orbitals m = n_qubits//2. Spin mapping is interleaved by default: (P↑, P↓) → wires (2P, 2P+1).
      - S·S Jastrow per spatial pair (P,Q) is realized as two Heisenberg interactions on spin-aligned wires:
          (2P, 2Q) and (2P+1, 2Q+1), sharing the same coefficient.
      - R_{XX+YY}(θ) is implemented as IsingXX(θ) followed by IsingYY(θ), since XX and YY commute.
      - e^{-i α S·S} = e^{-i α/4 (XX+YY+ZZ)} is compiled as IsingXX(α/2) → IsingYY(α/2) → IsingZZ(α/2).
      - CRUG angles are tied per distance d and reused across layers with layerwise scales and an echo factor ρ.

    Hyperparameters use safe, conservative defaults and are independent of qubit count.

    Args:
        device: execution device (provided by framework)
        hamiltonian: MolecularHamiltonian
        layers (int): total number of layers (>=1). Default 3.
        max_crug_distance (Optional[int]): max spatial distance d used in CRUG and Jastrow for layers >=2.
            If None, set to min(3, m-1).
        jastrow_l1_max_distance (int): max distance used for the L=1 Jastrow. Default 1 (nearest neighbours).
        echo_rhos (Optional[List[float]]): echo factors ρ for layers 2..L. If None, set to 0.8 for each.
        interleaved_spin (bool): if True, wires are [P↑, P↓, (P+1)↑, (P+1)↓, ...]. If False, spin-blocked
            ordering [all ↑ then all ↓]. Default True.
        use_seed (bool): include seed excitations and intra-orbital ZZ on detected occupied→virtual pairs. Default True.
        theta_layer_scale_base (float): base scale for CRUG angles at layer 2. Default 1.0.
        theta_layer_decay (float): per-layer decay for CRUG angles beyond layer 2. Default 0.7.
        alpha_layer_scale_base (float): base scale for Jastrow at layer 2. Default 1.0.
        alpha_layer_decay (float): per-layer decay for Jastrow beyond layer 2. Default 0.7.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        max_crug_distance: Optional[int] = None,
        jastrow_l1_max_distance: int = 1,
        echo_rhos: Optional[List[float]] = None,
        interleaved_spin: bool = True,
        use_seed: bool = True,
        theta_layer_scale_base: float = 1.0,
        theta_layer_decay: float = 0.7,
        alpha_layer_scale_base: float = 1.0,
        alpha_layer_decay: float = 0.7,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Basic sizes
        self.n_spin_orbitals = self.n_qubits
        self.n_spin_orbitals = self.n_qubits
        self.n_spatial_orbitals = max(1, self.n_spin_orbitals // 2)
        self.n_electrons = int(self.hamiltonian.get_electrons())
        self.n_alpha = max(0, self.n_electrons // 2)
        self.n_beta = max(0, self.n_electrons - self.n_alpha)

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.interleaved_spin = bool(interleaved_spin)
        self.use_seed = bool(use_seed)

        # Distances
        m = self.n_spatial_orbitals
        self.max_crug_distance = (min(3, max(1, m - 1)) if max_crug_distance is None else max(1, min(max_crug_distance, max(1, m - 1))))
        self.jastrow_l1_max_distance = max(0, min(int(jastrow_l1_max_distance), max(0, m - 1)))

        # Echo rhos for layers 2..L
        if self.layers >= 2:
            if echo_rhos is None:
                self.echo_rhos = [0.8 for _ in range(self.layers - 1)]
            else:
                if len(echo_rhos) < self.layers - 1:
                    # pad with last value if not enough provided
                    last = echo_rhos[-1] if echo_rhos else 0.8
                    self.echo_rhos = list(echo_rhos) + [last] * (self.layers - 1 - len(echo_rhos))
                else:
                    self.echo_rhos = echo_rhos[: self.layers - 1]
        else:
            self.echo_rhos = []

        # Layerwise scales (CRUG >= 2)
        self.theta_layer_scale_base = float(theta_layer_scale_base)
        self.theta_layer_decay = float(theta_layer_decay)
        self.alpha_layer_scale_base = float(alpha_layer_scale_base)
        self.alpha_layer_decay = float(alpha_layer_decay)

        # Seed pair count (occupied → virtual) in spatial index convention
        occ_spatial = min(self.n_spatial_orbitals, max(0, self.n_electrons // 2))
        virt_spatial = max(0, self.n_spatial_orbitals - occ_spatial)
        self.k_ref = 0
        if self.use_seed and self.n_spatial_orbitals >= 2 and occ_spatial > 0 and virt_spatial > 0:
            self.k_ref = min(occ_spatial, virt_spatial)
        else:
            self.k_ref = 0

        # Parameter layout (tied across layers and distances where specified):
        # [ seed_theta[k_ref], seed_phi[k_ref], ug1_theta[1], crug_theta[d=1..D], jastrow_alpha_l1[1], jastrow_alpha_dist[d=1..D] ]
        self._idx_seed_theta_start = 0
        self._idx_seed_phi_start = self._idx_seed_theta_start + self.k_ref
        self._idx_ug1_theta = self._idx_seed_phi_start + self.k_ref
        self._idx_crug_theta_start = self._idx_ug1_theta + 1
        self._idx_alpha_l1 = self._idx_crug_theta_start + self.max_crug_distance
        self._idx_alpha_dist_start = self._idx_alpha_l1 + 1
        self.n_params = self._idx_alpha_dist_start + self.max_crug_distance

    # --------------------- internal helpers ---------------------
    def _sp_wire(self, P: int, spin: int) -> int:
        """Map (spatial index P, spin 0=up/1=down) → wire index."""
        if self.interleaved_spin:
            return 2 * P + spin
        else:
            # spin-blocked: [all up (0..m-1), all down (m..2m-1)]
            base = 0 if spin == 0 else self.n_spatial_orbitals
            return base + P

    @staticmethod
    def _apply_xxyy(theta: float, wires: Tuple[int, int]) -> None:
        """Apply commuting XX and YY rotations with same angle θ:
        U = e^{-i θ/2 XX} e^{-i θ/2 YY} = e^{-i θ/2 (XX+YY)}.
        """
        qml.IsingXX(theta, wires=wires)
        qml.IsingYY(theta, wires=wires)

    @staticmethod
    def _apply_heisenberg(alpha: float, wires: Tuple[int, int]) -> None:
        """Apply e^{-i α S·S} with S·S = (1/4)(XX+YY+ZZ):
        choose angles β = α/2 so that product equals e^{-i α/4 (XX+YY+ZZ)}.
        """
        beta = 0.5 * alpha
        qml.IsingXX(beta, wires=wires)
        qml.IsingYY(beta, wires=wires)
        qml.IsingZZ(beta, wires=wires)

    def _layer_scales(self) -> Tuple[List[float], List[float]]:
        """Return per-layer scales s_theta[ell>=2], s_alpha[ell>=2]."""
        s_theta = []
        s_alpha = []
        if self.layers >= 2:
            for l in range(2, self.layers + 1):
                dt = l - 2
                s_theta.append(self.theta_layer_scale_base * (self.theta_layer_decay ** dt))
                s_alpha.append(self.alpha_layer_scale_base * (self.alpha_layer_decay ** dt))
        return s_theta, s_alpha

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-UG1 + CRUG≥2 with ABρ echo ansatz.

        Args:
            params (qml.numpy.ndarray): flat tensor of length n_params.
                Indexing (do not modify params object):
                  0..k_ref-1              → seed UG angles (θ_seed)
                  k_ref..2*k_ref-1        → seed intra-orbital ZZ angles (φ_seed)
                  next (1)                → UG1 tied angle (θ_ug1)
                  next (D)                → CRUG tied angles per distance d=1..D (θ_d)
                  next (1)                → Jastrow L1 amplitude (α1)
                  next (D)                → Jastrow distance-tied amplitudes d=1..D (α_d)
        """
        m = self.n_spatial_orbitals
        if m <= 0:
            return

        # Prepare Hartree-Fock reference |Φ_HF> by flipping first n_electrons JW-occupied wires
        ne = min(self.n_electrons, self.n_qubits)
        for w in range(ne):
            qml.X(wires=w)

        # Index cursor helpers
        idx_seed_theta = self._idx_seed_theta_start
        idx_seed_phi = self._idx_seed_phi_start
        idx_ug1 = self._idx_ug1_theta
        idx_crug = self._idx_crug_theta_start
        idx_alpha1 = self._idx_alpha_l1
        idx_alpha_dist = self._idx_alpha_dist_start

        # Seed excitations and intra-orbital ZZ seeds
        if self.k_ref > 0:
            for k in range(self.k_ref):
                i_sp = k
                a_sp = (self.n_electrons // 2) + k
                # UG seed on both spin channels
                theta_seed = params[idx_seed_theta + k]
                for spin in (0, 1):
                    wi = self._sp_wire(i_sp, spin)
                    wa = self._sp_wire(a_sp, spin)
                    self._apply_xxyy(theta_seed, (wi, wa))
                # Intra-orbital ZZ seed on (i_sp) and (a_sp)
                phi_seed = params[idx_seed_phi + k]
                qml.IsingZZ(phi_seed, wires=(self._sp_wire(i_sp, 0), self._sp_wire(i_sp, 1)))
                qml.IsingZZ(phi_seed, wires=(self._sp_wire(a_sp, 0), self._sp_wire(a_sp, 1)))

        # UG1: tied XX+YY chain per spin sector
        if m >= 2:
            theta_ug1 = params[idx_ug1]
            for spin in (0, 1):
                for P in range(m - 1):
                    w0 = self._sp_wire(P, spin)
                    w1 = self._sp_wire(P + 1, spin)
                    self._apply_xxyy(theta_ug1, (w0, w1))

        # L=1 Jastrow on selected pairs (by distance up to jastrow_l1_max_distance)
        if self.jastrow_l1_max_distance > 0:
            alpha1 = params[idx_alpha1]
            for d in range(1, self.jastrow_l1_max_distance + 1):
                for P in range(0, m - d):
                    Q = P + d
                    # Apply S·S on spin-aligned wires (↑↑ and ↓↓)
                    self._apply_heisenberg(alpha1, (self._sp_wire(P, 0), self._sp_wire(Q, 0)))
                    self._apply_heisenberg(alpha1, (self._sp_wire(P, 1), self._sp_wire(Q, 1)))

        # Layers >= 2: CRUG with ABρ echo and distance-tied Jastrow
        if self.layers >= 2 and m >= 2:
            s_theta_layers, s_alpha_layers = self._layer_scales()
            D = self.max_crug_distance
            # Distance-tied base parameters (global across layers)
            theta_d = [params[idx_crug + d] for d in range(D)]
            alpha_d = [params[idx_alpha_dist + d] for d in range(D)]

            for layer_idx in range(self.layers - 1):  # 0..(L-2) representing layers 2..L
                s_th = s_theta_layers[layer_idx]
                s_al = s_alpha_layers[layer_idx]
                rho = self.echo_rhos[layer_idx] if layer_idx < len(self.echo_rhos) else 0.8

                # A-part: forward UG (XX+YY) per distance on both spins
                for d in range(1, D + 1):
                    ang = s_th * theta_d[d - 1]
                    for P in range(0, m - d):
                        Q = P + d
                        for spin in (0, 1):
                            self._apply_xxyy(ang, (self._sp_wire(P, spin), self._sp_wire(Q, spin)))

                # B-part: Jastrow S·S per distance (↑↑ and ↓↓)
                for d in range(1, D + 1):
                    a = s_al * alpha_d[d - 1]
                    for P in range(0, m - d):
                        Q = P + d
                        self._apply_heisenberg(a, (self._sp_wire(P, 0), self._sp_wire(Q, 0)))
                        self._apply_heisenberg(a, (self._sp_wire(P, 1), self._sp_wire(Q, 1)))

                # ρ-echo: partial inverse UG (angle scaled by ρ, opposite sign via order reversal)
                # Since XX and YY commute with themselves across pairs that are disjoint but not generally across all,
                # we implement the echo as a same-order application with reduced angle ρ·ang for stability.
                for d in range(1, D + 1):
                    ang_echo = -rho * s_th * theta_d[d - 1]
                    for P in range(0, m - d):
                        Q = P + d
                        for spin in (0, 1):
                            self._apply_xxyy(ang_echo, (self._sp_wire(P, spin), self._sp_wire(Q, spin)))
