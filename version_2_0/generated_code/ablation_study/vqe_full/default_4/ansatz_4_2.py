from typing import Optional, List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class S2UGResGEMABrho(BaseVQEAnsatz):
    """S2-UG-ResGEM-ABρ (adaptive-compression, routing-aware) ansatz.

    Spin-adapted construction with:
      - HF reference state preparation
      - Geminal seed (spin-tied single-excitation pair mixers + paired-Z on involved orbitals)
      - Compressed UG mixer on CAS (rank r via data-driven policy; here default heuristic)
      - Distance-binned ResGEM mixers (XY) and magnitude-weighted Jastrow (paired ZZ)
      - Alternating A/B echoed layers with trainable AB-level rho scalars
      - Optional sparse CAS–environment bridges (two buckets)

    Defaults are chosen to provide high accuracy across small/medium CAS problems while
    remaining routing-aware.

    Args:
        device: execution backend (provided by the framework)
        hamiltonian: MolecularHamiltonian (use only allowed methods)
        L (int): total number of layers including the first (non-echoed) layer. Default 4.
        ug_depth (int): repetitions of the compressed UG schedule in layer 1. Default 2.
        ug_epsilon (float): retained-weight threshold for UG compression (heuristic here). Default 1e-4.
        ug_rank (Optional[int]): manually set retained rank r for UG; overrides ug_epsilon if given. Default None.
        cas_size (Optional[int]): number of spatial orbitals in CAS; default uses active orbitals if available. Default None.
        seed_mode (str): 'adjacent' or 'all' occupied-virtual seed pairing inside CAS. Default 'adjacent'.
        jastrow_weighting (str): 'distance' or 'uniform' magnitude proxy; distance uses weight 1/d^alpha. Default 'distance'.
        weight_alpha (float): exponent alpha for distance weights in Jastrow when jastrow_weighting='distance'. Default 1.0.
        bridge_degree (int): number of bridge buckets to environment (max 2 supported). Default 2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 4,
        ug_depth: int = 2,
        ug_epsilon: float = 1e-4,
        ug_rank: Optional[int] = None,
        cas_size: Optional[int] = None,
        seed_mode: str = "adjacent",
        jastrow_weighting: str = "distance",
        weight_alpha: float = 1.0,
        bridge_degree: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (use only allowed methods)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)

        ne = self.hamiltonian.get_active_electrons()
        if not isinstance(ne, int) or ne <= 0:
            ne = self.hamiltonian.get_electrons()
        self.n_electrons: int = max(0, int(ne))

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.ug_depth: int = max(0, int(ug_depth))
        self.ug_epsilon: float = float(ug_epsilon)
        self.ug_rank: Optional[int] = int(ug_rank) if isinstance(ug_rank, int) and ug_rank > 0 else None
        self.seed_mode: str = seed_mode if seed_mode in ("adjacent", "all") else "adjacent"
        self.jastrow_weighting: str = jastrow_weighting if jastrow_weighting in ("distance", "uniform") else "distance"
        self.weight_alpha: float = float(weight_alpha)
        self.bridge_degree: int = 2 if int(bridge_degree) >= 2 else max(0, int(bridge_degree))

        # CAS size selection
        if isinstance(cas_size, int) and cas_size > 0:
            cas_spatial = min(self.n_spatial, cas_size)
        else:
            act_orb = self.hamiltonian.get_active_orbitals()
            if isinstance(act_orb, int) and act_orb > 0:
                cas_spatial = min(self.n_spatial, act_orb)
            else:
                cas_spatial = min(self.n_spatial, 6 if self.n_spatial >= 6 else self.n_spatial)
        self.cas_size: int = max(1, cas_spatial)

        # CAS and environment orbitals (spatial indices)
        self.cas_orbitals: List[int] = list(range(self.cas_size))
        self.env_orbitals: List[int] = [p for p in range(self.n_spatial) if p not in self.cas_orbitals]

        # Occupation partition (closed-shell default)
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons // 2
        n_docc = min(self.cas_size, min(n_alpha, n_beta))
        self.occ_cas: List[int] = list(range(n_docc))
        self.virt_cas: List[int] = [p for p in self.cas_orbitals if p >= n_docc]

        # Seed occ-virt pairs
        self.seed_pairs: List[Tuple[int, int]] = []
        if len(self.occ_cas) > 0 and len(self.virt_cas) > 0:
            if self.seed_mode == "all":
                for i in self.occ_cas:
                    for a in self.virt_cas:
                        self.seed_pairs.append((i, a))
            else:
                k = min(len(self.occ_cas), len(self.virt_cas))
                for t in range(k):
                    self.seed_pairs.append((self.occ_cas[t], self.virt_cas[t]))

        # Nearest-neighbour pairs in CAS (used in echoed layers)
        self.nn_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.cas_size - 1)]

        # Distance-binned CAS pairs and weights for Jastrow/ResGEM
        self.cas_pairs_bins: Dict[int, List[Tuple[int, int]]] = {0: [], 1: [], 2: []}
        self.jastrow_weights: Dict[Tuple[int, int], float] = {}
        for p in range(self.cas_size):
            for q in range(p + 1, self.cas_size):
                d = abs(p - q)
                if d == 1:
                    b = 0
                elif d in (2, 3):
                    b = 1
                else:
                    b = 2
                self.cas_pairs_bins[b].append((p, q))
                if self.jastrow_weighting == "distance":
                    w = 1.0 / (float(d) ** max(1e-9, self.weight_alpha))
                else:
                    w = 1.0
                self.jastrow_weights[(p, q)] = w

        # Compressed UG pair set for layer 1 (rank r selection by heuristic retained-weight)
        candidate_pairs: List[Tuple[int, int]] = []
        scores: List[float] = []
        for p in range(self.cas_size):
            for q in range(p + 1, self.cas_size):
                d = abs(p - q)
                s = 1.0 / (float(d) ** 2.0)  # prioritize short-range mixers
                candidate_pairs.append((p, q))
                scores.append(s)
        if len(scores) == 0:
            self.ug_pairs: List[Tuple[int, int]] = []
        else:
            scores_arr = np.array(scores, dtype=float)
            weights = scores_arr / max(1e-12, np.sum(scores_arr))
            order = np.argsort(-weights)  # descending
            if self.ug_rank is not None:
                r_sel = max(1, min(int(self.ug_rank), len(candidate_pairs)))
            else:
                cumw = 0.0
                r_sel = 0
                for idx in order:
                    cumw += weights[idx]
                    r_sel += 1
                    if cumw >= 1.0 - float(self.ug_epsilon):
                        break
                r_sel = max(1, min(r_sel, len(candidate_pairs)))
            self.ug_pairs = [candidate_pairs[int(order[k])] for k in range(r_sel)]

        # AB blocks: number of AB rho scalars
        n_echo = max(0, self.L - 1)
        self.n_ab_blocks: int = (n_echo + 1) // 2 if n_echo > 0 else 0

        # Bridge edges: two buckets to the first two env orbitals if present
        self.bridge_E: Dict[int, List[Tuple[int, int]]] = {1: [], 2: []}
        if len(self.env_orbitals) > 0 and self.bridge_degree > 0:
            target1 = self.env_orbitals[0]
            target2 = self.env_orbitals[1] if len(self.env_orbitals) > 1 and self.bridge_degree >= 2 else None
            for p in self.cas_orbitals:
                self.bridge_E[1].append((p, target1))
                if target2 is not None:
                    self.bridge_E[2].append((p, target2))
        self.have_bridges: bool = any(len(v) > 0 for v in self.bridge_E.values())

        # Build parameter indexing
        self.param_slices: Dict[str, slice] = {}
        idx = 0

        # Seed parameters
        self.n_seed = len(self.seed_pairs)
        if self.n_seed > 0:
            self.param_slices["seed_theta"] = slice(idx, idx + self.n_seed)
            idx += self.n_seed
            self.param_slices["seed_phi"] = slice(idx, idx + self.n_seed)
            idx += self.n_seed

        # Compressed UG angles in layer 1
        ug_count = self.ug_depth * len(self.ug_pairs)
        if ug_count > 0:
            self.param_slices["ug_theta_l1"] = slice(idx, idx + ug_count)
            idx += ug_count

        # ResGEM and Jastrow in layer 1 (3 bins each)
        self.param_slices["resgem_l1"] = slice(idx, idx + 3)
        idx += 3
        self.param_slices["jastrow_l1"] = slice(idx, idx + 3)
        idx += 3

        # AB rho scalars (one per AB block)
        if self.n_ab_blocks > 0:
            self.param_slices["rho_ab"] = slice(idx, idx + self.n_ab_blocks)
            idx += self.n_ab_blocks

        # Echoed layers (ℓ=2..L)
        for ell in range(2, self.L + 1):
            key_theta = f"theta_l{ell}"
            key_res = f"resgem_l{ell}"
            key_jas = f"jastrow_l{ell}"
            key_gam = f"gamma_l{ell}"
            tcnt = len(self.nn_pairs)
            if tcnt > 0:
                self.param_slices[key_theta] = slice(idx, idx + tcnt)
                idx += tcnt
            self.param_slices[key_res] = slice(idx, idx + 3)
            idx += 3
            self.param_slices[key_jas] = slice(idx, idx + 3)
            idx += 3
            self.param_slices[key_gam] = slice(idx, idx + self.cas_size)
            idx += self.cas_size

        # Bridges per layer (ℓ=1..L), per bucket (up to 2): shared XY and ZZ
        if self.have_bridges:
            for ell in range(1, self.L + 1):
                bcnt = 2 if len(self.bridge_E[2]) > 0 else (1 if len(self.bridge_E[1]) > 0 else 0)
                if bcnt > 0:
                    self.param_slices[f"bridge_theta_l{ell}"] = slice(idx, idx + bcnt)
                    idx += bcnt
                    self.param_slices[f"bridge_lambda_l{ell}"] = slice(idx, idx + bcnt)
                    idx += bcnt

        # Total trainable parameters
        self.n_params: int = idx

    # ------------- Wire helpers -------------
    def _up(self, p: int) -> int:
        return 2 * p

    def _dn(self, p: int) -> int:
        return 2 * p + 1

    def _hf_bitstring(self) -> np.ndarray:
        bits = np.zeros((self.n_qubits,), dtype=int)
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons // 2
        for p in range(min(self.n_spatial, n_alpha)):
            u = self._up(p)
            if u < self.n_qubits:
                bits[u] = 1
        for p in range(min(self.n_spatial, n_beta)):
            d = self._dn(p)
            if d < self.n_qubits:
                bits[d] = 1
        return bits

    # ------------- Gate building blocks -------------
    def _single_exc_pair(self, angle, p: int, q: int) -> None:
        qml.SingleExcitation(angle, wires=[self._up(p), self._up(q)])
        qml.SingleExcitation(angle, wires=[self._dn(p), self._dn(q)])

    def _resgem_pair_xy(self, angle, p: int, q: int) -> None:
        qml.SingleExcitation(angle, wires=[self._up(p), self._up(q)])
        qml.SingleExcitation(angle, wires=[self._dn(p), self._dn(q)])

    def _paired_ZZ_same_orbital(self, phi, p: int) -> None:
        qml.IsingZZ(phi, wires=[self._up(p), self._dn(p)])

    def _paired_ZZ_between(self, lam_eff, p: int, q: int) -> None:
        phi = lam_eff / 2.0
        qml.IsingZZ(phi, wires=[self._up(p), self._up(q)])
        qml.IsingZZ(phi, wires=[self._up(p), self._dn(q)])
        qml.IsingZZ(phi, wires=[self._dn(p), self._up(q)])
        qml.IsingZZ(phi, wires=[self._dn(p), self._dn(q)])

    def _paired_RZ(self, gamma, p: int) -> None:
        qml.RZ(gamma, wires=self._up(p))
        qml.RZ(gamma, wires=self._dn(p))

    # ------------- Circuit -------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-UG-ResGEM-ABρ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # HF reference state
        qml.BasisState(state=self._hf_bitstring(), wires=list(range(self.n_qubits)))

        def get(name: str) -> qml.numpy.ndarray:
            sl = self.param_slices.get(name, None)
            if sl is None:
                return qml.numpy.array([])
            return params[sl]

        # Seed layer: geminal seed (spin-tied XY + paired-Z on involved orbitals)
        if self.n_seed > 0:
            th_s = get("seed_theta")
            ph_s = get("seed_phi")
            for k, (i, a) in enumerate(self.seed_pairs):
                self._single_exc_pair(angle=th_s[k], p=i, q=a)
                self._paired_ZZ_same_orbital(phi=ph_s[k], p=i)
                self._paired_ZZ_same_orbital(phi=ph_s[k], p=a)

        # Compressed UG on CAS (layer 1)
        ug_s = get("ug_theta_l1")
        if ug_s.size > 0 and len(self.ug_pairs) > 0:
            cur = 0
            for _ in range(self.ug_depth):
                for (p, q) in self.ug_pairs:
                    self._single_exc_pair(angle=ug_s[cur], p=p, q=q)
                    cur += 1

        # ResGEM and Jastrow (layer 1)
        res1 = get("resgem_l1")
        if res1.size == 3:
            for b in (0, 1, 2):
                ang = res1[b]
                for (p, q) in self.cas_pairs_bins[b]:
                    self._resgem_pair_xy(angle=ang, p=p, q=q)
        jas1 = get("jastrow_l1")
        if jas1.size == 3:
            for b in (0, 1, 2):
                lam = jas1[b]
                for (p, q) in self.cas_pairs_bins[b]:
                    w = self.jastrow_weights[(p, q)]
                    self._paired_ZZ_between(lam_eff=lam * w, p=p, q=q)

        # AB rho scalars
        rho_ab = get("rho_ab")

        # Echoed layers 2..L with AB ordering and rho echo
        for ell in range(2, self.L + 1):
            th = get(f"theta_l{ell}")
            rz = get(f"resgem_l{ell}")
            jl = get(f"jastrow_l{ell}")
            gm = get(f"gamma_l{ell}")

            # Forward XY on NN pairs
            if th.size == len(self.nn_pairs):
                for k, (p, q) in enumerate(self.nn_pairs):
                    self._single_exc_pair(angle=th[k], p=p, q=q)

            # A/B ordering toggle
            is_A = (ell % 2 == 0)
            if is_A:
                # ResGEM then Jastrow
                if rz.size == 3:
                    for b in (0, 1, 2):
                        ang = rz[b]
                        for (p, q) in self.cas_pairs_bins[b]:
                            self._resgem_pair_xy(angle=ang, p=p, q=q)
                if jl.size == 3:
                    for b in (0, 1, 2):
                        lam = jl[b]
                        for (p, q) in self.cas_pairs_bins[b]:
                            w = self.jastrow_weights[(p, q)]
                            self._paired_ZZ_between(lam_eff=lam * w, p=p, q=q)
            else:
                # Jastrow then ResGEM
                if jl.size == 3:
                    for b in (0, 1, 2):
                        lam = jl[b]
                        for (p, q) in self.cas_pairs_bins[b]:
                            w = self.jastrow_weights[(p, q)]
                            self._paired_ZZ_between(lam_eff=lam * w, p=p, q=q)
                if rz.size == 3:
                    for b in (0, 1, 2):
                        ang = rz[b]
                        for (p, q) in self.cas_pairs_bins[b]:
                            self._resgem_pair_xy(angle=ang, p=p, q=q)

            # Echo with AB-level rho
            if th.size == len(self.nn_pairs) and self.L >= 2:
                ab_idx = (ell - 2) // 2
                if rho_ab.size > 0:
                    ab_idx = min(ab_idx, rho_ab.size - 1)
                    rho_val = rho_ab[ab_idx]
                else:
                    rho_val = 0.6  # robust default
                for k, (p, q) in enumerate(self.nn_pairs):
                    self._single_exc_pair(angle=-rho_val * th[k], p=p, q=q)

            # Per-orbital paired phases
            if gm.size == self.cas_size:
                for p in self.cas_orbitals:
                    self._paired_RZ(gamma=gm[p], p=p)

            # Bridges for this layer
            if self.have_bridges:
                btheta = get(f"bridge_theta_l{ell}")
                blam = get(f"bridge_lambda_l{ell}")
                if btheta.size >= 1 and blam.size >= 1 and len(self.bridge_E[1]) > 0:
                    thb = btheta[0]
                    lb = blam[0]
                    for (p, q) in self.bridge_E[1]:
                        self._resgem_pair_xy(angle=thb, p=p, q=q)
                        self._paired_ZZ_between(lam_eff=lb, p=p, q=q)
                if btheta.size >= 2 and blam.size >= 2 and len(self.bridge_E[2]) > 0:
                    thb = btheta[1]
                    lb = blam[1]
                    for (p, q) in self.bridge_E[2]:
                        self._resgem_pair_xy(angle=thb, p=p, q=q)
                        self._paired_ZZ_between(lam_eff=lb, p=p, q=q)

        # Bridges for layer 1
        if self.have_bridges and self.L >= 1:
            btheta = get("bridge_theta_l1")
            blam = get("bridge_lambda_l1")
            if btheta.size >= 1 and blam.size >= 1 and len(self.bridge_E[1]) > 0:
                thb = btheta[0]
                lb = blam[0]
                for (p, q) in self.bridge_E[1]:
                    self._resgem_pair_xy(angle=thb, p=p, q=q)
                    self._paired_ZZ_between(lam_eff=lb, p=p, q=q)
            if btheta.size >= 2 and blam.size >= 2 and len(self.bridge_E[2]) > 0:
                thb = btheta[1]
                lb = blam[1]
                for (p, q) in self.bridge_E[2]:
                    self._resgem_pair_xy(angle=thb, p=p, q=q)
                    self._paired_ZZ_between(lam_eff=lb, p=p, q=q)
