import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import hashlib
import math
from typing import Optional, Dict, List, Tuple


class EC3AffineExpanderStrictLIN(BaseFeatureMap):
    """EC3‑AffineExpander‑StrictLIN (calibrated & robustified) feature map.

    Deterministic, number-of-qubits independent feature map with pilot-based scale calibration,
    affine-expansion mappings, seeded pseudo-random symmetry breaking, and two-pass linear re-uploads.

    Args:
        n_qubits (int): number of qubits
        n_layers (Optional[int], optional): circuit depth (number of layers). If None, set to 2*ceil(F/Q) on first use.
        gamma (float, optional): global scaling for pairwise entangling angles.
        theta_target (float, optional): target median single-qubit angle used for calibration.
        calibration_tol (float, optional): bisection tolerance for calibration.
        kappa_min (float, optional): minimum per-feature scale after clipping.
        kappa_max (float, optional): maximum per-feature scale after clipping.
        global_seed (int, optional): seed for deterministic pseudo-randomization.
        X_pilot (Optional[np.ndarray], optional): unlabeled pilot data for calibration (shape (N_p, F)).

    Notes:
        - No measurements are applied in this feature map.
        - Angles depend linearly on the input features.
    """

    # Fixed design constants (kept internal to simplify interface)
    _ALPHA_A: float = float(np.pi / 2)             # Pass A axis scale
    _ALPHA_B: float = float(np.pi / np.sqrt(2))    # Pass B axis scale
    _MIX_ANGLE: float = 0.07                       # small static mixing angle for M_ℓ block
    _MAD_FACTOR: float = 1.4826                    # robust std from MAD
    _MAD_FLOOR: float = 1e-6                       # floor to avoid zeros
    _UNIFORM_MAD_SIGMA: float = _MAD_FACTOR * 0.25 # fallback sigma for U[0,1]

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        gamma: float = 0.4,
        theta_target: float = 0.5,
        calibration_tol: float = 0.02,
        kappa_min: float = 0.05,
        kappa_max: float = 2.0,
        global_seed: int = 2024,
        X_pilot: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers_user: Optional[int] = n_layers
        self.gamma: float = float(gamma)
        self.theta_target: float = float(theta_target)
        self.calibration_tol: float = float(calibration_tol)
        self.kappa_min: float = float(kappa_min)
        self.kappa_max: float = float(kappa_max)
        self.global_seed: int = int(global_seed)

        # optional pilot data for calibration (unlabeled)
        self._X_pilot: Optional[np.ndarray] = None
        if X_pilot is not None:
            Xp = np.asarray(X_pilot, dtype=float)
            if Xp.ndim == 1:
                Xp = Xp[None, :]
            self._X_pilot = Xp

        # caches keyed by feature dimension F
        self._compiled: Dict[int, dict] = {}
        self._calib_by_F: Dict[int, dict] = {}
        self._coprimes_by_F: Dict[int, List[int]] = {}

    # ---------------------- Deterministic PRNG helpers ----------------------
    def _hash_seed(self, *tokens: object) -> int:
        s = str(self.global_seed) + "|" + "|".join(str(t) for t in tokens)
        h = hashlib.sha256(s.encode("utf-8")).digest()
        # use 8 bytes -> 64-bit seed
        return int.from_bytes(h[:8], byteorder="little", signed=False)

    def _rng_for(self, *tokens: object) -> np.random.Generator:
        seed = self._hash_seed(*tokens)
        return np.random.default_rng(seed)

    # ---------------------- Arithmetic helpers -----------------------------
    def _coprimes(self, F: int) -> List[int]:
        if F in self._coprimes_by_F:
            return self._coprimes_by_F[F]
        if F <= 1:
            self._coprimes_by_F[F] = [1]
            return self._coprimes_by_F[F]
        cps: List[int] = [a for a in range(1, F) if math.gcd(a, F) == 1]
        if not cps:
            cps = [1]
        self._coprimes_by_F[F] = cps
        return cps

    def _sample_affine_params(self, F: int, layer: int, pass_name: str) -> Tuple[int, int]:
        cps = self._coprimes(F)
        rng = self._rng_for("affine", F, layer, pass_name)
        a = int(rng.choice(cps))
        b = int(rng.integers(low=0, high=max(1, F)))
        return a, b

    def _pass_index(self, pass_name: str) -> int:
        # A -> 0, B -> 1
        return 0 if pass_name.upper() == "A" else 1

    def _feature_map_indices(self, F: int, layer: int, pass_name: str) -> List[int]:
        # f_ℓ^p(j) = (a_ℓ^p * ((ℓ_p - 1)Q + j) + b_ℓ^p) mod F
        Q = self.n_qubits
        p_idx = self._pass_index(pass_name)
        lp = (layer - 1) * 2 + p_idx + 1  # ℓ_p starts at 1
        a, b = self._sample_affine_params(F=F, layer=layer, pass_name=pass_name)
        idxs: List[int] = []
        for j in range(Q):
            base = (lp - 1) * Q + j
            f = (a * base + b) % max(1, F)
            idxs.append(int(f))
        return idxs

    def _pair_list(self, Q: int, step: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        seen = set()
        for u in range(Q):
            v = (u + step) % Q if Q > 0 else u
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    # ---------------------- Calibration (per F) -----------------------------
    def _calibrate_for_F(self, F: int, Xpilot: Optional[np.ndarray]) -> None:
        # Xpilot expected shape (N_p, F). If None, use synthetic fallback.
        alpha_axis = max(self._ALPHA_A, self._ALPHA_B)
        if Xpilot is not None and Xpilot.ndim == 2 and Xpilot.shape[1] == F and Xpilot.shape[0] >= 1:
            Xp = np.asarray(Xpilot, dtype=float)
        else:
            # Synthetic fallback: assume U[0,1], use a single pseudo-sample at its median 0.5
            Xp = np.full((1, F), 0.5, dtype=float)

        # robust per-feature scale sigma_hat via MAD
        med = np.median(Xp, axis=0)
        mad = np.median(np.abs(Xp - med[None, :]), axis=0)
        sigma_hat = self._MAD_FACTOR * mad
        sigma_hat = np.where(sigma_hat <= 0.0, self._MAD_FLOOR, sigma_hat)

        # Bisection on s so that median_f median_i |alpha * kappa_f(s) * x_{i,f}| ≈ theta_target
        def global_median_angle(s: float) -> float:
            kappa = np.clip(sigma_hat / max(s, 1e-20), self.kappa_min, self.kappa_max)
            # per-feature median over samples, then median over features
            per_f = np.median(np.abs(alpha_axis * (Xp * kappa[None, :])), axis=0)
            return float(np.median(per_f))

        # Bounds
        s_low = 1e-6
        s_high = 1e6
        g_low = global_median_angle(s_low)
        g_high = global_median_angle(s_high)

        # If target outside achievable band due to clipping, clamp
        target = self.theta_target
        if g_high > target + self.calibration_tol:
            s_opt = s_high
        elif g_low < target - self.calibration_tol:
            s_opt = s_low
        else:
            # bisection in log-space for stability
            lo = math.log(max(s_low, 1e-12))
            hi = math.log(max(s_high, 1e-12))
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                s_mid = math.exp(mid)
                g_mid = global_median_angle(s_mid)
                if g_mid > target:
                    lo = mid  # increase s -> decrease angles
                else:
                    hi = mid
                if abs(g_mid - target) <= self.calibration_tol:
                    break
            s_opt = math.exp(0.5 * (lo + hi))

        kappa_final = np.clip(sigma_hat / max(s_opt, 1e-20), self.kappa_min, self.kappa_max)
        self._calib_by_F[F] = {
            "s": float(s_opt),
            "sigma_hat": sigma_hat,
            "kappa_f": kappa_final,
        }

    def _ensure_calibration(self, F: int) -> None:
        if F in self._calib_by_F:
            return
        Xp = None
        if self._X_pilot is not None and self._X_pilot.ndim == 2 and self._X_pilot.shape[1] == F:
            Xp = self._X_pilot
        self._calibrate_for_F(F=F, Xpilot=Xp)

    # ---------------------- Compile static structures (per F) ---------------
    def _ensure_compiled(self, F: int) -> None:
        if F in self._compiled:
            return
        Q = self.n_qubits
        L = int(self.n_layers_user) if self.n_layers_user is not None else int(2 * math.ceil(F / max(1, Q)))
        compiled: Dict[str, object] = {
            "L": L,
            "maps_A": [],
            "maps_B": [],
            "mix_angles": [],  # per-layer array of size Q
            "C_pairs": [],
            "D_pairs": [],
        }
        # Precompute maps and pairs per layer deterministically
        for layer in range(1, L + 1):
            mapA = self._feature_map_indices(F=F, layer=layer, pass_name="A")
            mapB = self._feature_map_indices(F=F, layer=layer, pass_name="B")
            compiled["maps_A"].append(mapA)
            compiled["maps_B"].append(mapB)

            rngM = self._rng_for("mix", F, layer)
            mix = (rngM.random(self.n_qubits) - 0.5) * 2.0 * self._MIX_ANGLE
            compiled["mix_angles"].append(mix.astype(float))

            if Q <= 1:
                compiled["C_pairs"].append([])
                compiled["D_pairs"].append([])
            else:
                step_c = 1 + ((3 * layer + 1) % (Q - 1))
                step_d = 1 + ((5 * layer + 2) % (Q - 1))
                compiled["C_pairs"].append(self._pair_list(Q=Q, step=step_c))
                compiled["D_pairs"].append(self._pair_list(Q=Q, step=step_d))

        self._compiled[F] = compiled

    # ---------------------- Circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the EC3-AffineExpander-StrictLIN feature map.
        The input data is a sample of MNIST image data reduced to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,), values in [0, 1].
        """
        x = np.asarray(x, dtype=float).ravel()
        F = int(x.size)
        Q = self.n_qubits

        # Prepare calibration and static compilation for this F
        self._ensure_calibration(F=F)
        self._ensure_compiled(F=F)

        calib = self._calib_by_F[F]
        kappa_f: np.ndarray = np.asarray(calib["kappa_f"], dtype=float)
        compiled = self._compiled[F]
        L: int = int(compiled["L"])  # number of layers

        # Axis colorings per pass (tri-color)
        axis_map_A = (qml.RX, qml.RY, qml.RZ)
        axis_map_B = (qml.RY, qml.RZ, qml.RX)

        for layer in range(1, L + 1):
            # 1) H^⊗Q
            for w in range(Q):
                qml.Hadamard(wires=w)

            # 2) M_ℓ (small, deterministic single-qubit mixing)
            mix = compiled["mix_angles"][layer - 1]
            for w in range(Q):
                qml.RY(phi=float(mix[w]), wires=w)

            # 3) C_ℓ (static entanglers, ring-like CZ with deterministic step)
            for (u, v) in compiled["C_pairs"][layer - 1]:
                qml.CZ(wires=[u, v])

            # 4) J^{(A-EC3)}_ℓ(x): single-qubit re-upload with affine mapping (Pass A)
            mapA: List[int] = compiled["maps_A"][layer - 1]
            for j in range(Q):
                f = mapA[j] if F > 0 else 0
                ang = self._ALPHA_A * float(kappa_f[f] if F > 0 else 1.0) * float(x[f] if F > 0 else 0.0)
                color = (j + layer) % 3
                gateA = axis_map_A[color]
                gateA(phi=float(ang), wires=j)

            # 5) D_ℓ: data-dependent pairwise IsingZZ with signed sum/diff
            pairs: List[Tuple[int, int]] = compiled["D_pairs"][layer - 1]
            for (u, v) in pairs:
                fu = mapA[u] if F > 0 else 0
                fv = mapA[v] if F > 0 else 0
                # deterministic sign and op (+/-)
                rngS = self._rng_for("sign", F, layer, u, v)
                sgn = 1 if int(rngS.integers(low=0, high=2)) == 1 else -1
                rngOp = self._rng_for("op", F, layer, u, v)
                op = 1 if int(rngOp.integers(low=0, high=2)) == 1 else -1
                kappa_uv = 0.5 * ((kappa_f[fu] if F > 0 else 1.0) + (kappa_f[fv] if F > 0 else 1.0))
                combo = float(x[fu] if F > 0 else 0.0) + op * float(x[fv] if F > 0 else 0.0)
                phi_uv = self.gamma * kappa_uv * sgn * combo
                qml.IsingZZ(phi=float(phi_uv), wires=[u, v])

            # 6) E_ℓ(x): second single-qubit re-upload (Pass B)
            mapB: List[int] = compiled["maps_B"][layer - 1]
            for j in range(Q):
                f = mapB[j] if F > 0 else 0
                ang = self._ALPHA_B * float(kappa_f[f] if F > 0 else 1.0) * float(x[f] if F > 0 else 0.0)
                color = (j + layer + 1) % 3
                gateB = axis_map_B[color]
                gateB(phi=float(ang), wires=j)
