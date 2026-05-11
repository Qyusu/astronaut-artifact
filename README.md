# Astronaut Artifact Repository

This repository collects the archival artifacts for the ``Astronaut'' research
project, which automates the design of quantum circuits with large language
models. Each versioned directory captures the generated code and experiment
settings used to produce the results reported in the associated papers.

## Repository Layout
- `version_1_0/` – Artifacts for *Astronaut v1.0*. Includes generated quantum
  kernel programs from the main paper and ablation studies, together with the
  exact configuration files and environment templates. See
  `version_1_0/README.md` for detailed guidance and external references.
- `version_2_0/` – Artifacts for *Astronaut v2.0*. Contains generated programs
  for both quantum-kernel and VQE experiments, plus the corresponding settings.
  Consult `version_2_0/README.md` for experiment-level explanations.
- `LICENSE` – MIT license governing this artifact collection.

## Working With the Artifacts
1. Pick the version folder that matches the study you are inspecting.
2. Review the nested `generated_code/` directories to locate the exact model
   outputs cited in the paper (e.g., `best_result/`, ablation variants).
3. Use the `settings/` directory to reproduce a run with the upstream
   [Astronaut source repository](https://github.com/Qyusu/astronaut) at the
   commit noted in each version-specific README. These folders contain the base
   YAML configuration files and example `.env` templates used in the original
   experiments.
