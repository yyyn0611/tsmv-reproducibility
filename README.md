# Trajectory-Scoped Minimal Verification (TSMV)

Reproducibility package for *Context- and Backend-Aware Execution Evidence Inheritance for Robot Demonstration Maintenance*.

## Verify the reported results and regenerate the figures

Use Python 3.11. The commands below require only the files in this repository.

~~~sh
python -m pip install -r requirements.txt
python tools/check_results.py
python tools/reproduce.py figures
~~~

The checker recomputes edit-order disagreements, checks each decoded input hash, and recomputes the verdict comparisons, step budgets, audit cost, and checkpoint drift. The figure command writes the five main figures and the Appendix A.6 trace to `runs/figures/`. Figure 1 and Figure 2 are schematics. The other scripts use the saved results, including the plotted per-frame differences for Appendix Figure A.6.

See [the manuscript audit](paper/audits/cross_media_consistency_audit.md) for the source-to-claim comparison and [the fresh-run check](verification/replay_check.json) for the checks completed against new simulator outputs.

## Replay the maintenance benchmarks

Use separate Python 3.11 environments for ManiSkill and MuJoCo. The version files pin the main libraries used in the tested Linux/WSL environments. EGL is the default for headless MuJoCo. The ManiSkill run used CPU-only simulation with a software Vulkan ICD. Set `VK_DRIVER_FILES` to the software ICD on your system if needed.

### ManiSkill 3.0.1 and SAPIEN 3.0.3

~~~sh
python -m pip install -r requirements-maniskill.txt
python tools/fetch_maniskill.py
python tools/reproduce.py maniskill
~~~

The downloader fetches the official motion-planning HDF5/JSON pairs for PickCube, PushCube, StackCube, and PegInsertionSide at dataset revision `3558f72`. It checks SHA-256 for both files in each pair. To use an existing copy, set `MANISKILL_ARCHIVE_ROOT` to the directory with `data/<task>/trajectory.h5` and `data/<task>/trajectory.json`. Use `python tools/fetch_maniskill.py --verify-only --root <path>` to check a local archive without downloading. See the [official ManiSkill demonstration setup](https://github.com/mani-skill/ManiSkill/blob/main/docs/source/user_guide/learning_from_demos/setup.md) and [dataset repository](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations).

The runner restores the base episodes, commits the plans before replaying the edited episodes, executes both the full-replay reference and the forced-resume comparison, and runs the independent consumer. The frozen 264-case manifest and 252 content-addressed decoded action arrays fix the inputs to this experiment. Regenerating the original codec edits from scratch is outside this runner's scope. Records are written to `runs/maniskill/`.

### MuJoCo 3.2.3, robosuite 1.4.0, and LIBERO

~~~sh
python -m pip install -r requirements-mujoco.txt
export PYTHONPATH=/path/to/LIBERO
export LIBERO_DEV_ROOT=/path/to/development-hdf5
export LIBERO_HOLDOUT_ROOT=/path/to/holdout-hdf5
python tools/reproduce.py mujoco
~~~

Download the demonstrations using the [official LIBERO dataset instructions](https://github.com/Lifelong-Robot-Learning/LIBERO#datasets). Put the six development files in `LIBERO_DEV_ROOT` and the six holdout files in `LIBERO_HOLDOUT_ROOT`. They may point to the same flat directory containing all 12 files. The exact file names and SHA-256 values are in [development_inputs.json](data/mujoco/development_inputs.json) and [holdout_manifest_frozen.json](data/mujoco/holdout_manifest_frozen.json). Hash checks stop the full reproduction command if your downloaded HDF5 edition differs. The replay was verified with the local LIBERO source distribution used by the original project. That local snapshot lacked Git revision metadata, so equivalence to other LIBERO revisions has not been established.

The runner reproduces MuJoCo-72, the five-operation Workflow-60 panel, the full-episode holdout, the pose drift measurements, the L3 ablation, and the standalone V3 gate checks. In Workflow-60 the five operations use the same base demonstration independently. The V3 gate is evaluated separately from the maintenance benchmark; the benchmark uses L4 checkpoint restoration enabled by the offline audit. The standalone test runner generates its signing key at runtime. Records are written to `runs/mujoco/`.

Once replay completes, compare the generated records with the archived results:

~~~sh
python tools/check_results.py --runs runs
~~~

The comparison checks completed output files, including per-step verdict bits and action digests for the ManiSkill reference. Measured run times and newly issued certificate identifiers may vary.

## Data and licensing

| Directory | Content |
| --- | --- |
| `data/maniskill/` | Frozen maintenance cases and decoded action inputs, replay/plan records, comparison tables and consumer receipts |
| `data/mujoco/` | Development and holdout manifests, maintenance records, restoration and pose measurements, and the gate audit |
| `data/edit_order/` | Recorded verdicts for the FAST+, BSP-RVQ, amplitude-matched and ManiSkill trimming comparisons, with a derived trace for Appendix Figure A.6 |
| `src/` | Experiment runners, verification and consumer code, the standalone certificate prototype, and plotting scripts |

Raw trajectories and generated binary checkpoints stay outside the release. The edit-order figures and counts use archived per-demo outputs. The package does not rerun the underlying FAST+ and BSP-RVQ encoding comparisons. See [data integrity checks](data/SHA256SUMS) for the released data files.

The [MIT license](LICENSE) applies to original software and its documentation in this package. Simulator packages, LIBERO and ManiSkill source data, and any data derived from them retain their applicable upstream terms. Cite LIBERO and ManiSkill for the source demonstrations.

