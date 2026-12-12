# Winejar MuJoCo

Shared MuJoCo assets and legacy simulation utilities for the WineJar project.
The active loading algorithm simulation is maintained in the parent WineJar
repository at `scripts/run_loading_simulation.py`. The production animation
was retired on 2026-12-05; it is not a loading-performance benchmark.

## Environment

```bash
conda env create -f environment.yml
conda activate winejar-mujoco
```

## Active loading simulation

Run from the parent WineJar repository; consult its entry point for supported
options and the scope of the algorithm and physics models:

```bash
conda run --no-capture-output -n winejar-mujoco \
  python scripts/run_loading_simulation.py --help
```

`scene/xarm6_right_bare.xml` and the shared meshes remain inputs to the parent
repository's neck-localization and calibration studies. Do not delete them as
unused loading assets. `tools/generate_prefixed_xarm_models.py` now generates
only this shared bare-arm model by default.

## Legacy utilities

`scripts/04_capture_sim_camera_frame.py`, `05_plan_sim_target_from_vision.py`,
and `06_visual_pick_first_leaf.py` retain an older RGB-D vision example using
`scene/scene_winejar_vacuum.xml`. That scene has two movable rigid bamboo leaves
and a preloaded ceramic disk, not a complete four-transfer loading task.
Its `SimXArmAPI` uses joint-position interpolation and a distance-triggered
vacuum weld. The example does not evaluate full loading performance or real
suction reliability.

The retired demo sources, their SHA-256 manifest, and this repository's previous
HEAD are archived in the parent repository under
`docs/maintenance/2026-12-05/demo_cleanup/`. Shared meshes, models, raw data,
and the independent Git history were preserved.

## Legacy utility checks

Run from the parent WineJar repository:

```bash
conda run -n winejar-mujoco \
  python -m unittest mujoco_xarm6.test.test_xarm_sim_api
```

Generated frames and diagnostics are written under `data/` and are not committed.
