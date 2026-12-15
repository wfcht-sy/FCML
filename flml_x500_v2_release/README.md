# FLML_X500_V2: PX4/Gazebo configuration and same-mission verification

This release adds an independently named PX4/Gazebo Classic model (`flml_x500_v2`, airframe 10020) and verifies the original FCML adaptive controller on that vehicle. The FCML controller is displayed as **FLML** in figures; its original series remains present. `FLML_x500_v2` is the same controller, weights, gains, adaptive parameters, navigator, smoother, 150-point figure-eight mission, 1.5 m height, 90 s duration, and five wind settings, with the vehicle-specific mass/hover-thrust changed to 1.7843076924 kg / 0.578.

The bundle is additive: it does not replace project files or alter the original FCML datasets/figures. The five comparison baselines are read from the repository's existing `eval_results/` files. The five newly generated FLML_X500_V2 raw CSVs are preserved under `results/`.

## Layout
- `source/px4/`: model SDF/Jinja, mesh dependencies, PX4 airframe, focused registration patches, dynamic-wind plugin source and tested world.
- `source/fcml/`: exact isolated online controller/navigation/run scripts used for the same-mission replay.
- `source/checkpoints/FCML_best_model.pth`: the FCML checkpoint used in the x500 replay.
- `results/same_mission_fcml_swap/`: five raw runs, per-file hashes, and validation report.
- `figures/same_mission_fcml_swap/`: six-column tracking/error/RMSE/disturbance figures and cross-track metric table.

## Validation performed
- PX4 SITL/Gazebo Classic build was completed for airframe 10020 and the `gazebo-classic_flml_x500_v2__windy` target.
- Isolated Python scripts passed `py_compile`.
- Five sequential 90 s MAVSDK runs completed under 0, 4.2, 8.5, 8.5+2.4 sinusoidal-gust, and 12.1 m/s wind conditions.
- Each new run has >4,200 rows, finite numeric data, 1.5 m reference height, and the same 8-shaped X-Y reference trajectory.
- FCML checkpoint hash: `a6477bda0e7009a460a73da407a5ceeee92a92fe7ef573a273adb7b725aacb00`.
- Original 25 baseline CSVs and the two pre-existing figures were hash-checked before/after and remain unchanged. The hashes are recorded in `same_mission_figure_manifest.json`.

## Reproduction
Extract the bundle into a working clone. Apply `source/px4/px4_model_registration.patch` in PX4 and `source/px4/gazebo-classic/gazebo_plugin_build.patch` in the Gazebo Classic submodule, copy the model into the submodule `models/` directory and the airframe file into PX4 `ROMFS/px4fmu_common/init.d-posix/airframes/`, then run the tested target from PX4. `source/fcml/scripts/run_case.sh <wind-key>` records the exact replay procedure; edit its declared root paths if your checkout differs. It writes only beneath the isolated experiment directory.

## Provenance
- FCML repository base commit used for the isolated controller/navigator snapshot: `e0f0accb1e242469389b23ad5b3162ef135f4b5e`.
- PX4/Gazebo source state is identified by the included focused patch and file hashes; the active source checkout contained unrelated local changes, which were not included.
- Estimated/sourced model parameters are documented in `source/px4/gazebo-classic/models/flml_x500_v2/PARAMETERS.md`; they are simulation parameters, not validated flight-ready hardware parameters.
