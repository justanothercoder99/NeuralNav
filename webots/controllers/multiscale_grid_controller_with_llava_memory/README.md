# Coverage Learning With LLaVA Memory

This controller copy optionally associates camera observations with one configured place-cell scale. Navigation, goal selection, reward learning, and path planning are unchanged. The shared orchestrator and other controller directories are not modified.

## Run

1. In `multiscale_grid_controller.py`, set `llava_memory_config["enabled"]` to `True`. Choose `scale_name` from the configured `scale_names`. To run only one scale, use `scale_names = small`.
2. Set `camera_device_name` to a camera on the robot: `camera` in the four-objects realistic world, or `lefteye`/`righteye` in the maze multi-goal world. Webots must use a Python environment with the LLaVA/CLIP dependencies, model access, and sufficient GPU memory. The current driver also has existing CUDA-only history allocations.
3. Select `multiscale_grid_controller_with_llava_memory` as the robot's controller in Webots. The launcher in this directory matches that name.
4. Run `SELECTED_MODE = "LEARN_LOCATIONS_COVERAGE"` until its normal completion. It saves PCNs and the memory checkpoint. Stopping Webots manually before normal completion does not trigger a save.
5. Reset the simulation, set `SELECTED_MODE = "EXPLOIT_LOCATIONS_RANDOM"`, and run again using the same world, scales, embedder settings, and memory model type. Each exploitation trial reloads the coverage memory. A missing checkpoint or a changed PCN file is an error, not a silent reset.

The default memory model is `common_hopfield`. `memory_model_kwargs` configures that model; `llava_kwargs` configures the embedder; `orchestrator_kwargs` configures adaptive place encoding and projection. On restore, saved model weights, projectors, encoding parameters, and random-generator states take precedence over newly supplied model/encoding settings. Only load trusted pickle checkpoints.

## Lifecycle

Memory sampling happens after PCN computation and before the next simulator step, matching camera, place activity, and position. `observe_interval_steps` counts PCN computations. Low-activity observations are skipped. Inference is synchronous, so wall-clock runtime will increase.

Coverage writes `networks/llava_memory/coverage_memory.pkl` under this controller's normal world output directory and episodes under `<hmap_dir>/llava_memory/coverage/<trial_id>/llava_memory_records.pkl`. The checkpoint is tied to the saved PCN file using SHA-256. It excludes the heavyweight LLaVA/CLIP models; those are loaded lazily when required.

Exploitation is read-only by default: it loads the orchestrator as `bot.llava_memory` but does not use recall to alter navigation. Set `store_during_exploitation` to `True` to collect new episodes as well. Those episodes and an updated checkpoint go to `<hmap_dir>/llava_memory/exploitation/<trial_id>/`, leaving the coverage checkpoint untouched. Existing trial IDs overwrite their own artifacts. Camera images themselves are not stored.

Coverage mode currently updates PCN weights while collecting memory. Earlier episodes may therefore use place codes whose spatial meaning later changes; a checkpoint fingerprint prevents mixing different PCN files but does not fix that within-run drift. Evaluate the stored codes before treating the run as stable long-term spatial memory.

This integration covers the two non-auto modes above. Memory stays disabled for other modes unless explicitly configured, and enabling it for an unsupported mode raises an error.

## Offline Tests

From the repository root, run `python -m unittest test_llava_coverage_memory` in the project environment. Tests use a fake orchestrator and camera without model downloads or Webots.