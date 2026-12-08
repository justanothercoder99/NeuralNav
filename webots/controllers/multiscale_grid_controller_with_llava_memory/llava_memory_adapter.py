"""Optional camera/place memory lifecycle, independent of navigation policy."""

import hashlib
import os
import pickle
from pathlib import Path

import numpy as np


class LlavaMemoryAdapter:
    def __init__(self, driver, config, exploitation):
        from core.layers.multimodal_llava_memory_orchestrator import (
            LlavaAssociativeMemoryOrchestrator,
        )

        self.exploitation = exploitation
        self.collect = not exploitation or config.get("store_during_exploitation", False)
        self.interval = config.get("observe_interval_steps", 80)
        self.limit = config.get("max_observations")
        if not isinstance(self.interval, int) or self.interval < 1:
            raise ValueError("observe_interval_steps must be a positive integer.")
        if self.limit is not None and (not isinstance(self.limit, int) or self.limit < 1):
            raise ValueError("max_observations must be a positive integer or None.")
        scale_name = config.get("scale_name", driver.scales[0]["name"])
        matches = [index for index, scale in enumerate(driver.scales) if scale["name"] == scale_name]
        if not matches:
            raise ValueError(f"LLaVA place scale {scale_name!r} is not configured.")
        self.scale_position = matches[0]
        self.scale = dict(driver.scales[self.scale_position])
        self.pcn_path = Path(driver.network_dir) / f"pcn_scale_{self.scale['scale_index']}.pkl"
        self.checkpoint_path = Path(driver.network_dir) / "llava_memory" / "coverage_memory.pkl"
        self.records = []
        self.compute_count = 0
        self.skipped_low_activity = 0
        self.llava_kwargs = dict(config.get("llava_kwargs") or {})
        self.orchestrator = LlavaAssociativeMemoryOrchestrator(
            place_dim=driver.pcns[self.scale_position].num_pc,
            memory_model_type=config.get("memory_model_type", "common_hopfield"),
            memory_model_kwargs=config.get("memory_model_kwargs"),
            llava_kwargs=self.llava_kwargs,
            **config.get("orchestrator_kwargs", {}),
        )
        if exploitation:
            self._restore()
        self.camera = None
        self.pixel_format = config.get("camera_pixel_format", "BGRA")
        if self.collect:
            camera_name = config.get("camera_device_name", "camera")
            self.camera = driver.getDevice(camera_name)
            if self.camera is None:
                raise ValueError(f"LLaVA camera {camera_name!r} was not found.")
            self.camera.enable(driver.timestep)
        print(f"[LLaVA] scale={scale_name}, collect={self.collect}, stored={self.orchestrator.memory_model.num_patterns_stored}")

    def _pcn_digest(self):
        with self.pcn_path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    def _restore(self):
        with self.checkpoint_path.open("rb") as source:
            checkpoint = pickle.load(source)
        if checkpoint.get("version") != 1 or checkpoint["scale"] != self.scale:
            raise ValueError("LLaVA checkpoint version or scale configuration mismatch.")
        state = checkpoint["orchestrator_state"]
        if state["place_dim"] != self.orchestrator.place_dim:
            raise ValueError("LLaVA checkpoint place dimension does not match the PCN.")
        if state["memory_model_type"] != self.orchestrator.memory_model_type:
            raise ValueError("LLaVA checkpoint memory model type does not match configuration.")
        if checkpoint["pcn_sha256"] != self._pcn_digest():
            raise ValueError("LLaVA checkpoint was saved with a different PCN file.")
        if checkpoint["llava_kwargs"] != self.llava_kwargs:
            raise ValueError("LLaVA checkpoint embedder settings do not match configuration.")
        self.orchestrator.__dict__.update(state)

    def observe(self, driver, position):
        if not self.collect or driver.done:
            return
        self.compute_count += 1
        if self.compute_count % self.interval or (self.limit is not None and len(self.records) >= self.limit):
            return
        frame = self.camera.getImage()
        if frame is None:
            return
        place = driver.pcn_activations_list[self.scale_position].detach().cpu().numpy().astype(np.float32)
        image_id = f"observation_{self.compute_count:06d}"
        try:
            result = self.orchestrator.observe_and_store_from_webots_frame(
                frame=frame, width=self.camera.getWidth(), height=self.camera.getHeight(),
                place_vector=place, image_id=image_id, pixel_format=self.pixel_format,
            )
        except ValueError as exc:
            if str(exc) != "place_vector activity is below place_min_activity.":
                raise
            self.skipped_low_activity += 1
            return
        record = {
            "step": int(driver.step_count), "compute_count": self.compute_count,
            "time_seconds": float(driver.getTime()), "position": list(position),
            "image_id": image_id, "scale_name": self.scale["name"],
            "scale_index": self.scale["scale_index"], "place_vector": place.copy(),
            "labels": list(result.labels), "raw_llava_output": result.raw_llava_output,
        }
        for key in ("label_embedding", "image_embedding", "label_binary", "image_binary", "place_binary", "memory_code"):
            value = getattr(result, key)
            record[key] = None if value is None else np.asarray(value).copy()
        self.records.append(record)

    def save(self, driver, include_pcn):
        trial_name = Path(str(driver.trial_id or "default")).name
        phase = "exploitation" if self.exploitation else "coverage"
        records_dir = Path(driver.hmap_dir) / "llava_memory" / phase / trial_name
        records_dir.mkdir(parents=True, exist_ok=True)
        with (records_dir / "llava_memory_records.pkl").open("wb") as output:
            pickle.dump(self.records, output)
        if not self.exploitation and not include_pcn:
            return
        if self.exploitation and not self.collect:
            return
        state = {key: value for key, value in vars(self.orchestrator).items() if key != "embedder"}
        checkpoint = {
            "version": 1, "scale": self.scale, "orchestrator_state": state,
            "pcn_sha256": self._pcn_digest(), "llava_kwargs": self.llava_kwargs,
            "skipped_low_activity": self.skipped_low_activity,
        }
        path = records_dir / "memory_checkpoint.pkl" if self.exploitation else self.checkpoint_path
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(".tmp")
        with temporary_path.open("wb") as output:
            pickle.dump(checkpoint, output)
        os.replace(temporary_path, path)
        print(f"[LLaVA] Saved {len(self.records)} new episodes; checkpoint: {path}")