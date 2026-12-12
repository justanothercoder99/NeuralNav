import json
import os
from datetime import datetime

class stats_collector:
    def __init__(self, output_dir):
        """
        Initializes the stats collection for a trial.

        Args:
            output_dir (str): Directory to save the JSON stats files.
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)  # Ensure directory exists
        self.stats = {
            "trial_id": None,
            "start_location": None,
            "goal_location": None,
            "total_distance_traveled": 0.0,
            "total_time_secs": 0.0,
            "success": False,
            "turn_count": 0,
            "collision_count": 0,
            # New fields for EXPLOIT_LOCATIONS_RANDOM mode
            "goal_name": None,
            "optimal_path_distance": None,
            "path_ratio": None,
            "spawn_method": None,
            "path_failure_ratio": None,
            "termination_reason": None,
            "goal_reached": None,
            "active_scales": [],
            "total_steps": 0,

            "navigation_seed": None,
            "goal_radius": None,

            "initial_location": None,
            "initial_heading_deg": None,

            "final_location": None,
            "final_goal_distance": None,
            "minimum_goal_distance": None,

            "decision_count": 0,
            "navigation_decisions": [],

            "frozen_weights_verified": False,
        }

    def update_stat(self, key, value):
        """Update a specific stat."""
        if key in self.stats:
            self.stats[key] = value
        else:
            raise KeyError(f"Key '{key}' does not exist in stats.")

    def get_stat(self, key):
        """
        Retrieve the value of a specific stat.

        Args:
            key (str): The key of the stat to retrieve.

        Returns:
            The value of the stat if it exists, or raises a KeyError.
        """
        if key in self.stats:
            return self.stats[key]
        else:
            raise KeyError(f"Key '{key}' does not exist in stats.")

    def get_all_stats(self):
        """
        Retrieve the entire stats dictionary.

        Returns:
            dict: The stats dictionary.
        """
        return self.stats

    def save_stats(self, trial_id):
        """
        Save the trial stats to a JSON file.

        Args:
            trial_id (str): Unique identifier for the trial (e.g., 'trial_1').
        """
        filename = os.path.join(self.output_dir, f"{trial_id}.json")
        with open(filename, "w") as f:
            json.dump(self.stats, f, indent=1, allow_nan=False)
        print(f"Saved stats for {trial_id} to {filename}")

    def finalize_and_save(self):
        """
        Finalize and save the trial stats using the stored trial_id.
        Used by EXPLOIT_LOCATIONS_RANDOM mode.
        """
        if self.stats.get("trial_id"):
            self.save_stats(self.stats["trial_id"])
        else:
            print("Warning: Cannot save stats - trial_id not set")