import numpy as np
from numpy.random import default_rng
import pickle
import os
import tkinter as tk
from tkinter import N, messagebox
from typing import Optional, List, Dict, Any
import torch
import torch.nn.functional as F
from controller import Supervisor
from astropy.stats import circmean
import random
import math
import copy

# Add root directory to python to be able to import
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # Moves two levels up
sys.path.append(str(PROJECT_ROOT))  # Add project root to sys.path

from core.layers.multiscale_bvc import BoundaryVectorCellLayer
from core.layers.head_direction_layer import HeadDirectionLayer
from core.layers.multiscale_pcn import PlaceCellLayer
from core.layers.multiscale_pcn_with_gcn_v13 import MultiscalePlaceCellWithGrid
from core.layers.grid_cell_layer_v13 import GridCellLayer
from core.layers.reward_cell_layer_v11 import RewardCellLayerTest, C_LAMBDA
from core.robot.robot_mode import RobotMode
from analysis.stats.stats_collector import stats_collector

# Replay step budget is proportional to lambda_s to normalize spread per time constant
STEPS_PER_LAMBDA = 8  # Adjust to push farther (higher) or be more local (lower)

def _steps_for_scale(scale_def: Dict[str, Any]) -> int:
    """Derive custom replay timesteps proportional to lambda_s for this scale."""
    sigma_pc_s = scale_def.get("sigma_pc_s", scale_def.get("sigma_r", 1.0))
    return int(math.ceil(C_LAMBDA * sigma_pc_s * STEPS_PER_LAMBDA))

# --- PyTorch seeds / random ---
# torch.manual_seed(5)
# np.random.seed(5)
# rng = default_rng(5)  # or keep it as is
np.set_printoptions(precision=2)


class Driver(Supervisor):
    """Controls robot navigation and learning using neural networks for place and reward cells.

    This class manages the robot's sensory inputs, motor outputs, and neural network layers
    to enable autonomous navigation and learning in an environment. It coordinates between
    place cells for spatial representation and reward cells for goal-directed behavior.

    Attributes:
        max_speed (float): Maximum wheel rotation speed in rad/s.
        left_speed (float): Current left wheel speed in rad/s.
        right_speed (float): Current right wheel speed in rad/s.
        timestep (int): Duration of each simulation step in ms.
        wheel_radius (float): Radius of robot wheels in meters.
        axle_length (float): Distance between wheels in meters.
        num_steps (int): Total number of simulation steps.
        hmap_loc (ndarray): History of xzy-coordinates.
        hmap_pcn (ndarray): History of place cell activations.
        hmap_hdn (ndarray): History of head direction activations.
        hmap_g (ndarray): History of goal estimates.
        robot (Robot): Main robot controller instance.
        keyboard (Keyboard): Keyboard input device.
        compass (Compass): Compass sensor device.
        range_finder (RangeFinder): LiDAR sensor device.
        left_bumper (TouchSensor): Left collision sensor.
        right_bumper (TouchSensor): Right collision sensor.
        rotation_field (Field): Robot rotation field.
        left_motor (Motor): Left wheel motor controller.
        right_motor (Motor): Right wheel motor controller.
        left_position_sensor (PositionSensor): Left wheel encoder.
        right_position_sensor (PositionSensor): Right wheel encoder.
        pcn (PlaceCellLayer): Place cell neural network.
        rcn (RewardCellLayer): Reward cell neural network.
        boundary_data (Tensor): Current LiDAR readings.
        goal_location (List[float]): Target [x,y] coordinates.
        expected_reward (float): Predicted reward at current state.
    """
    def initialization(
        self,
        mode: RobotMode = RobotMode.PLOTTING,
        run_time_hours: int = 2,
        randomize_start_loc: bool = True,
        start_loc: Optional[List[float]] = None,
        enable_ojas: Optional[bool] = None,
        enable_stdp: Optional[bool] = None,
        scales: Optional[List[Dict[str, Any]]] = None,
        rcn_learning_rates: Optional[List[float]] = None,
        stats_collector: Optional[stats_collector] = None,
        trial_id: Optional[str] = None,
        world_name: Optional[str] = None,
        goal_location: Optional[List[float]] = None,
        goal_config: Optional[Dict[str, Any]] = None,
        trial_config: Optional[Dict[str, Any]] = None,
        max_dist: Optional[float] = None,
        plot_bvc: Optional[bool] = False,
        td_learning: Optional[bool] = False,
        use_prox_mod: Optional[bool] = False,
        environment_size: Optional[List[float]] = None,
        grid_size: Optional[float] = None,
        coverage_percentage: Optional[float] = None,
        min_goal_visits: int = 3,
        optimal_path_distance: Optional[float] = None,
        path_failure_ratio: Optional[float] = None,
        paths_folder: Optional[str] = None,
        hmaps_folder: Optional[str] = None,
        auto_trial_name: Optional[str] = None,
        num_auto_trials: int = 5,
        current_auto_trial: int = 1,
    ):
        """
        Initializes the Driver class, setting up the robot's sensors and neural networks.
        """
        # Supervisor basics
        self.robot = self.getFromDef("agent")
        self.robot_mode = mode
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        print(f"[DRIVER] Using device: {self.device}")
        self.dtype = torch.float32

        # Determine or set world name
        if world_name is None:
            world_path = self.getWorldPath()
            world_name = os.path.splitext(os.path.basename(world_path))[0]
        self.world_name = world_name

        # Store auto trial parameters
        self.auto_trial_name = auto_trial_name
        self.num_auto_trials = num_auto_trials
        self.current_auto_trial = current_auto_trial

        # Directories for saving/loading data
        if mode in {RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO,
                    RobotMode.PLOTTING_AUTO, RobotMode.PLOTTING_COVERAGE_AUTO} and auto_trial_name:
            # Auto trial mode: pkl_{trial_name}/{world_name}_{trial_num}/
            base_folder = f"pkl_{auto_trial_name}"
            trial_folder = f"{world_name}_{current_auto_trial}"
            if hmaps_folder:
                self.hmap_dir = hmaps_folder
            else:
                self.hmap_dir = os.path.join(base_folder, trial_folder, "hmaps")
            self.network_dir = os.path.join(base_folder, trial_folder, "networks")
            self.trial_base_dir = os.path.join(base_folder, trial_folder)
        else:
            # Standard mode: pkl/{world_name}/
            if hmaps_folder:
                self.hmap_dir = hmaps_folder
            else:
                self.hmap_dir = os.path.join("pkl", self.world_name, "hmaps")
            self.network_dir = os.path.join("pkl", self.world_name, "networks")
            self.trial_base_dir = None

        os.makedirs(self.hmap_dir, exist_ok=True)
        os.makedirs(self.network_dir, exist_ok=True)

        # Stats / trial info
        self.stats_collector = stats_collector
        self.trial_id = trial_id

        # Head direction layer size
        self.n_hd = 8
        self.timestep = 32 * 3
        self.tau_w = 10

        # Robot parameters
        self.max_speed = 16 if mode != RobotMode.EXPLOIT else 8
        self.max_dist = max_dist
        self.left_speed = self.max_speed
        self.right_speed = self.max_speed
        self.wheel_radius = 0.031
        self.axle_length = 0.271756

        # Simulation run time
        self.run_time_minutes = run_time_hours * 60
        self.num_steps = int(self.run_time_minutes * 60 // (2 * self.timestep / 1000))

        # Exploration/exploitation radius
        self.goal_r = {"explore": 0.3, "exploit": 0.5}
        self.goal_location = goal_location if goal_location else [-3, 3]
        self.start_loc = start_loc

        # Default single scale if none provided
        if not scales:
            print("[DRIVER] No scales provided, using default scale")
            scales = [{
                "name": "default_scale",
                "num_pc": 500,
                "sigma_r": 0.5,
                "sigma_theta": 1.0
            }]
        self.scales = scales
        
        # Store learning rates for later use in RCN initialization
        self.rcn_learning_rates = rcn_learning_rates if rcn_learning_rates is not None else [0.1] * len(scales)
        self.td_learning = td_learning
        self.use_prox_mod = use_prox_mod

        # Store coverage parameters
        self.environment_size = environment_size
        self.grid_size = grid_size
        self.coverage_percentage = coverage_percentage
        self.min_goal_visits = min_goal_visits

        # Store random spawn parameters
        self.optimal_path_distance = optimal_path_distance
        self.path_failure_ratio = path_failure_ratio
        self.paths_folder = paths_folder

        # Initialize distance tracking for random spawn mode
        self.total_distance_traveled = 0.0
        self.last_position = None

        # Setup unified goal system
        self._setup_goals(goal_config, goal_location)

        # Setup trial configuration
        self._setup_trials(trial_config)

        self.start_loc = start_loc

        # Random or fixed start
        if randomize_start_loc:
            while True:
                candidate = [
                    random.uniform(-2.3, 2.3),
                    0,
                    random.uniform(-2.3, 2.3)
                ]
                # Check against all goals in unified system
                min_dist = float('inf')
                for goal in self.goals:
                    dist = np.sqrt(
                        (candidate[0] - goal["location"][0]) ** 2 +
                        (candidate[2] - goal["location"][1]) ** 2
                    )
                    min_dist = min(min_dist, dist)
                if min_dist >= 1.0:
                    break
            self.robot.getField("translation").setSFVec3f(candidate)
            self.robot.resetPhysics()
        else:
            if self.start_loc is not None:
                self.robot.getField("translation").setSFVec3f([self.start_loc[0], 0, self.start_loc[1]])
                self.robot.resetPhysics()

        # Initialize sensors
        self.compass = self.getDevice("compass")
        self.compass.enable(self.timestep)
        self.range_finder = self.getDevice("range-finder")
        self.range_finder.enable(self.timestep)
        self.lidar_resolution = 720
        self.boundaries = torch.zeros((self.lidar_resolution, 1), device=self.device)

        self.keyboard = self.getKeyboard()
        self.keyboard.enable(self.timestep)

        # Bumpers
        self.collided = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.left_bumper = self.getDevice("bumper_left")
        self.left_bumper.enable(self.timestep)
        self.right_bumper = self.getDevice("bumper_right")
        self.right_bumper.enable(self.timestep)

        # Motors / position sensors
        self.left_motor = self.getDevice("left wheel motor")
        self.right_motor = self.getDevice("right wheel motor")
        self.left_position_sensor = self.getDevice("left wheel sensor")
        self.left_position_sensor.enable(self.timestep)
        self.right_position_sensor = self.getDevice("right wheel sensor")
        self.right_position_sensor.enable(self.timestep)

        self.step_count = 0

        # Clear if in Oja's mode
        if self.robot_mode == RobotMode.LEARN_OJAS:
            self.clear()

        # Load or init Grid Cell Networks / PCNs / RCNs
        self.gcns = []
        self.init_grid_cell_networks()
        self.pcns = []
        self.rcns = []
        self.load_pcns(enable_ojas, enable_stdp)
        self.load_rcns()

        print(f"[DRIVER] Using PCNs: {[f'pcn_scale_{scale_def['scale_index']}.pkl' for scale_def in self.scales]}")
        print(f"[DRIVER] Using RCNs: {[f'rcn_scale_{scale_def['scale_index']}.pkl' for scale_def in self.scales]}")

        # Head direction layer
        self.head_direction_layer = HeadDirectionLayer(num_cells=self.n_hd, device="cpu")

        # Initialize alpha as a tensor of zeros with the same length as the number of scales
        self.alpha = torch.zeros(len(self.scales), dtype=self.dtype, device=self.device)

        self.hmap_scale_priority = torch.zeros(self.num_steps, device="cuda", dtype=torch.float32)

        # Prep for logging
        self.hmap_loc = np.zeros((self.num_steps, 3))
        self.hmap_hdn = torch.zeros((self.num_steps, self.n_hd), device="cpu", dtype=torch.float32)
        self.hmap_prox = torch.zeros((self.num_steps,), device="cuda", dtype=torch.float32)
        self.hmap_scale_priority = torch.zeros(
            (self.num_steps, len(self.scales)),  # row per step, col per scale
            device="cuda", 
            dtype=torch.float32
        )

        # For multi-scale place cell logs
        self.hmap_pcn_activities = []
        for scale_def in self.scales:
            n_pc = scale_def["num_pc"]
            self.hmap_pcn_activities.append(
                torch.zeros((self.num_steps, n_pc), device=self.device, dtype=torch.float32)
            )

        # For multi-scale grid cell logs
        self.hmap_gcn_activities = []
        for scale_def in self.scales:
            n_gc = scale_def.get("num_grid_cells", 0)
            self.hmap_gcn_activities.append(
                torch.zeros((self.num_steps, n_gc), device=self.device, dtype=torch.float32)
            )

        self.directional_reward_estimates = torch.zeros(self.n_hd, device=self.device) 

        # Rotation tracking for excessive loop detection
        self.rotation_accumulator = 0.0
        self.rotation_loop_count = 0
        self.steps_since_last_loop = 0
        self.last_heading_deg = None
        self.done = False
        
        # Parameters for loop detection
        self.LOOP_THRESHOLD = 5  # Number of loops before forcing exploration
        self.MAX_STEPS_BETWEEN_LOOPS = 10  # Max steps between loops to count towards threshold
        self.force_explore_count = 0 # Number of steps to force exploration (init to 0)

        # Momentum parameters for exploit_v4
        self.MOMENTUM_TYPE = 'none'  # Type of momentum ('bonus', 'threshold', or 'none')
        self.MOMENTUM_STRENGTH = 0.05  # Strength of momentum influence (0-1)
        self.MOMENTUM_STEPS = 15  # Number of steps to track in direction history
        self.CHANGE_THRESHOLD = 0.1  # Threshold for direction change in 'threshold' mode
        self._last_chosen_direction = None  # Track last chosen direction for momentum

        # Trajectory suppression for spatial aliasing correction (Mechanism 1)
        self.suppressed_trajectories = {}  # Key: (scale_idx, direction), Value: remaining_steps
        self.last_trajectory_probs = None  # Store last decision probabilities for credit assignment
        self.last_trajectory_metadata = None  # Store last decision metadata for credit assignment
        self._last_direction_reward = 0.0  # Track last direction's reward
        self._direction_history = []  # History of chosen directions
        self.DEBUG_EXPLOIT_V1 = False  # Debug flag for momentum printing

        # Per-scale reliability tracking (Mechanism 2)
        # Reset to None at start of each trial - will be re-initialized to 1.0 in exploit_v11
        self.scale_reliability = None  # Shape: [num_scales], values in [0, 1]
        self.last_scale_weights = None  # Store scale weights for credit assignment
        self.loop_scale_contributions = None  # Track scale contributions to rotation loops
        print(f"[DRIVER] Scale reliability reset for new trial (will initialize to 1.0 on first exploit_v11 call)")

        # Preplay validity parameters for exploit_v5
        self.PREPLAY_ACTIVATION_THRESHOLD = 0.1  # Minimum place cell activation to consider valid
        # Scale-specific maximum preplay steps
        self.PREPLAY_MAX_STEPS_PER_SCALE = {
            "small": 1,   # Smaller scale = more detailed, more steps
            "medium": 1,  # Medium scale = moderate detail
            "large": 1,   # Larger scale = coarser, fewer steps
            "xlarge": 2   # Extra large scale = very coarse
        }

        # Optionally keep a single-scale reference
        self.pcn = self.pcns[0] if self.pcns else None
        self.rcn = self.rcns[0] if self.rcns else None

        # For EXPLOIT_LOCATIONS_RANDOM, load goal-specific RCNs
        if self.robot_mode in {RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO} and hasattr(self, 'active_goal_name'):
            self._load_goal_specific_rcns(self.active_goal_name)

        self.plot_bvc = plot_bvc

        # Step once
        self.step(self.timestep)

        # Track trial start time for per-trial timeouts
        self.trial_start_time = self.getTime()
        print(f"[DRIVER] Trial started at simulation time: {self.trial_start_time:.1f}s")

    ##########################################################################
    #                           PCN / RCN LOADING                            #
    ##########################################################################
    def load_pcns(self, enable_ojas: Optional[bool], enable_stdp: Optional[bool]):
        self.pcns = []
        for i, scale_def in enumerate(self.scales):
            scale_idx = scale_def["scale_index"]
            fname = f"pcn_scale_{scale_idx}.pkl"
            path = os.path.join(self.network_dir, fname)

            # Get corresponding grid cell network (may be None)
            gcn = self.gcns[i]
            num_grid_cells = scale_def.get("num_grid_cells", 0) if gcn else 0

            pcn = self._load_or_init_pcn_for_scale(
                path,
                scale_def,
                num_grid_cells,
                enable_ojas if enable_ojas else None,
                enable_stdp if enable_stdp else None,
            )

            self.pcns.append(pcn)

    def _load_or_init_pcn_for_scale(self, path, scale_def, num_grid_cells, enable_ojas, enable_stdp):
        try:
            with open(path, "rb") as f:
                pcn = pickle.load(f)
            print(f"[DRIVER] Loaded existing PCN from {path}")

            # Check PCN version compatibility
            pcn_class_name = pcn.__class__.__name__

            if pcn_class_name == "MultiscalePlaceCellWithGrid":
                # Check if loaded PCN has matching n_hd (head direction cells)
                if pcn.n_hd != self.n_hd:
                    print(f"[DRIVER] WARNING: Loaded PCN has n_hd={pcn.n_hd} but driver expects n_hd={self.n_hd}")
                    print(f"[DRIVER] Reinitializing hd_cell_trace tensor to match current n_hd")
                    pcn.n_hd = self.n_hd
                    # Reinitialize hd_cell_trace with correct shape
                    pcn.hd_cell_trace = torch.zeros(
                        (self.n_hd, 1, 1), dtype=torch.float64, device=self.device
                    )
                    # Reinitialize w_rec_hd with correct shape if it exists
                    if hasattr(pcn, 'w_rec_hd'):
                        pcn.w_rec_hd = torch.zeros(
                            (self.n_hd, pcn.num_pc, pcn.num_pc),
                            dtype=pcn.dtype,
                            device=self.device
                        )

                # Update parameters if needed
                if enable_ojas is not None:
                    pcn.enable_ojas = enable_ojas
                if enable_stdp is not None:
                    pcn.enable_stdp = enable_stdp

                # Update place cell inhibition parameters from scale definition
                pcn.gamma_pp = scale_def.get("gamma_pp", 0.5)
                pcn.gamma_pb = scale_def.get("gamma_pb", 0.3)

                # Update grid cell parameters from scale definition
                pcn.grid_influence = scale_def.get("grid_influence", 0.5)
                pcn.gamma_pg = scale_def.get("gamma_pg", 0.3)

                # Update correlation based weighting parameters from scale definition
                pcn.enable_correlation_weighting = scale_def.get("enable_correlation_weighting", True)
                pcn.correlation_window = scale_def.get("correlation_window", 100)
                pcn.correlation_update_freq = scale_def.get("correlation_update_freq", 10)
                pcn.correlation_scaling = scale_def.get("correlation_scaling", 2.0)
                pcn.min_correlation_weight = scale_def.get("min_correlation_weight", 0.1)
                pcn.correlation_threshold = scale_def.get("correlation_threshold", 0.01)

                # Update Oja's learning normalization parameters from scale definition
                if scale_def.get("alpha_pb") is not None:
                    pcn.alpha_pb = scale_def.get("alpha_pb")
                if scale_def.get("alpha_pg") is not None:
                    pcn.alpha_pg = scale_def.get("alpha_pg")

                print(f"[DRIVER] Updated MultiscalePlaceCellWithGrid PCN - grid_influence: {pcn.grid_influence}, gamma_pp: {pcn.gamma_pp}, gamma_pb: {pcn.gamma_pb}, alpha_pb: {pcn.alpha_pb:.4f}, alpha_pg: {pcn.alpha_pg:.4f}")
            else:
                # Update legacy PCN parameters
                if enable_ojas is not None:
                    pcn.enable_ojas = enable_ojas
                if enable_stdp is not None:
                    pcn.enable_stdp = enable_stdp

                # Update place cell inhibition parameters from scale definition
                pcn.gamma_pp = scale_def.get("gamma_pp", 0.5)
                pcn.gamma_pb = scale_def.get("gamma_pb", 0.3)

            print(f"[DRIVER] Updated PCN for {path} - enable_ojas: {pcn.enable_ojas}, enable_stdp: {pcn.enable_stdp}")

        except (FileNotFoundError, pickle.UnpicklingError):
            print(f"[DRIVER] Initializing new PCN for {path}")

            # Get BVC parameters from scale definition
            num_bvc_per_dir = scale_def.get("num_bvc_per_dir", 50)

            bvc = BoundaryVectorCellLayer(
                max_dist=self.max_dist,
                n_res=720,
                n_hd=self.n_hd,
                sigma_theta=scale_def.get("sigma_theta"),
                sigma_r=scale_def.get("sigma_r"),
                num_bvc_per_dir=num_bvc_per_dir,
                device=self.device,
            )

            print(f"[DRIVER] Created BVC layer with {num_bvc_per_dir} BVCs per direction (total: {num_bvc_per_dir * self.n_hd} BVCs)")

            # Check if grid cells are enabled for this scale
            if num_grid_cells > 0:
                # Get weight initialization parameters
                w_in_init_ratio = scale_def.get("w_in_init_ratio", 0.25)
                w_grid_init_ratio = scale_def.get("w_grid_init_ratio", 0.25)

                # Get correlation based weighting parameters
                enable_correlation_weighting = scale_def.get("enable_correlation_weighting", True)
                correlation_window = scale_def.get("correlation_window", 100)
                correlation_update_freq = scale_def.get("correlation_update_freq", 10)
                correlation_scaling = scale_def.get("correlation_scaling", 2.0)
                min_correlation_weight = scale_def.get("min_correlation_weight", 0.1)
                correlation_threshold = scale_def.get("correlation_threshold", 0.01)

                # Get Oja's learning normalization parameters
                alpha_pb = scale_def.get("alpha_pb", None)  # None will use default sqrt(0.5)
                alpha_pg = scale_def.get("alpha_pg", None)  # None will use default sqrt(0.5)

                # Use MultiscalePlaceCellWithGrid
                # Note: Proximity suppression is now handled in the grid cell layer
                pcn = MultiscalePlaceCellWithGrid(
                    bvc_layer=bvc,
                    num_pc=scale_def["num_pc"],
                    num_grid_cells=num_grid_cells,
                    timestep=self.timestep,
                    n_hd=self.n_hd,
                    enable_ojas=enable_ojas if enable_ojas is not None else False,
                    enable_stdp=enable_stdp if enable_stdp is not None else False,
                    w_in_init_ratio=w_in_init_ratio,
                    w_grid_init_ratio=w_grid_init_ratio,
                    w_grid_init_strategy=scale_def.get('w_grid_init_strategy', 'balanced_modules'),
                    gc_num_modules=scale_def.get('num_modules'),
                    gc_cells_per_module=scale_def.get('cells_per_module'),
                    grid_influence=scale_def.get("grid_influence", 0.5),
                    gamma_pp=scale_def.get("gamma_pp", 0.5),
                    gamma_pb=scale_def.get("gamma_pb", 0.25),
                    gamma_pg=scale_def.get("gamma_pg", 0.3),
                    alpha_pb=alpha_pb,
                    alpha_pg=alpha_pg,
                    enable_correlation_weighting = enable_correlation_weighting,
                    correlation_window = correlation_window,
                    correlation_update_freq = correlation_update_freq,
                    correlation_scaling = correlation_scaling,
                    min_correlation_weight = min_correlation_weight,
                    correlation_threshold = correlation_threshold,
                    device=self.device,
                )
                alpha_pb_val = alpha_pb if alpha_pb is not None else np.sqrt(0.5)
                alpha_pg_val = alpha_pg if alpha_pg is not None else np.sqrt(0.5)
                print(f"[DRIVER] Created MultiscalePlaceCellWithGrid with {num_grid_cells} grid cells, grid_influence={scale_def.get('grid_influence', 0.5)}, w_in_ratio={w_in_init_ratio}, w_grid_ratio={w_grid_init_ratio}, alpha_pb={alpha_pb_val:.4f}, alpha_pg={alpha_pg_val:.4f}")
            else:
                # Use standard PlaceCellLayer
                w_in_init_ratio = scale_def.get("w_in_init_ratio", 0.25)

                pcn = PlaceCellLayer(
                    bvc_layer=bvc,
                    num_pc=scale_def["num_pc"],
                    timestep=self.timestep,
                    n_hd=self.n_hd,
                    enable_ojas=enable_ojas,
                    enable_stdp=enable_stdp,
                    w_in_init_ratio=w_in_init_ratio,
                    gamma_pp=scale_def.get("gamma_pp", 0.5),
                    gamma_pb=scale_def.get("gamma_pb", 0.3),
                    device=self.device,
                )
                print(f"[DRIVER] Created standard PlaceCellLayer without grid cells, w_in_ratio={w_in_init_ratio}")

        return pcn

    def load_rcns(self):
        self.rcns = []
        for scale_def in self.scales:
            scale_idx = scale_def["scale_index"]
            fname = f"rcn_scale_{scale_idx}.pkl"
            path = os.path.join(self.network_dir, fname)
            learning_rate = scale_def["rcn_learning_rate"]
            rcn = self._load_or_init_rcn_for_scale(path, scale_def, learning_rate)
            self.rcns.append(rcn)

    def _load_or_init_rcn_for_scale(self, path, scale_def, learning_rate):
        try:
            with open(path, "rb") as f:
                rcn = pickle.load(f)
            print(f"[DRIVER] Loaded existing RCN from {path}")
        except:
            print(f"[DRIVER] Initializing new RCN for {path} with learning rate {learning_rate}")
            # Get sigma_pc_s from scale definition (use sigma_pc_s if provided, otherwise sigma_r)
            sigma_pc_s = scale_def.get("sigma_pc_s", scale_def.get("sigma_r"))

            rcn = RewardCellLayerTest(
                num_place_cells=scale_def["num_pc"],
                num_replay=3,
                learning_rate=learning_rate,
                replay_timesteps=scale_def.get("replay_timesteps", 20),
                replay_decay_factor=scale_def.get("replay_decay_factor", 6),
                custom_replay_timesteps=scale_def.get("custom_replay_timesteps", _steps_for_scale(scale_def)),
                initial_value_multiplier=scale_def.get("initial_value_multiplier", 1.0),
                sigma_pc_s=sigma_pc_s,
                device=self.device,
            )
        return rcn

    def _load_goal_specific_rcns(self, goal_name):
        """Load goal-specific RCNs for EXPLOIT_LOCATIONS_RANDOM mode"""
        multi_goal_dir = os.path.join(self.network_dir, "multi_goal_rewards")

        if not os.path.exists(multi_goal_dir):
            print(f"[WARNING] Multi-goal rewards directory not found: {multi_goal_dir}")
            print(f"[WARNING] Make sure to run LEARN_LOCATIONS_COVERAGE first!")
            return

        print(f"[DRIVER] Loading goal-specific RCNs for goal: {goal_name}")
        self.rcns = []

        for scale_def in self.scales:
            scale_idx = scale_def["scale_index"]
            goal_rcn_path = os.path.join(
                multi_goal_dir, f"rcn_scale_{scale_idx}_goal_{goal_name}.pkl"
            )

            try:
                with open(goal_rcn_path, "rb") as f:
                    rcn = pickle.load(f)
                print(f"[DRIVER] Loaded goal-specific RCN: {goal_rcn_path}")
                self.rcns.append(rcn)
            except FileNotFoundError:
                print(f"[ERROR] Goal-specific RCN not found: {goal_rcn_path}")
                print(f"[ERROR] Make sure LEARN_LOCATIONS_COVERAGE has been run for this goal!")
                raise

        # Update single-scale reference
        self.rcn = self.rcns[0] if self.rcns else None
        print(f"[DRIVER] Loaded {len(self.rcns)} goal-specific RCNs for '{goal_name}'")

    ##########################################################################
    #                        GRID CELL NETWORK INITIALIZATION                #
    ##########################################################################

    def init_grid_cell_networks(self):
        """Initialize grid cell networks for each scale based on scale parameters."""
        self.gcns = []

        for scale_def in self.scales:
            scale_idx = scale_def["scale_index"]
            fname = f"gcn_scale_{scale_idx}.pkl"
            path = os.path.join(self.network_dir, fname)

            try:
                # Try to load existing grid cell network
                with open(path, "rb") as f:
                    gcn = pickle.load(f)
                print(f"[DRIVER] Loaded existing GCN from {path}")
            except (FileNotFoundError, pickle.UnpicklingError):
                # Initialize new grid cell network with scale-specific parameters
                print(f"[DRIVER] Initializing new GCN for scale {scale_idx}")

                # Extract grid cell parameters for module-based GCN
                num_grid_cells = scale_def.get("num_grid_cells", 0)
                num_modules = scale_def.get("num_modules", 8)
                cells_per_module = scale_def.get("cells_per_module", max(1, num_grid_cells // max(1, num_modules)))
                spread_range = scale_def.get("spread_range", (1.2, 1.2))
                scale_multiplier = scale_def.get("scale_multiplier", 1.0)
                translation_scale = scale_def.get("translation_scale", 1.0)
                mask_resolution = scale_def.get("mask_resolution", 128)
                smooth_sigma = scale_def.get("smooth_sigma", 1.5)

                # Skip grid cell creation if num_grid_cells is 0
                if num_grid_cells == 0:
                    self.gcns.append(None)
                    continue

                # Create new grid cell network (module + phase-based + world mask)
                gcn = GridCellLayer(
                    num_modules=num_modules,
                    cells_per_module=cells_per_module,
                    spread_range=spread_range,
                    scale_multiplier=scale_multiplier,
                    translation_scale=translation_scale,
                    threshold=0.7,
                    threshold_type='soft',
                    normalization='per-cell',
                    world_name=self.world_name,
                    mask_resolution=mask_resolution,
                    smooth_sigma=smooth_sigma,
                    device=self.device.type,
                    dtype=self.dtype,
                )

            # Add to list of grid cell networks
            self.gcns.append(gcn)

    ##########################################################################
    #                        GOAL / TRIAL / COVERAGE SETUP                   #
    ##########################################################################

    def _setup_goals(self, goal_config, goal_location):
        """Setup unified goal system supporting both single and multi-goal modes"""
        self.goals = []
        self.multi_goal_mode = False

        if goal_config is None:
            # Legacy single-goal mode
            self.goals.append({
                "name": "default",
                "location": goal_location if goal_location else [-3, 3],
                "radius": self.goal_r["explore"],
                "visited": False,
                "active": True
            })
            self.goal_location = self.goals[0]["location"]
        elif goal_config["type"] == "single":
            # Single goal configuration
            self.goals.append({
                "name": goal_config.get("name", "default"),
                "location": goal_config["location"],
                "radius": goal_config.get("radius", self.goal_r["explore"]),
                "visited": False,
                "active": True
            })
            self.goal_location = self.goals[0]["location"]
        elif goal_config["type"] == "multi":
            # Multi-goal configuration
            for goal in goal_config["goals"]:
                self.goals.append({
                    "name": goal["name"],
                    "location": goal["location"],
                    "radius": goal["radius"],
                    "visited": False,
                    "active": goal_config.get("target_goal") == goal["name"] if "target_goal" in goal_config else False
                })

            # Set target goal if specified (for EXPLOIT_LOCATIONS modes)
            if "target_goal" in goal_config:
                self.active_goal_name = goal_config["target_goal"]

            self.multi_goal_mode = True

            # Initialize goal tracking for learning modes
            if self.robot_mode in {RobotMode.LEARN_LOCATIONS_COVERAGE, RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO}:
                self.goal_place_cell_associations = {
                    goal["name"]: [None] * len(self.scales) for goal in self.goals
                }
                self.goal_association_step = {
                    goal["name"]: [None] * len(self.scales) for goal in self.goals
                }
                self.goal_place_cell_activations = {
                    goal["name"]: [None] * len(self.scales) for goal in self.goals
                }
                self.goal_visit_counts = {
                    goal["name"]: 0 for goal in self.goals
                }
                self.goal_currently_in = {
                    goal["name"]: False for goal in self.goals
                }

                # Threshold for activation similarity (within 20% = use connections as tiebreaker)
                self.ACTIVATION_SIMILARITY_THRESHOLD = 0.20

            # Initialize coverage tracking for modes that use it
            if self.robot_mode in {RobotMode.LEARN_LOCATIONS_COVERAGE, RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO,
                                   RobotMode.PLOTTING_COVERAGE_AUTO}:
                if self.environment_size and self.grid_size and self.coverage_percentage:
                    self._setup_coverage_tracking(self.environment_size, self.grid_size, self.coverage_percentage)

            print(f"[DRIVER] Multi-goal mode with {len(self.goals)} goals:")
            for goal in self.goals:
                status = "ACTIVE" if goal.get("active", False) else "inactive"
                print(f"  - {goal['name']}: {goal['location']} (radius: {goal['radius']}) [{status}]")

    def _setup_trials(self, trial_config):
        """Store trial configuration for reference"""
        if not trial_config:
            trial_config = {"type": "simple", "count": 1, "start_locations": [[0, 0]]}

        self.trial_config = trial_config

        # Handle different trial count keys
        trial_count = trial_config.get('count') or trial_config.get('trials_per_goal', 1)
        print(f"[DRIVER] Trial config: {trial_config['type']} - {trial_count} trials")

    def _setup_coverage_tracking(self, environment_size, grid_size, coverage_percentage):
        """Initialize coverage tracking for LEARN_LOCATIONS_COVERAGE mode"""
        if environment_size is None or grid_size is None or coverage_percentage is None:
            raise ValueError("Coverage parameters must be provided for LEARN_LOCATIONS_COVERAGE mode")

        self.environment_size = environment_size  # [width, height] in meters
        self.grid_size = grid_size  # Grid cell size in meters
        self.target_coverage_percentage = coverage_percentage  # Target coverage (0.0-1.0)

        # Calculate grid dimensions
        self.grid_width = int(environment_size[0] / grid_size)
        self.grid_height = int(environment_size[1] / grid_size)
        self.total_grid_cells = self.grid_width * self.grid_height

        # Initialize coverage grid (False = unvisited, True = visited)
        self.coverage_grid = [[False for _ in range(self.grid_width)] for _ in range(self.grid_height)]

        # Coverage tracking variables
        self.visited_cells = 0
        self.current_coverage_percentage = 0.0

        print(f"[COVERAGE] Environment: {environment_size[0]}x{environment_size[1]}m")
        print(f"[COVERAGE] Grid size: {grid_size}m")
        print(f"[COVERAGE] Grid dimensions: {self.grid_width}x{self.grid_height} ({self.total_grid_cells} total cells)")
        print(f"[COVERAGE] Target coverage: {coverage_percentage*100:.1f}%")

    def _update_coverage(self, robot_position):
        """Update coverage grid based on robot's current position"""
        # Convert world coordinates to grid coordinates
        # Assuming world center is at (0,0) and extends from -size/2 to +size/2
        world_x, world_z = robot_position[0], robot_position[1]

        # Convert to grid coordinates (0 to grid_width/height-1)
        grid_x = int((world_x + self.environment_size[0]/2) / self.grid_size)
        grid_z = int((world_z + self.environment_size[1]/2) / self.grid_size)

        # Clamp to grid bounds
        grid_x = max(0, min(self.grid_width - 1, grid_x))
        grid_z = max(0, min(self.grid_height - 1, grid_z))

        # Mark cell as visited if not already visited
        if not self.coverage_grid[grid_z][grid_x]:
            self.coverage_grid[grid_z][grid_x] = True
            self.visited_cells += 1
            self.current_coverage_percentage = self.visited_cells / self.total_grid_cells

            # Optional: Print coverage updates at intervals
            if self.visited_cells % 100 == 0:
                print(f"[COVERAGE] Visited {self.visited_cells}/{self.total_grid_cells} cells ({self.current_coverage_percentage*100:.1f}%)")

    def _check_coverage_complete(self):
        """Check if target coverage percentage has been reached"""
        return self.current_coverage_percentage >= self.target_coverage_percentage

    def _update_distance_tracking(self):
        """Update total distance traveled for random spawn mode"""
        if self.robot_mode in {RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO}:
            current_pos = self.robot.getField("translation").getSFVec3f()
            current_position_2d = [current_pos[0], current_pos[2]]  # [x, z]

            if self.last_position is not None:
                # Calculate distance moved since last update
                dx = current_position_2d[0] - self.last_position[0]
                dz = current_position_2d[1] - self.last_position[1]
                distance_moved = math.sqrt(dx*dx + dz*dz)
                self.total_distance_traveled += distance_moved

            self.last_position = current_position_2d


    ########################################### RUN LOOP ###########################################

    def run(self):
        print(f"[DRIVER] Starting robot in {self.robot_mode}")
        if self.multi_goal_mode:
            print(f"[DRIVER] Multi-goal mode with {len(self.goals)} goals")
            for goal in self.goals:
                status = "ACTIVE" if goal.get("active", False) else "inactive"
                print(f"[DRIVER] Goal: {goal['name']} at {goal['location']} [{status}]")
        else:
            print(f"[DRIVER] Single goal at {self.goal_location}")

        while not self.done:
            if self.robot_mode == RobotMode.MANUAL_CONTROL:
                self.manual_control()
            elif self.robot_mode in (RobotMode.LEARN_OJAS,
                                      RobotMode.LEARN_HEBB,
                                      RobotMode.DMTP,
                                      RobotMode.PLOTTING,
                                      RobotMode.PLOTTING_AUTO,
                                      RobotMode.PLOTTING_COVERAGE_AUTO,
                                      RobotMode.LEARN_LOCATIONS_COVERAGE,
                                      RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO):
                self.explore()
            elif self.robot_mode in (RobotMode.EXPLOIT, RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO):
                self.exploit_v12()
            else:
                print("Unknown state. Exiting...")
                break

    ########################################### EXPLORE ###########################################

    def explore(self) -> None:
        """
        Handles exploration for multi-scale usage, calling compute_pcn_activations().
        """
        for _ in range(self.tau_w):
            # 1) Sense environment
            self.sense()

            # 4) compute pcn_activations => fill self.pcn_activations_list
            self.compute_pcn_activations()

            # 5) If DMTP or EXPOIT => reward updates
            if self.robot_mode == RobotMode.DMTP or self.robot_mode == RobotMode.EXPLOIT:
                actual_reward = self.get_actual_reward()
                for pcn, rcn in zip(self.pcns, self.rcns):
                    rcn.update_reward_cell_activations(pcn.place_cell_activations)
                    # rcn.td_update(pcn.place_cell_activations, next_reward=actual_reward)
                # # Turn towards heading 225°
                # desired_heading_deg = 90
                # # Compute the minimal angular difference (normalized to [-180, 180])
                # angle_to_turn_deg = desired_heading_deg - self.current_heading_deg
                # angle_to_turn_deg = ((angle_to_turn_deg + 180) % 360) - 180
                # angle_to_turn = np.deg2rad(angle_to_turn_deg)
                # self.turn(angle_to_turn)
                # self.check_goal_reached()
                # self.update_hmaps()
                # self.forward()        
                # break 

            # 6) If collisions => turn away
            if torch.any(self.collided):
                random_angle = np.random.uniform(-np.pi, np.pi)
                self.turn(random_angle)
                break

            # 7) Check goal, update hmaps, forward
            self.check_goal_reached()

            # Update coverage tracking if in LEARN_LOCATIONS_COVERAGE or PLOTTING_COVERAGE_AUTO mode
            if self.robot_mode in {RobotMode.LEARN_LOCATIONS_COVERAGE, RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO,
                                   RobotMode.PLOTTING_COVERAGE_AUTO}:
                curr_pos = self.robot.getField("translation").getSFVec3f()
                robot_pos = [curr_pos[0], curr_pos[2]]  # [x, z] coordinates
                self._update_coverage(robot_pos)

            # Update distance tracking if in EXPLOIT_LOCATIONS_RANDOM mode
            if self.robot_mode in {RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO}:
                self._update_distance_tracking()

            self.update_hmaps(update_loc=True,
                              update_pcn=True,
                              update_gcn=True,
                              update_scale_priority=True if self.robot_mode == RobotMode.EXPLOIT else False,
                              update_prox=True if (self.use_prox_mod and self.robot_mode == RobotMode.LEARN_OJAS) else False)
            self.forward()

        # A small random turn at the end
        self.turn(np.random.normal(0, np.deg2rad(30)))

    ########################################### EXPLOIT ###########################################

    def exploit_v10(self):
        """
        Boltzmann-weighted multi-scale preplay exploitation.

        Core philosophy:
        - Evaluate trajectories across all spatial scales (small, medium, large)
        - Evaluate all 8 head directions for each scale
        - Each trajectory has multiple steps with rewards and angles
        - Compute discounted total reward for each trajectory
        - Compute discounted net direction vector for each trajectory
        - Use Boltzmann distribution to weight trajectories by their rewards
        - Combine all trajectory directions using Boltzmann probabilities
        - Return final movement direction and expected value

        Key innovations:
        1. Multi-scale integration: Evaluates trajectories at all scales simultaneously
        2. Temporal discounting: Earlier rewards and directions count more
        3. Boltzmann weighting: Higher-reward trajectories have exponentially stronger influence
        4. Direction vector averaging: Maintains heading consistency across trajectories
        5. Global decision: Single movement direction derived from all imagined futures

        Parameters are defined within the function for clarity.
        """
        #===================================================================
        # EXPLOIT V10 PARAMETERS
        #===================================================================

        # --- Boltzmann Preplay Configuration ---
        num_preplay_steps = 1              # Number of steps per trajectory
        discount_factor = 0.9              # Temporal discount (gamma)
        inverse_temperature = 2.0          # Boltzmann selectivity (beta)

        # --- Safety & Loop Detection ---
        min_safe_distance = 1           # Minimum obstacle clearance
        loop_threshold = 5                 # Number of loops before forcing exploration
        max_steps_between_loops = 10       # Max steps between loops to count
        forced_exploration_steps = 10      # Steps to force exploration
        cooldown_steps = 20                # Cooldown after forced exploration

        # --- Trajectory Suppression (Spatial Aliasing Correction) ---
        trajectory_suppression_duration = 5  # Steps to suppress a trajectory after collision
        top_k_suppress = 2                   # Number of top trajectories to suppress on collision

        # --- Debug ---
        debug_print_interval = 100         # Print debug info every N steps

        #===================================================================

        #-------------------------------------------------------------------
        # 1) Sense and compute: update heading, place/boundary cell activations
        #-------------------------------------------------------------------
        self.sense()

        # Debug: Log suppression state periodically
        if debug_print_interval > 0 and (self.step_count % debug_print_interval) <= 10:
            if len(self.suppressed_trajectories) > 0:
                print(f"[SUPPRESS] Active suppressions: {len(self.suppressed_trajectories)}")
                for (scale_idx, direction), remaining in self.suppressed_trajectories.items():
                    print(f"  Scale {scale_idx}, {direction*45:3d}° -> {remaining} steps remaining")
        self.compute_pcn_activations()
        self.update_hmaps(update_loc=True, update_pcn=True, update_scale_priority=True)
        self.check_goal_reached()

        if self.robot_mode in {RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO}:
            self._update_distance_tracking()

        # Save old PCN activations for each scale (for TD learning)
        old_pcn_activations = [pcn.place_cell_activations.clone() for pcn in self.pcns]

        # Exploit can only begin with at least tau_w steps
        if self.step_count <= self.tau_w:
            return

        #-------------------------------------------------------------------
        # 2) Forced Exploration Check
        #-------------------------------------------------------------------
        if self.force_explore_count > 0:
            self.force_explore_count -= 1
            if self.force_explore_count == 0:
                print("[EXPLOIT_V10] Forced exploration complete. Resuming Boltzmann navigation...")

            self.explore()
            return

        #-------------------------------------------------------------------
        # 3) Loop Detection - Detect excessive rotation and force exploration
        #-------------------------------------------------------------------
        if not hasattr(self, 'rotation_accumulator'):
            self.rotation_accumulator = 0.0
            self.rotation_loop_count = 0
            self.steps_since_last_loop = 0

        if not hasattr(self, 'last_heading_deg') or self.last_heading_deg is None:
            self.last_heading_deg = self.current_heading_deg

        heading_diff = self.current_heading_deg - self.last_heading_deg
        heading_diff = ((heading_diff + 180) % 360) - 180  # Normalize to [-180, 180]
        self.rotation_accumulator += abs(heading_diff)
        self.last_heading_deg = self.current_heading_deg

        if self.rotation_accumulator >= 360.0:
            self.rotation_loop_count += 1
            self.rotation_accumulator -= 360.0
            if self.steps_since_last_loop > max_steps_between_loops:
                self.rotation_loop_count = 1
            self.steps_since_last_loop = 0

            if self.rotation_loop_count >= loop_threshold:
                self.rotation_loop_count = 0
                self.rotation_accumulator = 0.0
                self.steps_since_last_loop = 0
                print(f"[EXPLOIT_V10] Detected {loop_threshold} loops within {max_steps_between_loops} steps. Forcing exploration.")

                # Start forced exploration
                self.force_explore_count = forced_exploration_steps
                self.explore()
                return
        else:
            self.steps_since_last_loop += 1
            if self.steps_since_last_loop > max_steps_between_loops:
                self.rotation_loop_count = 0
                if use_scale_reliability and hasattr(self, "loop_scale_contributions"):
                    self.loop_scale_contributions.fill_(0.0)

        #-------------------------------------------------------------------
        # 4) Compute obstacle distances per head direction (for safety check)
        #-------------------------------------------------------------------
        boundaries_rolled = torch.roll(self.boundaries, shifts=len(self.boundaries) // 2)
        num_points_per_hd = len(boundaries_rolled) // self.n_hd

        distances_per_hd = torch.tensor([
            torch.min(boundaries_rolled[i * num_points_per_hd: (i + 1) * num_points_per_hd])
            for i in range(self.n_hd)
        ], device=self.device, dtype=self.dtype)

        # Precompute safety mask for use inside hierarchical preplay (optional)
        safety_mask = None
        if use_safety_in_preplay:
            safety_mask = distances_per_hd >= min_safe_distance

        #-------------------------------------------------------------------
        # 5) Boltzmann multi-scale preplay
        #-------------------------------------------------------------------
        # Prepare scale data: list of (scale_name, pcn, rcn) tuples
        scales_data = [
            (scale_def['name'], pcn, rcn)
            for scale_def, pcn, rcn in zip(self.scales, self.pcns, self.rcns)
        ]

        # Enable debug for periodic output
        debug_enabled = debug_print_interval > 0 and (self.step_count % debug_print_interval) <= 10

        # Call the Boltzmann preplay function (now returns extended tuple with tensors)
        # Note: We use the first PCN's method but pass all scales data
        (final_direction_deg, expected_value, combined_vector,
         discounted_returns, direction_vectors, boltzmann_probs, trajectory_metadata) = self.pcns[0].boltzmann_multiscale_preplay(
            scales_data=scales_data,
            num_steps=num_preplay_steps,
            discount_factor=discount_factor,
            inverse_temperature=inverse_temperature,
            debug=debug_enabled
        )

        #-------------------------------------------------------------------
        # 5b) Trajectory suppression: filter out suppressed trajectories
        #-------------------------------------------------------------------
        suppressed_mask = self._get_suppression_mask(trajectory_metadata)
        active_traj_mask = ~suppressed_mask  # Invert: True = not suppressed

        if not torch.any(active_traj_mask):
            # All trajectories suppressed -> force exploration
            print("[EXPLOIT_V10] All trajectories suppressed. Forcing exploration.")
            self.explore()
            return

        # Filter out suppressed trajectories
        if torch.any(suppressed_mask):
            # Some trajectories are suppressed, filter them out
            boltzmann_probs = boltzmann_probs[active_traj_mask]
            direction_vectors = direction_vectors[active_traj_mask]
            discounted_returns = discounted_returns[active_traj_mask]
            trajectory_metadata = [trajectory_metadata[i] for i, active in enumerate(active_traj_mask) if active]

            # Renormalize probabilities after removing suppressed trajectories
            boltzmann_probs = boltzmann_probs / torch.clamp(torch.sum(boltzmann_probs), min=1e-9)

            if debug_enabled:
                num_suppressed = torch.sum(suppressed_mask).item()
                print(f"[EXPLOIT_V10] Filtered {num_suppressed} suppressed trajectories")

        #-------------------------------------------------------------------
        # 6) Safety filtering: restrict to safe directions before finalizing
        #-------------------------------------------------------------------
        # Build per-trajectory mask based on discrete head-direction safety
        safe_traj_mask = torch.tensor(
            [distances_per_hd[traj_meta['direction']] >= min_safe_distance for traj_meta in trajectory_metadata],
            dtype=torch.bool,
            device=self.device,
        )

        if not torch.any(safe_traj_mask):
            # No safe directions -> explore instead of taking an unsafe action
            print("[EXPLOIT_V10] No safe trajectories available. Forcing exploration.")
            self.explore()
            return

        # Renormalize probabilities over safe trajectories only
        safe_probs = boltzmann_probs[safe_traj_mask]
        safe_probs = safe_probs / torch.clamp(torch.sum(safe_probs), min=1e-9)

        safe_vectors = direction_vectors[safe_traj_mask]
        safe_returns = discounted_returns[safe_traj_mask]

        # Recompute combined vector and expected value over safe set
        combined_vector = torch.sum(safe_probs.unsqueeze(1) * safe_vectors, dim=0)
        expected_value = torch.sum(safe_probs * safe_returns)

        # Robust fallback if combined vector is near zero
        combined_magnitude = torch.norm(combined_vector)
        epsilon = 1e-6
        if combined_magnitude < epsilon:
            max_idx = torch.argmax(safe_returns)
            combined_vector = safe_vectors[max_idx]
            expected_value = safe_returns[max_idx]
            if debug_enabled:
                print(f"[EXPLOIT_V10] Fallback: safe vector near zero, using best safe trajectory")

        # Final direction from safe combined vector
        final_direction_rad = torch.atan2(combined_vector[1], combined_vector[0])
        final_direction_deg = float((final_direction_rad * (180.0 / np.pi)).item())
        if final_direction_deg < 0:
            final_direction_deg += 360.0

        self.action_heading_deg = final_direction_deg

        if debug_enabled:
            # Compute scale contributions from safe trajectories
            safe_metadata = [trajectory_metadata[i] for i, is_safe in enumerate(safe_traj_mask) if is_safe]
            scale_contributions = []
            for scale_idx in range(len(scales_data)):
                scale_mass = sum(safe_probs[i].item() for i, meta in enumerate(safe_metadata) if meta['scale_idx'] == scale_idx)
                scale_contributions.append(scale_mass)

            # Get confidence (max probability among safe trajectories)
            confidence = torch.max(safe_probs).item()

            # Format scale contributions string
            scale_str = ' '.join([f"{scales_data[i][0][0]}:{c:.2f}" for i, c in enumerate(scale_contributions)])

            print(f"[EXPLOIT_V10 #{self.step_count}] θ={self.action_heading_deg:.0f}° V={expected_value:.3f} "
                  f"Conf={confidence:.2f} Scales:[{scale_str}]")

        #-------------------------------------------------------------------
        # 6b) Store decision for credit assignment (before movement)
        #-------------------------------------------------------------------
        # Store the safe trajectories and their probabilities for collision detection
        safe_metadata = [trajectory_metadata[i] for i, is_safe in enumerate(safe_traj_mask) if is_safe]
        self.last_trajectory_probs = safe_probs.clone()
        self.last_trajectory_metadata = safe_metadata.copy()

        #-------------------------------------------------------------------
        # 7) Execute movement
        #-------------------------------------------------------------------
        self._execute_movement(self.action_heading_deg, False)

        #-------------------------------------------------------------------
        # 8) (Optional) TD Learning Step
        #-------------------------------------------------------------------
        if self.td_learning:
            for i, scale_def in enumerate(self.scales):
                pcn, rcn = self.pcns[i], self.rcns[i]
                new_pcn_activations = pcn.place_cell_activations
                rcn.update_reward_cell_activations(new_pcn_activations, visit=False)
                observed_reward = float(rcn.reward_cell_activations.item())
                rcn.td_update(old_pcn_activations[i], observed_reward)

        #-------------------------------------------------------------------
        # 9) Collision detection and trajectory suppression
        #-------------------------------------------------------------------
        # Note: Check collision status at the START of the next timestep
        # The collision will be detected in the next exploit call after sense()
        # For now, we'll check if we had a collision in the previous step
        if torch.any(self.collided):
            self._suppress_trajectories_on_collision(
                top_k=top_k_suppress,
                duration=trajectory_suppression_duration
            )

        # Decay all active suppressions
        self._decay_suppressions()

        return

    ########################################### EXPLOIT V11 ###########################################

    def exploit_v11(self):
        """
        Hierarchical multi-scale preplay exploitation with entropy-based scale selection.

        Core philosophy:
        - Evaluate trajectories across all spatial scales (small, medium, large)
        - Evaluate all 8 head directions for each scale
        - Use TWO-LEVEL normalization instead of flat Boltzmann distribution:
          1. Within each scale: Compute Boltzmann over directions P(d|s)
          2. Across scales: Score by mean return and entropy, compute P(s)
        - Form joint distribution: P(s,d) = P(s) × P(d|s)
        - Apply safety filtering and combine direction vectors
        - Return final movement direction and expected value

        Key innovations compared to exploit_v10:
        1. Entropy-based scale quality: Low entropy = clear signal = trust this scale
        2. Scale scoring: Q_s = alpha*M_s - gamma*H_s (reward vs uncertainty tradeoff)
        3. Temporal stability: EMA over scale weights P(s) across timesteps
        4. Hierarchical structure: Prevents mediocre trajectories from diluting good ones
        5. Better scale selection: Explicitly favors confident, high-reward scales
        6. Dual-threshold loop detection: Early reliability penalty (2 loops), late forced exploration (5 loops)

        Spatial aliasing correction mechanisms (configurable):
        - Trajectory suppression: Temporarily blocks specific (scale, direction) pairs after collisions
        - Scale reliability: Long-term per-scale trust adjustment based on outcomes
        - Loop detection: Two-stage response to excessive rotation (reliability then exploration)

        Parameters are defined at the top of the function for clarity.
        """
        #===================================================================
        # EXPLOIT V11 PARAMETERS
        #===================================================================

        # --- Hierarchical Preplay Configuration ---
        num_preplay_steps = 2              # Number of steps per trajectory
        discount_factor = 0.6              # 0.9 Temporal discount (gamma) 95
        within_scale_beta = 100           # 2 Inverse temperature for P(d|s) within each scale 300/500
        scale_selection_beta = 1.0         # Inverse temperature for scale selection softmax (higher = more decisive)
        ema_lambda = 0.15                   # 0.1 EMA decay for scale weights (0.1 = 10% new, 90% old)

        # --- Safety & Loop Detection ---
        min_safe_distance = 1                        # Minimum obstacle clearance
        loop_threshold_reliability = 1               # Loops before applying reliability penalty
        loop_threshold_forced_exploration = 10        # Loops before forcing exploration
        max_steps_between_loops = 10                 # Max steps between loops to count
        forced_exploration_steps = 10                # Steps to force exploration
        cooldown_steps = 20                          # Cooldown after forced exploration

        # --- Trajectory Suppression (Spatial Aliasing Correction) ---
        trajectory_suppression_duration = 10  # 5 Steps to suppress a trajectory after collision
        top_k_suppress = 2                   # Number of top trajectories to suppress on collision

        # --- Spatial Aliasing Correction Strategy ---
        use_trajectory_suppression = False      # Mechanism 1: Per-trajectory blocking
        use_loop_forced_exploration = False     # Original rotation-based exploration
        use_scale_reliability = True           # Mechanism 2: Per-scale reliability scoring
        use_safety_in_preplay = True            # If True, unsafe headings are zeroed before scoring scales (approach 2)

        # --- Scale Reliability Parameters (only used if use_scale_reliability=True) ---
        reliability_bad_factor = 0.8           # Multiplicative factor for bad outcomes (e.g., 0.8 = multiply by 0.8)
        reliability_good_factor = 1.1          # Multiplicative factor for good outcomes (e.g., 1.1 = multiply by 1.1, capped at 1.0)
        reliability_attribution = 'dominant'   # 'weighted' or 'dominant'
        reliability_min_floor = 0.1            # Minimum reliability value (prevents total suppression)
        reliability_good_cooldown_steps = 4      # After a bad update, wait this many steps before rewarding that scale

        # --- Debug ---
        debug_print_interval = 100         # Print debug info every N steps

        #===================================================================

        #-------------------------------------------------------------------
        # 1) Sense and compute: update heading, place/boundary cell activations
        #-------------------------------------------------------------------
        self.sense()

        # Debug: Log suppression state periodically
        if debug_print_interval > 0 and (self.step_count % debug_print_interval) <= 10:
            if len(self.suppressed_trajectories) > 0:
                print(f"[SUPPRESS] Active suppressions: {len(self.suppressed_trajectories)}")
                for (scale_idx, direction), remaining in self.suppressed_trajectories.items():
                    print(f"  Scale {scale_idx}, {direction*45:3d}° -> {remaining} steps remaining")

        self.compute_pcn_activations()
        self.update_hmaps(update_loc=True, update_pcn=True, update_scale_priority=True)
        self.check_goal_reached()

        if self.robot_mode in {RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO}:
            self._update_distance_tracking()

        # Save old PCN activations for each scale (for TD learning)
        old_pcn_activations = [pcn.place_cell_activations.clone() for pcn in self.pcns]

        # Exploit can only begin with at least tau_w steps
        if self.step_count <= self.tau_w:
            return

        #-------------------------------------------------------------------
        # 1b) Initialize scale reliability tracking on first call
        #-------------------------------------------------------------------
        if use_scale_reliability and self.scale_reliability is None:
            num_scales = len(self.scales)
            self.scale_reliability = torch.ones(num_scales, dtype=self.dtype, device=self.device)
            self.loop_scale_contributions = torch.zeros(num_scales, dtype=self.dtype, device=self.device)
            self.reliability_good_cooldown = torch.zeros(num_scales, dtype=torch.long, device=self.device)
            print(f"[EXPLOIT_V11] Initialized scale reliability tracking for {num_scales} scales")

        # Decay cooldown timers each step so recently penalized scales cannot be rewarded immediately
        if use_scale_reliability and hasattr(self, 'reliability_good_cooldown'):
            self.reliability_good_cooldown = torch.maximum(
                self.reliability_good_cooldown - 1,
                torch.zeros_like(self.reliability_good_cooldown)
            )

        #-------------------------------------------------------------------
        # 2) Forced Exploration Check
        #-------------------------------------------------------------------
        if self.force_explore_count > 0:
            self.force_explore_count -= 1
            if self.force_explore_count == 0:
                print("[EXPLOIT_V11] Forced exploration complete. Resuming hierarchical navigation...")

            self.explore()
            return

        #-------------------------------------------------------------------
        # 3) Debug flag (used throughout exploit_v11)
        #-------------------------------------------------------------------
        debug_enabled = (debug_print_interval > 0 and self.step_count % debug_print_interval == 0)

        #-------------------------------------------------------------------
        # 4) Loop Detection - Detect excessive rotation and force exploration
        #-------------------------------------------------------------------
        if not hasattr(self, 'rotation_accumulator'):
            self.rotation_accumulator = 0.0
            self.rotation_loop_count = 0
            self.steps_since_last_loop = 0

        if not hasattr(self, 'last_heading_deg') or self.last_heading_deg is None:
            self.last_heading_deg = self.current_heading_deg

        heading_diff = self.current_heading_deg - self.last_heading_deg
        heading_diff = ((heading_diff + 180) % 360) - 180  # Normalize to [-180, 180]
        self.rotation_accumulator += abs(heading_diff)
        self.last_heading_deg = self.current_heading_deg

        # Track scale contributions to rotation (for reliability penalties)
        if use_scale_reliability and self.last_scale_weights is not None:
            self.loop_scale_contributions += self.last_scale_weights * (abs(heading_diff) / 360.0)

        if self.rotation_accumulator >= 360.0:
            self.rotation_loop_count += 1
            self.rotation_accumulator -= 360.0
            if self.steps_since_last_loop > max_steps_between_loops:
                self.rotation_loop_count = 1
            self.steps_since_last_loop = 0

            # Check for reliability penalty threshold (earlier trigger)
            if use_scale_reliability and self.rotation_loop_count >= loop_threshold_reliability:
                if torch.sum(self.loop_scale_contributions) > 0:
                    for scale_idx in range(len(self.scales)):
                        contribution = self.loop_scale_contributions[scale_idx]
                        # Apply weighted multiplicative decay based on contribution
                        effective_factor = 1.0 - contribution * (1.0 - reliability_bad_factor)
                        self.scale_reliability[scale_idx] = torch.clamp(
                            self.scale_reliability[scale_idx] * effective_factor,
                            min=reliability_min_floor,
                            max=1.0
                        )
                        # Start cooldown for any scale that was penalized this step
                        if contribution > 0 and reliability_good_cooldown_steps > 0:
                            self.reliability_good_cooldown[scale_idx] = reliability_good_cooldown_steps
                    if debug_enabled:
                        print(f"[RELIABILITY] Loop penalty applied after {self.rotation_loop_count} loops")
                        print(f"[RELIABILITY] Loop contributions: {self.loop_scale_contributions.cpu().numpy()}")
                        print(f"[RELIABILITY] Updated reliability: {self.scale_reliability.cpu().numpy()}")
                    # Reset loop contributions after penalty
                    self.loop_scale_contributions.fill_(0.0)

            # Check for forced exploration threshold (later trigger)
            if self.rotation_loop_count >= loop_threshold_forced_exploration:
                self.rotation_loop_count = 0
                self.rotation_accumulator = 0.0
                self.steps_since_last_loop = 0
                if use_scale_reliability and hasattr(self, "loop_scale_contributions"):
                    self.loop_scale_contributions.fill_(0.0)
                print(f"[EXPLOIT_V11] Detected {loop_threshold_forced_exploration} loops within {max_steps_between_loops} steps.")

                # Start forced exploration (if enabled)
                if use_loop_forced_exploration:
                    print(f"[EXPLOIT_V11] Forcing exploration for {forced_exploration_steps} steps.")
                    self.force_explore_count = forced_exploration_steps
                    self.explore()
                    return
                else:
                    print(f"[EXPLOIT_V11] Forced exploration disabled. Resetting loop counter and continuing with reliability penalties.")
        else:
            self.steps_since_last_loop += 1
            if self.steps_since_last_loop > max_steps_between_loops:
                self.rotation_loop_count = 0

        #-------------------------------------------------------------------
        # 5) Prepare distance-per-direction array for safety filtering
        #-------------------------------------------------------------------
        boundaries_rolled = torch.roll(self.boundaries, shifts=len(self.boundaries) // 2)
        # Boundaries are structured as contiguous blocks per head direction; reshape then reduce to avoid Python loops.
        distances_per_hd = boundaries_rolled.reshape(self.n_hd, -1).amin(dim=1)

        # Optional safety mask for approach 2 (safety-aware scoring)
        safety_mask = None
        if use_safety_in_preplay:
            safety_mask = distances_per_hd >= min_safe_distance

        #-------------------------------------------------------------------
        # 6) Build scales_data for hierarchical preplay
        #-------------------------------------------------------------------
        scales_data = [
            (scale_def['name'], pcn, rcn)
            for scale_def, pcn, rcn in zip(self.scales, self.pcns, self.rcns)
        ]

        # Initialize EMA state for scale weights if needed
        if not hasattr(self, 'prev_scale_weights_v11'):
            self.prev_scale_weights_v11 = None

        #-------------------------------------------------------------------
        # 7) Call hierarchical_multiscale_preplay
        #-------------------------------------------------------------------
        (final_direction_deg, expected_value, combined_vector,
         discounted_returns, direction_vectors, joint_probs, trajectory_metadata, scale_weights) = self.pcns[0].hierarchical_multiscale_preplay(
            scales_data=scales_data,
            num_steps=num_preplay_steps,
            discount_factor=discount_factor,
            within_scale_beta=within_scale_beta,
            scale_selection_beta=scale_selection_beta,
            ema_lambda=ema_lambda,
            prev_scale_weights=self.prev_scale_weights_v11,
            scale_reliability=self.scale_reliability if use_scale_reliability else None,
            safety_mask=safety_mask,
            debug=debug_enabled
        )

        # Store scale weights for next timestep's EMA
        self.prev_scale_weights_v11 = scale_weights

        #-------------------------------------------------------------------
        # 8) Apply Suppression Filtering
        #-------------------------------------------------------------------
        suppressed_mask = self._get_suppression_mask(trajectory_metadata)
        active_traj_mask = ~suppressed_mask

        if not torch.any(active_traj_mask):
            # All trajectories suppressed -> force exploration
            print("[EXPLOIT_V11] All trajectories suppressed. Forcing exploration.")
            self.explore()
            return

        # Filter out suppressed trajectories
        if torch.any(suppressed_mask):
            # Some trajectories are suppressed, filter them out
            joint_probs = joint_probs[active_traj_mask]
            direction_vectors = direction_vectors[active_traj_mask]
            discounted_returns = discounted_returns[active_traj_mask]
            trajectory_metadata = [trajectory_metadata[i] for i, active in enumerate(active_traj_mask) if active]

            # Renormalize joint probabilities
            joint_probs = joint_probs / torch.clamp(torch.sum(joint_probs), min=1e-9)

            if debug_enabled:
                suppressed_count = torch.sum(suppressed_mask).item()
                print(f"[EXPLOIT_V11] Filtered {suppressed_count} suppressed trajectories, {len(trajectory_metadata)} remain")

        #-------------------------------------------------------------------
        # 9) Apply Safety Filtering
        #-------------------------------------------------------------------
        # Build safety mask: check if direction has sufficient clearance
        safe_traj_mask = torch.tensor(
            [distances_per_hd[traj_meta['direction']] >= min_safe_distance
             for traj_meta in trajectory_metadata],
            dtype=torch.bool,
            device=self.device,
        )

        if not torch.any(safe_traj_mask):
            # No safe directions -> explore instead of taking an unsafe action
            print("[EXPLOIT_V11] No safe trajectories available. Forcing exploration.")
            self.explore()
            return

        # Filter to safe trajectories and renormalize
        safe_probs = joint_probs[safe_traj_mask]
        safe_probs = safe_probs / torch.clamp(torch.sum(safe_probs), min=1e-9)

        safe_vectors = direction_vectors[safe_traj_mask]
        safe_returns = discounted_returns[safe_traj_mask]
        safe_metadata = [trajectory_metadata[i] for i, safe in enumerate(safe_traj_mask) if safe]

        # Recompute combined_vector and expected_value from safe trajectories only
        combined_vector = torch.sum(safe_probs.unsqueeze(1) * safe_vectors, dim=0)
        expected_value = torch.sum(safe_probs * safe_returns)

        if debug_enabled:
            num_safe = len(safe_metadata)
            unsafe_count = len(trajectory_metadata) - num_safe
            print(f"[EXPLOIT_V11] Safety filter: {num_safe} safe, {unsafe_count} unsafe")

        #-------------------------------------------------------------------
        # Opposing Vectors Check (Cross-Scale)
        #-------------------------------------------------------------------
        # Check if top-2 trajectories by return have opposing direction vectors
        # This operates across ALL scales on the safe trajectories

        opposition_threshold = -0.75  # Cosine similarity threshold for opposition

        if len(safe_returns) >= 2:
            # Find top 2 trajectories by discounted return (cross-scale)
            idx1 = torch.argmax(safe_returns).item()

            # Find second best (mask out idx1)
            safe_returns_masked = safe_returns.clone()
            safe_returns_masked[idx1] = -float('inf')
            idx2 = torch.argmax(safe_returns_masked).item()

            # Get their direction vectors
            v1 = safe_vectors[idx1]
            v2 = safe_vectors[idx2]

            # Compute cosine similarity
            norm1 = torch.norm(v1)
            norm2 = torch.norm(v2)

            if norm1 > 1e-9 and norm2 > 1e-9:
                cos_sim = torch.dot(v1, v2) / (norm1 * norm2)

                # Check if vectors are strongly opposing
                if cos_sim < opposition_threshold:
                    # Opposition detected - always use best trajectory
                    combined_vector = v1
                    expected_value = safe_returns[idx1]

                    if debug_enabled:
                        meta1 = safe_metadata[idx1]
                        meta2 = safe_metadata[idx2]
                        r1 = safe_returns[idx1].item()
                        r2 = safe_returns[idx2].item()
                        print(f"[EXPLOIT_V11] Opposition detected: cos_sim={cos_sim.item():.3f}")
                        print(f"  Top1: {meta1['scale_name'][0]}-{meta1['direction']*45:3d}° R={r1:.3f}")
                        print(f"  Top2: {meta2['scale_name'][0]}-{meta2['direction']*45:3d}° R={r2:.3f}")
                        print(f"  Resolution: Using best trajectory")

        # Fallback: if combined vector near zero, use max-return safe trajectory
        combined_magnitude = torch.norm(combined_vector)
        epsilon = 1e-6
        if combined_magnitude < epsilon:
            max_idx = torch.argmax(safe_returns)
            combined_vector = safe_vectors[max_idx]
            expected_value = safe_returns[max_idx]
            if debug_enabled:
                print(f"[EXPLOIT_V11] Fallback: combined vector near zero, using max-return trajectory")

        #-------------------------------------------------------------------
        # 10) Compute Final Angle
        #-------------------------------------------------------------------
        final_direction_rad = torch.atan2(combined_vector[1], combined_vector[0])
        final_direction_deg = float((final_direction_rad * (180.0 / np.pi)).item())

        if final_direction_deg < 0:
            final_direction_deg += 360.0

        self.action_heading_deg = final_direction_deg

        #-------------------------------------------------------------------
        # 11) Debug Output
        #-------------------------------------------------------------------
        if debug_enabled:
            # Compute confidence (max probability among safe trajectories)
            confidence = torch.max(safe_probs).item()

            # Compute scale contributions (sum of probabilities per scale)
            scale_contributions = []
            for scale_idx in range(len(scales_data)):
                scale_mass = sum(safe_probs[i].item() for i, meta in enumerate(safe_metadata)
                               if meta['scale_idx'] == scale_idx)
                scale_contributions.append(scale_mass)

            scale_str = ' '.join([f"{scales_data[i][0][0]}:{c:.2f}"
                                 for i, c in enumerate(scale_contributions)])

            # Add reliability info to debug output
            reliability_str = ""
            if use_scale_reliability and self.scale_reliability is not None:
                reliability_vals = ' '.join([f"{scales_data[i][0][0]}:{self.scale_reliability[i].item():.2f}"
                                            for i in range(len(scales_data))])
                reliability_str = f" Reliability:[{reliability_vals}]"

            print(f"[EXPLOIT_V11 #{self.step_count}] θ={final_direction_deg:.1f}° "
                  f"V={expected_value.item():.3f} Conf={confidence:.2f} Scales:[{scale_str}]{reliability_str}")

        #-------------------------------------------------------------------
        # 11b) Store decision for credit assignment (before movement)
        #-------------------------------------------------------------------
        # CRITICAL: Store state before movement so we can attribute outcomes to decisions
        self.last_trajectory_probs = safe_probs.clone()
        self.last_trajectory_metadata = safe_metadata.copy()
        if use_scale_reliability:
            # Map executed safe trajectory mass onto scales for reliability/rotation credit assignment
            executed_scale_weights = torch.zeros(len(scales_data), dtype=self.dtype, device=self.device)
            for prob, meta in zip(safe_probs, safe_metadata):
                executed_scale_weights[meta['scale_idx']] += prob
            self.last_scale_weights = executed_scale_weights

        #-------------------------------------------------------------------
        # 12) Execute Movement
        #-------------------------------------------------------------------
        self._execute_movement(self.action_heading_deg)

        #-------------------------------------------------------------------
        # 13) TD Learning Update for all scales
        #-------------------------------------------------------------------
        if self.td_learning:
            for i in range(len(self.pcns)):
                pcn, rcn = self.pcns[i], self.rcns[i]
                new_pcn_activations = pcn.place_cell_activations
                rcn.update_reward_cell_activations(new_pcn_activations, visit=False)
                observed_reward = float(rcn.reward_cell_activations.item())
                rcn.td_update(old_pcn_activations[i], observed_reward)

        #-------------------------------------------------------------------
        # 14) Collision-based Suppression and Reliability Updates
        #-------------------------------------------------------------------
        # Note: Collision will be detected in the next timestep after sense()
        if torch.any(self.collided):
            # Mechanism 1: Suppress specific trajectories
            if use_trajectory_suppression:
                self._suppress_trajectories_on_collision(
                    top_k=top_k_suppress,
                    duration=trajectory_suppression_duration
                )

            # Mechanism 2: Penalize scale reliability
            if use_scale_reliability and self.last_scale_weights is not None:
                self._update_scale_reliability_bad(
                    scale_weights=self.last_scale_weights,
                    bad_factor=reliability_bad_factor,
                    attribution=reliability_attribution,
                    min_floor=reliability_min_floor,
                    cooldown=self.reliability_good_cooldown if hasattr(self, 'reliability_good_cooldown') else None,
                    cooldown_steps=reliability_good_cooldown_steps
                )
                if debug_enabled:
                    print(f"[RELIABILITY] Collision penalty applied. Reliability: {self.scale_reliability.cpu().numpy()}")
        else:
            # No collision: naturally replenish reliability (good behavior)
            if use_scale_reliability and self.last_scale_weights is not None:
                self._update_scale_reliability_good(
                    scale_weights=self.last_scale_weights,
                    good_factor=reliability_good_factor,
                    attribution=reliability_attribution,
                    cooldown=self.reliability_good_cooldown if hasattr(self, 'reliability_good_cooldown') else None
                )

        # Decay all active suppressions
        self._decay_suppressions()

        return

    def exploit_v12(self):
        """
        Hierarchical multi-scale preplay exploitation with entropy-based scale selection.

        Core philosophy:
        - Evaluate trajectories across all spatial scales (small, medium, large)
        - Evaluate all 8 head directions for each scale
        - Use TWO-LEVEL normalization instead of flat Boltzmann distribution:
          1. Within each scale: Compute Boltzmann over directions P(d|s)
          2. Across scales: Score by mean return and entropy, compute P(s)
        - Form joint distribution: P(s,d) = P(s) × P(d|s)
        - Apply safety filtering and combine direction vectors
        - Return final movement direction and expected value

        Key innovations compared to exploit_v10:
        1. Entropy-based scale quality: Low entropy = clear signal = trust this scale
        2. Scale scoring: Q_s = alpha*M_s - gamma*H_s (reward vs uncertainty tradeoff)
        3. Temporal stability: EMA over scale weights P(s) across timesteps
        4. Hierarchical structure: Prevents mediocre trajectories from diluting good ones
        5. Better scale selection: Explicitly favors confident, high-reward scales
        6. Dual-threshold loop detection: Early reliability penalty (2 loops), late forced exploration (5 loops)

        Spatial aliasing correction mechanisms (configurable):
        - Trajectory suppression: Temporarily blocks specific (scale, direction) pairs after collisions
        - Scale reliability: Long-term per-scale trust adjustment based on outcomes
        - Loop detection: Two-stage response to excessive rotation (reliability then exploration)

        Parameters are defined at the top of the function for clarity.
        """
        #===================================================================
        # EXPLOIT V11 PARAMETERS
        #===================================================================

        # --- Random Seed for Reproducibility ---
        preplay_random_seed = None  # Set to integer (e.g., 42) for reproducible sampling, None for random

        # --- Hierarchical Preplay Configuration ---
        num_preplay_steps = 2              # 2 Number of steps per trajectory
        discount_factor = 0.7              # 0.9 Temporal discount (gamma) 95
        within_scale_beta = 500           # 2 Inverse temperature for P(d|s) within each scale 300/500
        scale_selection_beta = 1.0         # Inverse temperature for scale selection softmax (higher = more decisive)
        ema_lambda = 0.05                   # 0.1 EMA decay for scale weights (0.1 = 10% new, 90% old)

        # --- Stochastic Sampling Preplay (Biologically Plausible Alternative) ---
        use_sampling_preplay = True       # Toggle: False = exhaustive branching (default), True = stochastic sampling
        num_samples_per_direction = 6     # Number of trajectory samples per (scale, direction) if use_sampling_preplay=True
        sampling_strategy = "learned"      # "uniform" (random turns) or "learned" (W_rec-weighted turns)
        sampling_temperature = 2         # 1 Softmax temperature for "learned" strategy (higher = more random)

        # --- Safety & Loop Detection ---
        min_safe_distance = 1                        # Minimum obstacle clearance
        loop_threshold_reliability = 1               # Loops before applying reliability penalty
        loop_threshold_forced_exploration = 10        # Loops before forcing exploration
        max_steps_between_loops = 10                 # Max steps between loops to count
        forced_exploration_steps = 10                # Steps to force exploration
        cooldown_steps = 20                          # Cooldown after forced exploration

        # --- Trajectory Suppression (Spatial Aliasing Correction) ---
        trajectory_suppression_duration = 10  # 5 Steps to suppress a trajectory after collision
        top_k_suppress = 2                   # Number of top trajectories to suppress on collision

        # --- Spatial Aliasing Correction Strategy ---
        use_trajectory_suppression = False      # Mechanism 1: Per-trajectory blocking
        use_loop_forced_exploration = False     # Original rotation-based exploration
        use_scale_reliability = True           # Mechanism 2: Per-scale reliability scoring

        # --- Scale Reliability Parameters (only used if use_scale_reliability=True) ---
        reliability_bad_factor = 0.8           # Multiplicative factor for bad outcomes (e.g., 0.8 = multiply by 0.8)
        reliability_good_factor = 1.1          # Multiplicative factor for good outcomes (e.g., 1.1 = multiply by 1.1, capped at 1.0)
        reliability_attribution = 'dominant'   # 'weighted' or 'dominant'
        reliability_min_floor = 0.1            # Minimum reliability value (prevents total suppression)
        reliability_good_cooldown_steps = 4      # After a bad update, wait this many steps before rewarding that scale

        # --- Debug ---
        debug_print_interval = 100         # Print debug info every N steps

        #===================================================================

        #-------------------------------------------------------------------
        # 1) Sense and compute: update heading, place/boundary cell activations
        #-------------------------------------------------------------------
        self.sense()

        # Debug: Log suppression state periodically
        if debug_print_interval > 0 and (self.step_count % debug_print_interval) <= 10:
            if len(self.suppressed_trajectories) > 0:
                print(f"[SUPPRESS] Active suppressions: {len(self.suppressed_trajectories)}")
                for (scale_idx, direction), remaining in self.suppressed_trajectories.items():
                    print(f"  Scale {scale_idx}, {direction*45:3d}° -> {remaining} steps remaining")

        self.compute_pcn_activations()
        self.update_hmaps(update_loc=True, update_pcn=True, update_scale_priority=True)
        self.check_goal_reached()

        if self.robot_mode in {RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO}:
            self._update_distance_tracking()

        # Save old PCN activations for each scale (for TD learning)
        old_pcn_activations = [pcn.place_cell_activations.clone() for pcn in self.pcns]

        # Exploit can only begin with at least tau_w steps
        if self.step_count <= self.tau_w:
            return

        #-------------------------------------------------------------------
        # 1b) Initialize scale reliability tracking on first call
        #-------------------------------------------------------------------
        if use_scale_reliability and self.scale_reliability is None:
            num_scales = len(self.scales)
            self.scale_reliability = torch.ones(num_scales, dtype=self.dtype, device=self.device)
            self.loop_scale_contributions = torch.zeros(num_scales, dtype=self.dtype, device=self.device)
            self.reliability_good_cooldown = torch.zeros(num_scales, dtype=torch.long, device=self.device)
            print(f"[EXPLOIT_V11] Initialized scale reliability tracking for {num_scales} scales")

        # Decay cooldown timers each step so recently penalized scales cannot be rewarded immediately
        if use_scale_reliability and hasattr(self, 'reliability_good_cooldown'):
            self.reliability_good_cooldown = torch.maximum(
                self.reliability_good_cooldown - 1,
                torch.zeros_like(self.reliability_good_cooldown)
            )

        #-------------------------------------------------------------------
        # 2) Forced Exploration Check
        #-------------------------------------------------------------------
        if self.force_explore_count > 0:
            self.force_explore_count -= 1
            if self.force_explore_count == 0:
                print("[EXPLOIT_V11] Forced exploration complete. Resuming hierarchical navigation...")

            self.explore()
            return

        #-------------------------------------------------------------------
        # 3) Debug flag (used throughout exploit_v11)
        #-------------------------------------------------------------------
        debug_enabled = (debug_print_interval > 0 and self.step_count % debug_print_interval == 0)

        #-------------------------------------------------------------------
        # 4) Loop Detection - Detect excessive rotation and force exploration
        #-------------------------------------------------------------------
        if not hasattr(self, 'rotation_accumulator'):
            self.rotation_accumulator = 0.0
            self.rotation_loop_count = 0
            self.steps_since_last_loop = 0

        if not hasattr(self, 'last_heading_deg') or self.last_heading_deg is None:
            self.last_heading_deg = self.current_heading_deg

        heading_diff = self.current_heading_deg - self.last_heading_deg
        heading_diff = ((heading_diff + 180) % 360) - 180  # Normalize to [-180, 180]
        self.rotation_accumulator += abs(heading_diff)
        self.last_heading_deg = self.current_heading_deg

        # Track scale contributions to rotation (for reliability penalties)
        if use_scale_reliability and self.last_scale_weights is not None:
            self.loop_scale_contributions += self.last_scale_weights * (abs(heading_diff) / 360.0)

        if self.rotation_accumulator >= 360.0:
            self.rotation_loop_count += 1
            self.rotation_accumulator -= 360.0
            if self.steps_since_last_loop > max_steps_between_loops:
                self.rotation_loop_count = 1
            self.steps_since_last_loop = 0

            # Check for reliability penalty threshold (earlier trigger)
            if use_scale_reliability and self.rotation_loop_count >= loop_threshold_reliability:
                if torch.sum(self.loop_scale_contributions) > 0:
                    for scale_idx in range(len(self.scales)):
                        contribution = self.loop_scale_contributions[scale_idx]
                        # Apply weighted multiplicative decay based on contribution
                        effective_factor = 1.0 - contribution * (1.0 - reliability_bad_factor)
                        self.scale_reliability[scale_idx] = torch.clamp(
                            self.scale_reliability[scale_idx] * effective_factor,
                            min=reliability_min_floor,
                            max=1.0
                        )
                        # Start cooldown for any scale that was penalized this step
                        if contribution > 0 and reliability_good_cooldown_steps > 0:
                            self.reliability_good_cooldown[scale_idx] = reliability_good_cooldown_steps
                    if debug_enabled:
                        print(f"[RELIABILITY] Loop penalty applied after {self.rotation_loop_count} loops")
                        print(f"[RELIABILITY] Loop contributions: {self.loop_scale_contributions.cpu().numpy()}")
                        print(f"[RELIABILITY] Updated reliability: {self.scale_reliability.cpu().numpy()}")
                    # Reset loop contributions after penalty
                    self.loop_scale_contributions.fill_(0.0)

            # Check for forced exploration threshold (later trigger)
            if self.rotation_loop_count >= loop_threshold_forced_exploration:
                self.rotation_loop_count = 0
                self.rotation_accumulator = 0.0
                self.steps_since_last_loop = 0
                print(f"[EXPLOIT_V11] Detected {loop_threshold_forced_exploration} loops within {max_steps_between_loops} steps.")

                # Start forced exploration (if enabled)
                if use_loop_forced_exploration:
                    print(f"[EXPLOIT_V11] Forcing exploration for {forced_exploration_steps} steps.")
                    self.force_explore_count = forced_exploration_steps
                    self.explore()
                    return
                else:
                    print(f"[EXPLOIT_V11] Forced exploration disabled. Resetting loop counter and continuing with reliability penalties.")
        else:
            self.steps_since_last_loop += 1
            if self.steps_since_last_loop > max_steps_between_loops:
                self.rotation_loop_count = 0

        #-------------------------------------------------------------------
        # 5) Prepare distance-per-direction array for safety filtering
        #-------------------------------------------------------------------
        boundaries_rolled = torch.roll(self.boundaries, shifts=len(self.boundaries) // 2)
        num_points_per_hd = len(boundaries_rolled) // self.n_hd

        distances_per_hd = torch.tensor([
            torch.min(boundaries_rolled[i * num_points_per_hd: (i + 1) * num_points_per_hd])
            for i in range(self.n_hd)
        ], device=self.device, dtype=self.dtype)

        #-------------------------------------------------------------------
        # 6) Build scales_data for hierarchical preplay
        #-------------------------------------------------------------------
        scales_data = [
            (scale_def['name'], pcn, rcn)
            for scale_def, pcn, rcn in zip(self.scales, self.pcns, self.rcns)
        ]

        # Initialize EMA state for scale weights if needed
        if not hasattr(self, 'prev_scale_weights_v11'):
            self.prev_scale_weights_v11 = None

        #-------------------------------------------------------------------
        # 6b) Set random seed for reproducibility (if specified)
        #-------------------------------------------------------------------
        if preplay_random_seed is not None:
            np.random.seed(preplay_random_seed)
            torch.manual_seed(preplay_random_seed)

        #-------------------------------------------------------------------
        # 7) Call hierarchical preplay (exhaustive or sampling mode)
        #-------------------------------------------------------------------
        if use_sampling_preplay:
            # Stochastic sampling mode (biologically plausible)
            (final_direction_deg, expected_value, combined_vector,
             discounted_returns, direction_vectors, joint_probs, trajectory_metadata, scale_weights, sampling_variances) = self.pcns[0].hierarchical_multiscale_preplay_sampling(
                scales_data=scales_data,
                num_steps=num_preplay_steps,
                discount_factor=discount_factor,
                within_scale_beta=within_scale_beta,
                scale_selection_beta=scale_selection_beta,
                ema_lambda=ema_lambda,
                prev_scale_weights=self.prev_scale_weights_v11,
                scale_reliability=self.scale_reliability if use_scale_reliability else None,
                num_samples=num_samples_per_direction,
                sampling_strategy=sampling_strategy,
                sampling_temperature=sampling_temperature,
                debug=debug_enabled
            )

            # Store sampling variances for diagnostics (optional)
            if not hasattr(self, 'preplay_sampling_variances'):
                self.preplay_sampling_variances = []
            self.preplay_sampling_variances.append(sampling_variances.cpu().numpy())

        else:
            # Exhaustive branching mode (original, default)
            (final_direction_deg, expected_value, combined_vector,
             discounted_returns, direction_vectors, joint_probs, trajectory_metadata, scale_weights) = self.pcns[0].hierarchical_multiscale_preplay(
                scales_data=scales_data,
                num_steps=num_preplay_steps,
                discount_factor=discount_factor,
                within_scale_beta=within_scale_beta,
                scale_selection_beta=scale_selection_beta,
                ema_lambda=ema_lambda,
                prev_scale_weights=self.prev_scale_weights_v11,
                scale_reliability=self.scale_reliability if use_scale_reliability else None,
                debug=debug_enabled
            )

        # Store scale weights for next timestep's EMA
        self.prev_scale_weights_v11 = scale_weights

        #-------------------------------------------------------------------
        # 8) Apply Suppression Filtering
        #-------------------------------------------------------------------
        suppressed_mask = self._get_suppression_mask(trajectory_metadata)
        active_traj_mask = ~suppressed_mask

        if not torch.any(active_traj_mask):
            # All trajectories suppressed -> force exploration
            print("[EXPLOIT_V11] All trajectories suppressed. Forcing exploration.")
            self.explore()
            return

        # Filter out suppressed trajectories
        if torch.any(suppressed_mask):
            # Some trajectories are suppressed, filter them out
            joint_probs = joint_probs[active_traj_mask]
            direction_vectors = direction_vectors[active_traj_mask]
            discounted_returns = discounted_returns[active_traj_mask]
            trajectory_metadata = [trajectory_metadata[i] for i, active in enumerate(active_traj_mask) if active]

            # Renormalize joint probabilities
            joint_probs = joint_probs / torch.clamp(torch.sum(joint_probs), min=1e-9)

            if debug_enabled:
                suppressed_count = torch.sum(suppressed_mask).item()
                print(f"[EXPLOIT_V11] Filtered {suppressed_count} suppressed trajectories, {len(trajectory_metadata)} remain")

        #-------------------------------------------------------------------
        # 9) Apply Safety Filtering
        #-------------------------------------------------------------------
        # Build safety mask: check if direction has sufficient clearance
        safe_traj_mask = torch.tensor(
            [distances_per_hd[traj_meta['direction']] >= min_safe_distance
             for traj_meta in trajectory_metadata],
            dtype=torch.bool,
            device=self.device,
        )

        if not torch.any(safe_traj_mask):
            # No safe directions -> explore instead of taking an unsafe action
            print("[EXPLOIT_V11] No safe trajectories available. Forcing exploration.")
            self.explore()
            return

        # Filter to safe trajectories and renormalize
        safe_probs = joint_probs[safe_traj_mask]
        safe_probs = safe_probs / torch.clamp(torch.sum(safe_probs), min=1e-9)

        safe_vectors = direction_vectors[safe_traj_mask]
        safe_returns = discounted_returns[safe_traj_mask]
        safe_metadata = [trajectory_metadata[i] for i, safe in enumerate(safe_traj_mask) if safe]

        # Recompute combined_vector and expected_value from safe trajectories only
        combined_vector = torch.sum(safe_probs.unsqueeze(1) * safe_vectors, dim=0)
        expected_value = torch.sum(safe_probs * safe_returns)

        if debug_enabled:
            num_safe = len(safe_metadata)
            unsafe_count = len(trajectory_metadata) - num_safe
            print(f"[EXPLOIT_V11] Safety filter: {num_safe} safe, {unsafe_count} unsafe")

        #-------------------------------------------------------------------
        # Opposing Vectors Check (Cross-Scale)
        #-------------------------------------------------------------------
        # Check if top-2 trajectories by return have opposing direction vectors
        # This operates across ALL scales on the safe trajectories

        opposition_threshold = -0.75  # Cosine similarity threshold for opposition

        if len(safe_returns) >= 2:
            # Find top 2 trajectories by discounted return (cross-scale)
            idx1 = torch.argmax(safe_returns).item()

            # Find second best (mask out idx1)
            safe_returns_masked = safe_returns.clone()
            safe_returns_masked[idx1] = -float('inf')
            idx2 = torch.argmax(safe_returns_masked).item()

            # Get their direction vectors
            v1 = safe_vectors[idx1]
            v2 = safe_vectors[idx2]

            # Compute cosine similarity
            norm1 = torch.norm(v1)
            norm2 = torch.norm(v2)

            if norm1 > 1e-9 and norm2 > 1e-9:
                cos_sim = torch.dot(v1, v2) / (norm1 * norm2)

                # Check if vectors are strongly opposing
                if cos_sim < opposition_threshold:
                    # Opposition detected - always use best trajectory
                    combined_vector = v1
                    expected_value = safe_returns[idx1]

                    if debug_enabled:
                        meta1 = safe_metadata[idx1]
                        meta2 = safe_metadata[idx2]
                        r1 = safe_returns[idx1].item()
                        r2 = safe_returns[idx2].item()
                        print(f"[EXPLOIT_V11] Opposition detected: cos_sim={cos_sim.item():.3f}")
                        print(f"  Top1: {meta1['scale_name'][0]}-{meta1['direction']*45:3d}° R={r1:.3f}")
                        print(f"  Top2: {meta2['scale_name'][0]}-{meta2['direction']*45:3d}° R={r2:.3f}")
                        print(f"  Resolution: Using best trajectory")

        # Fallback: if combined vector near zero, use max-return safe trajectory
        combined_magnitude = torch.norm(combined_vector)
        epsilon = 1e-6
        if combined_magnitude < epsilon:
            max_idx = torch.argmax(safe_returns)
            combined_vector = safe_vectors[max_idx]
            expected_value = safe_returns[max_idx]
            if debug_enabled:
                print(f"[EXPLOIT_V11] Fallback: combined vector near zero, using max-return trajectory")

        #-------------------------------------------------------------------
        # 10) Compute Final Angle
        #-------------------------------------------------------------------
        final_direction_rad = torch.atan2(combined_vector[1], combined_vector[0])
        final_direction_deg = float((final_direction_rad * (180.0 / np.pi)).item())

        if final_direction_deg < 0:
            final_direction_deg += 360.0

        self.action_heading_deg = final_direction_deg

        #-------------------------------------------------------------------
        # 11) Debug Output
        #-------------------------------------------------------------------
        if debug_enabled:
            # Compute confidence (max probability among safe trajectories)
            confidence = torch.max(safe_probs).item()

            # Compute scale contributions (sum of probabilities per scale)
            scale_contributions = []
            for scale_idx in range(len(scales_data)):
                scale_mass = sum(safe_probs[i].item() for i, meta in enumerate(safe_metadata)
                               if meta['scale_idx'] == scale_idx)
                scale_contributions.append(scale_mass)

            scale_str = ' '.join([f"{scales_data[i][0][0]}:{c:.2f}"
                                 for i, c in enumerate(scale_contributions)])

            # Add reliability info to debug output
            reliability_str = ""
            if use_scale_reliability and self.scale_reliability is not None:
                reliability_vals = ' '.join([f"{scales_data[i][0][0]}:{self.scale_reliability[i].item():.2f}"
                                            for i in range(len(scales_data))])
                reliability_str = f" Reliability:[{reliability_vals}]"

            print(f"[EXPLOIT_V11 #{self.step_count}] θ={final_direction_deg:.1f}° "
                  f"V={expected_value.item():.3f} Conf={confidence:.2f} Scales:[{scale_str}]{reliability_str}")

        #-------------------------------------------------------------------
        # 11b) Store decision for credit assignment (before movement)
        #-------------------------------------------------------------------
        # CRITICAL: Store state before movement so we can attribute outcomes to decisions
        self.last_trajectory_probs = safe_probs.clone()
        self.last_trajectory_metadata = safe_metadata.copy()
        if use_scale_reliability:
            self.last_scale_weights = scale_weights.clone()

        #-------------------------------------------------------------------
        # 12) Execute Movement
        #-------------------------------------------------------------------
        self._execute_movement(self.action_heading_deg)

        #-------------------------------------------------------------------
        # 13) TD Learning Update for all scales
        #-------------------------------------------------------------------
        if self.td_learning:
            for i in range(len(self.pcns)):
                pcn, rcn = self.pcns[i], self.rcns[i]
                new_pcn_activations = pcn.place_cell_activations
                rcn.update_reward_cell_activations(new_pcn_activations, visit=False)
                observed_reward = float(rcn.reward_cell_activations.item())
                rcn.td_update(old_pcn_activations[i], observed_reward)

        #-------------------------------------------------------------------
        # 14) Collision-based Suppression and Reliability Updates
        #-------------------------------------------------------------------
        # Note: Collision will be detected in the next timestep after sense()
        if torch.any(self.collided):
            # Mechanism 1: Suppress specific trajectories
            if use_trajectory_suppression:
                self._suppress_trajectories_on_collision(
                    top_k=top_k_suppress,
                    duration=trajectory_suppression_duration
                )

            # Mechanism 2: Penalize scale reliability
            if use_scale_reliability and self.last_scale_weights is not None:
                self._update_scale_reliability_bad(
                    scale_weights=self.last_scale_weights,
                    bad_factor=reliability_bad_factor,
                    attribution=reliability_attribution,
                    min_floor=reliability_min_floor,
                    cooldown=self.reliability_good_cooldown if hasattr(self, 'reliability_good_cooldown') else None,
                    cooldown_steps=reliability_good_cooldown_steps
                )
                if debug_enabled:
                    print(f"[RELIABILITY] Collision penalty applied. Reliability: {self.scale_reliability.cpu().numpy()}")
        else:
            # No collision: naturally replenish reliability (good behavior)
            if use_scale_reliability and self.last_scale_weights is not None:
                self._update_scale_reliability_good(
                    scale_weights=self.last_scale_weights,
                    good_factor=reliability_good_factor,
                    attribution=reliability_attribution,
                    cooldown=self.reliability_good_cooldown if hasattr(self, 'reliability_good_cooldown') else None
                )

        # Decay all active suppressions
        self._decay_suppressions()

        return

    def _get_suppression_mask(self, trajectory_metadata):
        """Build boolean mask for currently suppressed trajectories.

        Args:
            trajectory_metadata: List of dicts with 'scale_idx' and 'direction' keys

        Returns:
            torch.Tensor: Boolean mask where True = trajectory is suppressed
        """
        mask = torch.zeros(len(trajectory_metadata), dtype=torch.bool, device=self.device)
        for i, traj in enumerate(trajectory_metadata):
            key = (traj['scale_idx'], traj['direction'])
            if key in self.suppressed_trajectories and self.suppressed_trajectories[key] > 0:
                mask[i] = True
        return mask

    def _suppress_trajectories_on_collision(self, top_k=3, duration=8):
        """Suppress top-K trajectories by probability when collision is detected.

        Uses the stored last_trajectory_probs and last_trajectory_metadata to identify
        which trajectories contributed most to the collision decision and suppresses them
        for a fixed duration.

        Args:
            top_k: Number of top trajectories to suppress (default: 3)
            duration: Number of steps to suppress trajectories (default: 8)
        """
        if self.last_trajectory_probs is None or self.last_trajectory_metadata is None:
            return

        # Get top-K trajectories by probability
        k = min(top_k, len(self.last_trajectory_probs))
        if k == 0:
            return

        top_indices = torch.topk(self.last_trajectory_probs, k).indices

        # Suppress each top trajectory
        for idx in top_indices:
            traj = self.last_trajectory_metadata[idx.item()]
            key = (traj['scale_idx'], traj['direction'])
            self.suppressed_trajectories[key] = duration

            # Debug logging
            scale_name = traj['scale_name']
            direction_deg = traj['direction'] * 45
            prob = self.last_trajectory_probs[idx].item()
            print(f"[SUPPRESS] {scale_name}-{direction_deg:3d}° (P={prob:.3f}) for {duration} steps")

    def _decay_suppressions(self):
        """Decrement all suppression counters and remove expired suppressions.

        Called at the end of each exploit step to gradually restore suppressed trajectories.
        """
        keys_to_remove = []
        for key in self.suppressed_trajectories:
            self.suppressed_trajectories[key] -= 1
            if self.suppressed_trajectories[key] <= 0:
                keys_to_remove.append(key)

        # Remove expired suppressions
        for key in keys_to_remove:
            scale_idx, direction = key
            direction_deg = direction * 45
            print(f"[SUPPRESS] Restored scale {scale_idx}, direction {direction_deg:3d}°")
            del self.suppressed_trajectories[key]

    def _update_scale_reliability_bad(self, scale_weights, bad_factor, attribution='weighted', min_floor=0.1,
                                      cooldown=None, cooldown_steps=0):
        """Decrease reliability for scales that contributed to bad outcomes using multiplicative decay.

        Args:
            scale_weights: Current scale weights [num_scales] from last decision
            bad_factor: Multiplicative decay factor (e.g., 0.8 means multiply by 0.8)
            attribution: 'weighted' (proportional) or 'dominant' (argmax only)
            min_floor: Minimum reliability value to prevent total suppression
        """
        if self.scale_reliability is None:
            return

        if attribution == 'weighted':
            # Apply weighted multiplicative decay: blend between no decay (1.0) and full decay (bad_factor)
            # based on contribution
            for scale_idx in range(len(self.scale_reliability)):
                contribution = scale_weights[scale_idx].item()
                # Effective factor: interpolate between 1.0 (no penalty) and bad_factor (full penalty)
                effective_factor = 1.0 - contribution * (1.0 - bad_factor)
                self.scale_reliability[scale_idx] = torch.clamp(
                    self.scale_reliability[scale_idx] * effective_factor,
                    min=min_floor,
                    max=1.0
                )
                if cooldown is not None and contribution > 0 and cooldown_steps > 0:
                    cooldown[scale_idx] = cooldown_steps
        elif attribution == 'dominant':
            # Penalize only the dominant scale with full multiplicative decay
            dominant_idx = torch.argmax(scale_weights).item()
            self.scale_reliability[dominant_idx] = torch.clamp(
                self.scale_reliability[dominant_idx] * bad_factor,
                min=min_floor,
                max=1.0
            )
            if cooldown is not None and cooldown_steps > 0:
                cooldown[dominant_idx] = cooldown_steps

    def _update_scale_reliability_good(self, scale_weights, good_factor, attribution='weighted', cooldown=None):
        """Increase reliability for scales that contributed to good outcomes using multiplicative growth.

        Args:
            scale_weights: Current scale weights [num_scales] from last decision
            good_factor: Multiplicative growth factor (e.g., 1.1 means multiply by 1.1)
            attribution: 'weighted' (proportional) or 'dominant' (argmax only)
        """
        if self.scale_reliability is None:
            return

        if attribution == 'weighted':
            # Apply weighted multiplicative growth: blend between no growth (1.0) and full growth (good_factor)
            # based on contribution
            for scale_idx in range(len(self.scale_reliability)):
                # Skip if this scale is still in cooldown from a recent penalty
                if cooldown is not None and cooldown[scale_idx] > 0:
                    continue
                contribution = scale_weights[scale_idx].item()
                # Effective factor: interpolate between 1.0 (no reward) and good_factor (full reward)
                effective_factor = 1.0 + contribution * (good_factor - 1.0)
                # Apply multiplicative growth with cap at 1.0
                self.scale_reliability[scale_idx] = min(
                    self.scale_reliability[scale_idx] * effective_factor,
                    1.0
                )
        elif attribution == 'dominant':
            # Reward only the dominant scale with full multiplicative growth
            dominant_idx = torch.argmax(scale_weights).item()
            if cooldown is not None and cooldown[dominant_idx] > 0:
                return
            # Apply multiplicative growth with cap at 1.0
            self.scale_reliability[dominant_idx] = min(
                self.scale_reliability[dominant_idx] * good_factor,
                1.0
            )


    ########################################### SENSE ###########################################
    def sense(self):
        """
        Uses sensors to update range-image, heading, boundary data, collision flags, etc.
        """
        # Advance simulation one timestep
        self.step(self.timestep)

        # Get the latest boundary data from range finder
        boundaries = self.range_finder.getRangeImage()

        # Update global heading (0–360)
        self.current_heading_deg = int(
            self.get_bearing_in_degrees(self.compass.getValues())
        )

        # Shift boundary data based on global heading
        self.boundaries = torch.roll(
            torch.tensor(boundaries, dtype=self.dtype, device=self.device),
            2 * self.current_heading_deg,
        )

        # Convert heading to radians for HD-layer input
        current_heading_rad = np.deg2rad(self.current_heading_deg)
        v_in = torch.tensor(
            [np.cos(current_heading_rad), np.sin(current_heading_rad)],
            dtype=self.dtype,
            device=self.device,
        )

        # Update head direction layer activations
        self.hd_activations = self.head_direction_layer.get_hd_activation(v_in=v_in)

        # Check for collisions via bumpers
        self.collided[0] = int(self.left_bumper.getValue())
        self.collided[1] = int(self.right_bumper.getValue())

    def get_bearing_in_degrees(self, north: List[float]) -> float:
        """
        Converts a 'north' vector (from compass) to a global heading in degrees [0, 360).
        The simulator's 'north' often aligns with the negative Y-axis, so we do a shift.
        """
        # Angle from the x-axis
        rad = np.arctan2(north[1], north[0])

        # Convert from radians to degrees, shift by -90 deg to align with "north"
        bearing = (rad - 1.5708) / np.pi * 180.0

        # Wrap negative angles into [0, 360)
        if bearing < 0:
            bearing += 360.0

        return bearing

    ########################################### COMPUTE ###########################################
    def compute_pcn_activations(self):
        """
        Uses current boundary- and HD-activations to update place-cell activations
        and store relevant data for analysis/debugging.
        """
        # Get robot position for grid cell computation
        curr_pos = self.robot.getField("translation").getSFVec3f()
        position = [curr_pos[0], curr_pos[2]]  # [x, z]

        # Store grid cell activations
        self.grid_activations_list = []

        # Compute grid cell activations for each scale
        for gcn in self.gcns:
            if gcn is not None:
                # Get grid cell activations for current position
                grid_activations = gcn.get_grid_cell_activations(position)
                self.grid_activations_list.append(grid_activations)
            else:
                # If no grid cells for this scale, add None as placeholder
                self.grid_activations_list.append(None)

        # For convenience, store them in a list
        self.pcn_activations_list = []

        # For each scale's PCN, call get_place_cell_activations
        for i, pcn in enumerate(self.pcns):
            grid_input = self.grid_activations_list[i]

            pcn.get_place_cell_activations(
                distances=self.boundaries,
                grid_activations=grid_input,
                hd_activations=self.hd_activations,
                collided=torch.any(self.collided),
            )
            if self.plot_bvc:
                pcn.bvc_layer.plot_activation(
                    self.pcn.bvc_layer.plot_activation(self.boundaries.cpu())
                )
            # Append activations to pcn_activations_list
            act = pcn.place_cell_activations.clone().detach()
            self.pcn_activations_list.append(pcn.place_cell_activations)

        # Advance simulation one timestep
        self.step(self.timestep)

    ########################################### CHECK GOAL REACHED ###########################################
    def check_goal_reached(self):
        """
        Check if the robot has reached its goal or if time has expired.
        If reached and in the correct mode, call auto_pilot() and save logs.
        """
        curr_pos = self.robot.getField("translation").getSFVec3f()
        time_limit = 120 # minutes

        if self.robot_mode in (RobotMode.LEARN_OJAS, RobotMode.LEARN_HEBB, RobotMode.PLOTTING, RobotMode.PLOTTING_AUTO) \
                and self.getTime() >= 60 * self.run_time_minutes:
            self.stop()
            is_plotting_mode = self.robot_mode in (RobotMode.PLOTTING, RobotMode.PLOTTING_AUTO)
            self.save(include_pcn=not is_plotting_mode,
                    include_rcn=not is_plotting_mode,
                    include_gcn=not is_plotting_mode,
                    include_hmaps=True)
            self.done = True
            # Only pause if not in AUTO mode, or if this is the last trial
            if (self.robot_mode != RobotMode.PLOTTING_AUTO or
                self.current_auto_trial == self.num_auto_trials):
                self.simulationSetMode(self.SIMULATION_MODE_PAUSE)
            return

        elif self.robot_mode == RobotMode.DMTP and torch.allclose(
            torch.tensor(self.goal_location, dtype=self.dtype, device=self.device),
            torch.tensor([curr_pos[0], curr_pos[2]], dtype=self.dtype, device=self.device),
            atol=self.goal_r["explore"]
        ):
            self.stop()
            for pcn, rcn in zip(self.pcns, self.rcns):
                rcn.update_reward_cell_activations(pcn.place_cell_activations, visit=True)
                rcn.replay(pcn=pcn)
            self.save(include_pcn=True, include_rcn=True, include_gcn=True)
            self.done = True
            self.simulationSetMode(self.SIMULATION_MODE_PAUSE)
            return
        
        elif self.robot_mode == RobotMode.EXPLOIT:
            # Check if either goal reached or time expired
            goal_reached = torch.allclose(
                torch.tensor(self.goal_location, dtype=self.dtype, device=self.device),
                torch.tensor([curr_pos[0], curr_pos[2]], dtype=self.dtype, device=self.device),
                atol=self.goal_r["exploit"]
            )
            time_expired = self.getTime() >= 30 * time_limit
            
            if goal_reached or time_expired:
                if self.stats_collector:
                    # Update and save stats once
                    self.stats_collector.update_stat("trial_id", self.trial_id)
                    self.stats_collector.update_stat("start_location", self.start_loc)
                    self.stats_collector.update_stat("goal_location", self.goal_location)
                    self.stats_collector.update_stat("total_distance_traveled", round(self.compute_path_length(), 2))
                    self.stats_collector.update_stat("total_time_secs", round(self.getTime(), 2))
                    self.stats_collector.update_stat("success", self.getTime() <= time_limit * 60)
                    self.stats_collector.save_stats(self.trial_id)
                    
                    # Print stats
                    print(f"Trial {self.trial_id} completed.")
                    print(f"Start location: {self.start_loc}")
                    print(f"Goal location: {self.goal_location}")
                    print(f"Total distance traveled: {round(self.compute_path_length(), 2)} meters.")
                    print(f"Total time taken: {round(self.getTime(), 2)} seconds.")
                    print(f"Success: {self.getTime() <= time_limit * 60}")
                    
                    self.stop()
                    self.save(save_trajectory=True)
                    self.done = True
                    return
                else:
                    self.stop()
                    for pcn, rcn in zip(self.pcns, self.rcns):
                        rcn.update_reward_cell_activations(pcn.place_cell_activations, visit=True)
                        rcn.replay(pcn=pcn)
                    self.save(
                        include_pcn=True if self.td_learning else False,
                        include_rcn=True if self.td_learning else False,
                        include_gcn=True if self.td_learning else False,
                    )
                    self.done = True
                    self.simulationSetMode(self.SIMULATION_MODE_PAUSE)
                    return

        elif self.robot_mode in {RobotMode.LEARN_LOCATIONS_COVERAGE, RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO}:
            # Calculate trial elapsed time relative to trial start
            trial_elapsed_time = self.getTime() - self.trial_start_time
            current_position = torch.tensor([curr_pos[0], curr_pos[2]], dtype=self.dtype, device=self.device)

            # Check all goals for learning
            for goal in self.goals:
                goal_position = torch.tensor(goal["location"], dtype=self.dtype, device=self.device)
                distance = torch.norm(current_position - goal_position)

                if distance <= goal["radius"]:
                    # Track first visit (for backward compatibility)
                    if not goal["visited"]:
                        print(f"[LEARN_LOCATIONS_COVERAGE] First visit to {goal['name']} goal at {goal['location']}")
                        goal["visited"] = True

                    # Increment visit count when entering goal (not already in it)
                    if not self.goal_currently_in[goal["name"]]:
                        self.goal_visit_counts[goal["name"]] += 1
                        self.goal_currently_in[goal["name"]] = True
                        print(f"[LEARN_LOCATIONS_COVERAGE] {goal['name']} visit #{self.goal_visit_counts[goal['name']]}")

                    self._handle_goal_learning(goal)
                else:
                    # Mark that robot has left this goal zone
                    if self.goal_currently_in[goal["name"]]:
                        self.goal_currently_in[goal["name"]] = False

            # Check termination conditions: (time limit OR coverage reached) AND learning complete
            minimum_time_reached = trial_elapsed_time >= 60 * self.run_time_minutes
            coverage_reached = self._check_coverage_complete()
            learning_complete = self._check_multi_goal_learning_complete()

            if (minimum_time_reached or coverage_reached) and learning_complete:
                reason = "Coverage target reached" if coverage_reached else "Time limit reached"
                print(f"[LEARN_LOCATIONS_COVERAGE] {reason} and learning complete! "
                      f"Coverage: {self.current_coverage_percentage*100:.1f}%, "
                      f"Time: {trial_elapsed_time:.1f}s")
                self.stop()

                # Create reward maps for each goal
                self._create_multi_goal_reward_maps()
                self._save_multi_goal_data()

                # Save trial completion time for AUTO mode
                if self.robot_mode == RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO:
                    self._save_trial_completion_time(trial_elapsed_time)

                self.save(include_pcn=True, include_rcn=True, include_gcn=True, include_hmaps=True)
                self.done = True

                # Only pause if not in AUTO mode, or if this is the last trial
                if (self.robot_mode != RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO or
                    self.current_auto_trial == self.num_auto_trials):
                    self.simulationSetMode(self.SIMULATION_MODE_PAUSE)
            elif coverage_reached and not learning_complete:
                print(f"[LEARN_LOCATIONS_COVERAGE] Coverage target reached ({self.current_coverage_percentage*100:.1f}%) "
                      f"but learning incomplete, continuing...")
            elif minimum_time_reached and not learning_complete:
                print(f"[LEARN_LOCATIONS_COVERAGE] Time limit reached but learning incomplete, continuing...")

        elif self.robot_mode == RobotMode.PLOTTING_COVERAGE_AUTO:
            # Coverage-based stopping for plotting mode (no learning, just exploration until coverage target)
            trial_elapsed_time = self.getTime() - self.trial_start_time

            # Check termination conditions: coverage reached OR time limit as fallback
            coverage_reached = self._check_coverage_complete()
            minimum_time_reached = trial_elapsed_time >= 60 * self.run_time_minutes

            if coverage_reached or minimum_time_reached:
                reason = "Coverage target reached" if coverage_reached else "Fallback time limit reached"
                print(f"[PLOTTING_COVERAGE_AUTO] {reason}! "
                      f"Coverage: {self.current_coverage_percentage*100:.1f}%, "
                      f"Time: {trial_elapsed_time:.1f}s")
                self.stop()

                # Save only hmaps (no network saving in plotting mode)
                self.save(include_pcn=False, include_rcn=False, include_gcn=False, include_hmaps=True)
                self.done = True

                # Only pause if this is the last trial
                if self.current_auto_trial == self.num_auto_trials:
                    self.simulationSetMode(self.SIMULATION_MODE_PAUSE)
                return

        elif self.robot_mode in {RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO}:
            # Calculate trial elapsed time relative to trial start
            trial_elapsed_time = self.getTime() - self.trial_start_time
            current_position = torch.tensor([curr_pos[0], curr_pos[2]], dtype=self.dtype, device=self.device)

            # Check only active goal for exploitation
            active_goals = [g for g in self.goals if g.get("active", False)]
            for goal in active_goals:
                goal_position = torch.tensor(goal["location"], dtype=self.dtype, device=self.device)
                distance = torch.norm(current_position - goal_position)

                if distance <= goal["radius"]:
                    self._handle_random_goal_exploitation(goal)
                    return

            # Check distance-based termination condition
            if (hasattr(self, 'optimal_path_distance') and self.optimal_path_distance and
                hasattr(self, 'path_failure_ratio') and self.path_failure_ratio):
                path_ratio = self.total_distance_traveled / self.optimal_path_distance

                if path_ratio >= self.path_failure_ratio:
                    print(f"[EXPLOIT_RANDOM] Path failure ratio reached: {path_ratio:.2f} "
                          f"(traveled: {self.total_distance_traveled:.1f}m, optimal: {self.optimal_path_distance:.1f}m)")
                    self._handle_random_exploitation_timeout()
                    return

            # Check time limit as fallback
            if self.step_count > 10 and trial_elapsed_time >= 60 * self.run_time_minutes:
                print(f"[EXPLOIT_RANDOM] Fallback time limit reached: {trial_elapsed_time:.1f}s / {60 * self.run_time_minutes:.1f}s")
                self._handle_random_exploitation_timeout()
                return

    ##########################################################################
    #                           GOAL HANDLING METHODS                        #
    ##########################################################################

    def _handle_goal_learning(self, goal):
        """Handle goal visits during learning mode - keep best place cell by connection strength"""
        for scale_idx, pcn in enumerate(self.pcns):
            # Find most active place cell for this scale
            most_active_idx = torch.argmax(pcn.place_cell_activations).item()
            activation_value = pcn.place_cell_activations[most_active_idx].item()

            # Only consider if there's meaningful activation
            if activation_value > 0.01:
                stored_idx = self.goal_place_cell_associations[goal["name"]][scale_idx]

                # Case 1: First association (no stored place cell yet)
                if stored_idx is None:
                    self.goal_place_cell_associations[goal["name"]][scale_idx] = most_active_idx
                    self.goal_association_step[goal["name"]][scale_idx] = self.step_count
                    self.goal_place_cell_activations[goal["name"]][scale_idx] = activation_value
                    print(f"[LEARN_LOCATIONS] {goal['name']} scale {scale_idx}: "
                          f"First PC association -> PC {most_active_idx} (activation: {activation_value:.3f})")

                # Case 2: Same place cell as before - keep it
                elif stored_idx == most_active_idx:
                    # No need to update or compare
                    pass

                # Case 3: Different place cell - hybrid comparison (activation-primary, connection-secondary)
                else:
                    stored_activation = self.goal_place_cell_activations[goal["name"]][scale_idx]

                    # Debug: Print that we're entering comparison
                    if not hasattr(self, '_debug_comparison_started'):
                        self._debug_comparison_started = True
                        print(f"\n[DEBUG] Starting hybrid place cell comparison for {goal['name']} scale {scale_idx}")
                        print(f"[DEBUG] Stored PC {stored_idx} (act: {stored_activation:.3f}) vs Active PC {most_active_idx} (act: {activation_value:.3f})\n")

                    # Step 1: Compare activations first
                    activation_ratio = activation_value / (stored_activation + 1e-6)

                    # If new activation is significantly better (>20% higher)
                    if activation_ratio > (1.0 + self.ACTIVATION_SIMILARITY_THRESHOLD):
                        self.goal_place_cell_associations[goal["name"]][scale_idx] = most_active_idx
                        self.goal_association_step[goal["name"]][scale_idx] = self.step_count
                        self.goal_place_cell_activations[goal["name"]][scale_idx] = activation_value
                        print(f"[LEARN_LOCATIONS] {goal['name']} scale {scale_idx}: "
                              f"PC {stored_idx} -> PC {most_active_idx} "
                              f"(activation: {stored_activation:.3f} -> {activation_value:.3f}, +{(activation_ratio-1)*100:.1f}%)")

                    # If old activation is significantly better (>20% higher)
                    elif activation_ratio < (1.0 - self.ACTIVATION_SIMILARITY_THRESHOLD):
                        print(f"[LEARN_LOCATIONS] {goal['name']} scale {scale_idx}: "
                              f"Keeping PC {stored_idx} (activation: {stored_activation:.3f} > {activation_value:.3f}, {(1-activation_ratio)*100:.1f}% better)")

                    # Step 2: Activations are similar - use connection strength as tiebreaker
                    else:
                        old_strength = self._compute_place_cell_connection_strength(pcn, stored_idx)
                        new_strength = self._compute_place_cell_connection_strength(pcn, most_active_idx)

                        # Use recency bias: if new is >= old, take new
                        if new_strength >= old_strength:
                            self.goal_place_cell_associations[goal["name"]][scale_idx] = most_active_idx
                            self.goal_association_step[goal["name"]][scale_idx] = self.step_count
                            self.goal_place_cell_activations[goal["name"]][scale_idx] = activation_value
                            print(f"[LEARN_LOCATIONS] {goal['name']} scale {scale_idx}: "
                                  f"PC {stored_idx} -> PC {most_active_idx} "
                                  f"(similar activation, strength: {old_strength:.1f} -> {new_strength:.1f})")
                        else:
                            print(f"[LEARN_LOCATIONS] {goal['name']} scale {scale_idx}: "
                                  f"Keeping PC {stored_idx} (similar activation, strength: {old_strength:.1f} > {new_strength:.1f})")

    def _compute_place_cell_connection_strength(self, pcn, pc_idx):
        """
        Compute place cell quality based on recurrent connection strength.

        Args:
            pcn: Place cell network
            pc_idx: Index of place cell to evaluate

        Returns:
            float: Total recurrent connection strength
        """
        # w_rec_tripartite shape: (n_hd, num_pc, num_pc)
        # where w_rec[hd, i, j] is connection from PC i to PC j for head direction hd

        # Try multiple metrics to see which gives non-zero values:

        # 1. Outgoing connections (from pc_idx to all others) - use absolute value
        outgoing = torch.sum(torch.abs(pcn.w_rec_tripartite[:, pc_idx, :])).item()

        # 2. Incoming connections (from all others to pc_idx) - use absolute value
        incoming = torch.sum(torch.abs(pcn.w_rec_tripartite[:, :, pc_idx])).item()

        # 3. Total connectivity (bidirectional)
        total_connectivity = outgoing + incoming

        # 4. Max connection strength
        max_connection = torch.max(torch.abs(pcn.w_rec_tripartite[:, pc_idx, :])).item()

        # 5. Number of strong connections
        strong_connection_count = torch.sum(torch.abs(pcn.w_rec_tripartite[:, pc_idx, :]) > 0.01).item()

        # Debug: print first time we see this to verify calculations
        if not hasattr(self, '_debug_connection_printed'):
            self._debug_connection_printed = True
            print(f"\n[DEBUG] Connection metrics for PC {pc_idx}:")
            print(f"  Outgoing: {outgoing:.6f}")
            print(f"  Incoming: {incoming:.6f}")
            print(f"  Total: {total_connectivity:.6f}")
            print(f"  Max: {max_connection:.6f}")
            print(f"  Strong count: {strong_connection_count}")
            print(f"  w_rec shape: {pcn.w_rec_tripartite.shape}")
            print(f"  w_rec min/max: {pcn.w_rec_tripartite.min().item():.6f} / {pcn.w_rec_tripartite.max().item():.6f}\n")

        # Use total bidirectional connectivity
        return total_connectivity

    def _check_multi_goal_learning_complete(self):
        """Check if multi-goal learning is complete"""
        # All goals must be visited
        if not all(goal["visited"] for goal in self.goals):
            return False

        # All goals must have place cell associations for all scales
        for goal_name, associations in self.goal_place_cell_associations.items():
            for scale_idx, pc_idx in enumerate(associations):
                if pc_idx is None:
                    return False

        # All goals must have minimum number of visits
        for goal_name, visit_count in self.goal_visit_counts.items():
            if visit_count < self.min_goal_visits:
                return False

        return True

    def _create_multi_goal_reward_maps(self):
        """Create reward maps for each goal-scale combination"""
        multi_goal_dir = os.path.join(self.network_dir, "multi_goal_rewards")
        os.makedirs(multi_goal_dir, exist_ok=True)

        print(f"[LEARN_LOCATIONS] Creating {len(self.goals)} goals × {len(self.scales)} scales reward maps")

        created_maps = 0
        for goal in self.goals:
            for scale_idx, (pcn, rcn) in enumerate(zip(self.pcns, self.rcns)):
                pc_idx = self.goal_place_cell_associations[goal["name"]][scale_idx]

                if pc_idx is None:
                    print(f"[WARNING] No place cell associated with {goal['name']} for scale {scale_idx}")
                    continue

                # Create artificial activation pattern
                artificial_activations = torch.zeros_like(pcn.place_cell_activations)
                artificial_activations[pc_idx] = 1.0

                print(f"[LEARN_LOCATIONS] Creating reward map for {goal['name']} scale {scale_idx}: using PC {pc_idx}")

                # Create goal-specific RCN
                goal_rcn = copy.deepcopy(rcn)
                goal_rcn.update_reward_cell_activations(artificial_activations, visit=True)

                # Use replay with custom activations if available, otherwise use standard replay
                if hasattr(goal_rcn, 'replay_with_custom_activations'):
                    goal_rcn.replay_with_custom_activations(pcn=pcn, custom_activations=artificial_activations)
                else:
                    # Standard replay approach
                    goal_rcn.replay(pcn=pcn)

                # Save goal-specific RCN
                goal_rcn_path = os.path.join(
                    multi_goal_dir, f"rcn_scale_{scale_idx}_goal_{goal['name']}.pkl"
                )
                with open(goal_rcn_path, "wb") as f:
                    pickle.dump(goal_rcn, f)

                created_maps += 1
                scale_name = self.scales[scale_idx]["name"]
                print(f"[LEARN_LOCATIONS] Created: {scale_name}_goal_{goal['name']} (PC {pc_idx})")

        print(f"[LEARN_LOCATIONS] Successfully created {created_maps} reward maps")

    def _save_multi_goal_data(self):
        """Save multi-goal specific data"""
        multi_goal_dir = os.path.join(self.network_dir, "multi_goal_rewards")

        # Save goal associations
        associations_path = os.path.join(multi_goal_dir, "goal_associations.pkl")
        association_data = {
            "goal_place_cell_associations": self.goal_place_cell_associations,
            "goal_association_step": self.goal_association_step,
            "goal_place_cell_activations": self.goal_place_cell_activations,
            "goal_visit_counts": self.goal_visit_counts,
            "goals": self.goals,
            "scales": [{"scale_index": s["scale_index"], "name": s["name"]} for s in self.scales],
            "total_steps": self.step_count,
            "final_time": self.getTime()
        }
        with open(associations_path, "wb") as f:
            pickle.dump(association_data, f)

        print(f"[LEARN_LOCATIONS] Saved goal associations to {associations_path}")

        # Print summary
        print(f"[LEARN_LOCATIONS] Final associations:")
        for goal_name, associations in self.goal_place_cell_associations.items():
            goal_info = next(g for g in self.goals if g["name"] == goal_name)
            visit_count = self.goal_visit_counts[goal_name]
            print(f"  {goal_name} at {goal_info['location']}: {associations} (visits: {visit_count})")

    def _save_trial_completion_time(self, trial_elapsed_time):
        """Save trial completion time to JSON for AUTO mode"""
        import json

        if self.trial_base_dir is None:
            print("[WARNING] Cannot save trial completion time - not in AUTO mode")
            return

        completion_data = {
            "trial_number": self.current_auto_trial,
            "world_name": self.world_name,
            "completion_time_seconds": trial_elapsed_time,
            "coverage_percentage": self.current_coverage_percentage * 100,
            "total_steps": self.step_count,
            "trial_name": self.auto_trial_name
        }

        json_path = os.path.join(self.trial_base_dir, "trial_completion_time.json")
        with open(json_path, "w") as f:
            json.dump(completion_data, f, indent=2)

        print(f"[AUTO_TRIAL] Saved trial completion time to {json_path}")
        print(f"[AUTO_TRIAL] Trial {self.current_auto_trial}: {trial_elapsed_time:.1f}s, Coverage: {self.current_coverage_percentage*100:.1f}%")

    def _handle_random_goal_exploitation(self, goal):
        """Handle goal reached during EXPLOIT_LOCATIONS_RANDOM mode"""
        if self.stats_collector:
            trial_time = self.getTime() - self.trial_start_time

            self.stats_collector.update_stat("trial_id", self.trial_id)
            self.stats_collector.update_stat("start_location", self.start_loc)
            self.stats_collector.update_stat("goal_location", goal["location"])
            self.stats_collector.update_stat("goal_name", goal["name"])
            self.stats_collector.update_stat("total_distance_traveled", round(self.total_distance_traveled, 2))
            self.stats_collector.update_stat("total_time_secs", round(trial_time, 2))
            self.stats_collector.update_stat("goal_reached", True)

            # Add random spawn specific stats
            if hasattr(self, 'optimal_path_distance') and self.optimal_path_distance:
                path_ratio = self.total_distance_traveled / self.optimal_path_distance
                self.stats_collector.update_stat("optimal_path_distance", round(self.optimal_path_distance, 2))
                self.stats_collector.update_stat("path_ratio", round(path_ratio, 2))
                print(f"[RANDOM_EXPLOIT] Goal '{goal['name']}' reached! "
                      f"Distance: {self.total_distance_traveled:.1f}m, "
                      f"Time: {trial_time:.1f}s, "
                      f"Ratio: {path_ratio:.2f}")

            self.stats_collector.update_stat("spawn_method", "random")
            self.stats_collector.update_stat("path_failure_ratio", self.path_failure_ratio)
            self.stats_collector.update_stat("termination_reason", "goal_reached")
            self.stats_collector.save_stats(self.trial_id)

        self.stop()
        self.save(include_hmaps=True)
        self.done = True

    def _handle_random_exploitation_timeout(self):
        """Handle timeout during EXPLOIT_LOCATIONS_RANDOM mode"""
        if self.stats_collector:
            trial_time = self.getTime() - self.trial_start_time

            self.stats_collector.update_stat("trial_id", self.trial_id)
            self.stats_collector.update_stat("start_location", self.start_loc)

            # Get active goal info
            active_goal = next((g for g in self.goals if g.get("active", False)), None)
            if active_goal:
                self.stats_collector.update_stat("goal_location", active_goal["location"])
                self.stats_collector.update_stat("goal_name", active_goal["name"])

            self.stats_collector.update_stat("total_distance_traveled", round(self.total_distance_traveled, 2))
            self.stats_collector.update_stat("total_time_secs", round(trial_time, 2))
            self.stats_collector.update_stat("goal_reached", False)

            # Add random spawn specific stats
            if hasattr(self, 'optimal_path_distance') and self.optimal_path_distance:
                path_ratio = self.total_distance_traveled / self.optimal_path_distance
                self.stats_collector.update_stat("optimal_path_distance", round(self.optimal_path_distance, 2))
                self.stats_collector.update_stat("path_ratio", round(path_ratio, 2))
                termination_reason = "distance_limit" if path_ratio >= self.path_failure_ratio else "time_limit"
            else:
                termination_reason = "time_limit"

            self.stats_collector.update_stat("spawn_method", "random")
            self.stats_collector.update_stat("path_failure_ratio", self.path_failure_ratio)
            self.stats_collector.update_stat("termination_reason", termination_reason)

            print(f"[RANDOM_EXPLOIT] Trial timeout - "
                  f"Distance: {self.total_distance_traveled:.1f}m, "
                  f"Time: {trial_time:.1f}s, "
                  f"Reason: {termination_reason}")

            self.stats_collector.save_stats(self.trial_id)

        self.stop()
        self.save(include_hmaps=True)
        self.done = True

    ########################################### AUTO PILOT ###########################################

    def auto_pilot(self):
        """
        A fallback or finalizing method that manually drives the robot to the goal
        location when it is close or already exploiting.
        """
        print("Auto-piloting to the goal...")
        s_start = 0
        curr_pos = self.robot.getField("translation").getSFVec3f()

        # Keep moving until close enough to goal
        while not torch.allclose(
            torch.tensor(self.goal_location, dtype=self.dtype, device=self.device),
            torch.tensor(
                [curr_pos[0], curr_pos[2]], dtype=self.dtype, device=self.device
            ),
            atol=self.goal_r["explore"],
        ):
            curr_pos = self.robot.getField("translation").getSFVec3f()
            delta_x = curr_pos[0] - self.goal_location[0]
            delta_y = curr_pos[2] - self.goal_location[1]

            # Compute desired heading to face the goal
            if delta_x >= 0:
                theta = torch.atan2(
                    torch.abs(
                        torch.tensor(delta_y, dtype=self.dtype, device=self.device)
                    ),
                    torch.abs(
                        torch.tensor(delta_x, dtype=self.dtype, device=self.device)
                    ),
                ).item()
                if delta_y >= 0:
                    desired = 2 * np.pi - theta
                else:
                    desired = np.pi + theta
            elif delta_y >= 0:
                theta = torch.atan2(
                    torch.abs(
                        torch.tensor(delta_y, dtype=self.dtype, device=self.device)
                    ),
                    torch.abs(
                        torch.tensor(delta_x, dtype=self.dtype, device=self.device)
                    ),
                ).item()
                desired = (np.pi / 2) - theta
            else:
                theta = torch.atan2(
                    torch.abs(
                        torch.tensor(delta_x, dtype=self.dtype, device=self.device)
                    ),
                    torch.abs(
                        torch.tensor(delta_y, dtype=self.dtype, device=self.device)
                    ),
                ).item()
                desired = np.pi - theta

            # Turn to desired heading
            self.turn(-(desired - np.deg2rad(self.current_heading_deg)))

            # Move forward one step
            self.sense()
            self.compute_pcn_activations()
            self.update_hmaps(update_loc=True, update_pcn=True, update_gcn=True)
            self.forward()
            s_start += 1

    ########################################### HELPER METHODS ###########################################

    def manual_control(self):
        """Enables manual control of the robot using keyboard inputs.

        Controls:
            w or UP_ARROW: Move forward
            a or LEFT_ARROW: Rotate counterclockwise
            s or DOWN_ARROW: Stop movement
            d or RIGHT_ARROW: Rotate clockwise

        Note:
        If control is not working try to click into the sim environment again.
        Sometimes resetting the sim makes the keyboard disconnect.
        """
        k = self.keyboard.getKey()
        if k == ord("W") or k == self.keyboard.UP:
            self.forward()
        elif k == ord("A") or k == self.keyboard.LEFT:
            self.rotate(direction=1, speed_factor=0.3)
        elif k == ord("D") or k == self.keyboard.RIGHT:
            self.rotate(direction=-1, speed_factor=0.3)
        elif k == ord("S") or k == self.keyboard.DOWN:
            self.stop()

        # Always step simulation forward and update sensors
        self.sense()
        self.step(self.timestep)

    def rotate(self, direction: int, speed_factor: float = 0.3):
        """Rotates the robot continuously in the specified direction.

        Args:
            direction (int): 1 for clockwise, -1 for counterclockwise
            speed_factor (float): Multiplier for rotation speed (0.0 to 1.0)
        """
        speed = self.max_speed * speed_factor
        self.left_speed = speed * direction
        self.right_speed = -speed * direction
        self.move()

    def forward(self):
        """Moves the robot forward at maximum speed.

        Sets both wheels to max speed, updates motor movement and sensor readings.
        """
        self.left_speed = self.max_speed
        self.right_speed = self.max_speed
        self.move()
        self.sense()

    def compass_based_turn_to_heading(self, target_heading_deg, debug=False):
        """Compass-based turning that breaks large turns into smaller increments.

        Uses compass feedback for accurate turning by breaking large angles into
        smaller steps and verifying each step.

        Args:
            target_heading_deg: Target heading in degrees [0, 360)
            debug: Whether to print debug information

        Returns:
            bool: True if turn was successful, False otherwise
        """
        MAX_SINGLE_TURN = 10.0  # Maximum degrees to turn in one step
        ACCEPTABLE_ERROR = 5.0  # Acceptable final error in degrees
        MAX_ATTEMPTS = 30       # Maximum number of turn attempts

        initial_heading = self.current_heading_deg

        # Calculate the shortest angle to turn
        def angle_difference(target, current):
            diff = target - current
            if diff > 180:
                diff -= 360
            elif diff < -180:
                diff += 360
            return diff

        total_angle_needed = angle_difference(target_heading_deg, initial_heading)

        if debug:
            print(f"  Total turn needed: {total_angle_needed:+.1f}°")

        # If already close enough, don't turn
        if abs(total_angle_needed) < 3.0:
            if debug:
                print("  Already at target heading")
            return True

        current_heading = initial_heading
        attempts = 0

        while abs(angle_difference(target_heading_deg, current_heading)) > ACCEPTABLE_ERROR and attempts < MAX_ATTEMPTS:
            attempts += 1

            # Calculate remaining turn needed
            remaining_turn = angle_difference(target_heading_deg, current_heading)

            # Limit turn to MAX_SINGLE_TURN
            if abs(remaining_turn) > MAX_SINGLE_TURN:
                turn_this_step = MAX_SINGLE_TURN * (1 if remaining_turn > 0 else -1)
            else:
                turn_this_step = remaining_turn

            if debug:
                print(f"  Attempt {attempts}: turning {turn_this_step:+.1f}° (remaining: {remaining_turn:+.1f}°)")

            # Execute small turn
            pre_turn_heading = self.current_heading_deg
            self.turn(np.radians(turn_this_step))
            post_turn_heading = self.current_heading_deg

            # Update current heading for next iteration
            current_heading = post_turn_heading

            # Verify this step
            actual_turn = angle_difference(post_turn_heading, pre_turn_heading)
            step_error = abs(actual_turn - turn_this_step)

            if debug and step_error > 10:
                print(f"    Warning: large step error {step_error:.1f}°")

        # Final verification
        final_error = abs(angle_difference(target_heading_deg, current_heading))
        success = final_error <= ACCEPTABLE_ERROR

        if debug:
            total_turn_actual = angle_difference(current_heading, initial_heading)
            print(f"  Final: {initial_heading:.0f}° → {current_heading:.0f}° (error: {final_error:.1f}°)")
            print(f"  Result: {'✓ SUCCESS' if success else '✗ FAILED'}")

        return success

    def _execute_movement(self, heading_deg: float, show_debug: bool = False) -> bool:
        """Shared helper: Turn to heading and move forward with verification.

        Args:
            heading_deg: Target heading in degrees.
            show_debug: Whether to print debug info.

        Returns:
            bool: Success of turning/movement.
        """
        angle_to_turn_deg = heading_deg - self.current_heading_deg
        angle_to_turn_deg = (angle_to_turn_deg + 180) % 360 - 180

        if show_debug:
            print(f"Turning from {self.current_heading_deg:.0f}° to {heading_deg:.0f}°")

        success = self.compass_based_turn_to_heading(heading_deg, show_debug)

        if not success:
            if show_debug:
                print("TURNING FAILED - falling back to exploration")
            self.turn(np.random.uniform(-np.pi/4, np.pi/4))
            for _ in range(3):
                self.sense()
                self.compute_pcn_activations()
                self.update_hmaps(update_loc=True, update_pcn=True, update_gcn=True)
                self.forward()
                self.check_goal_reached()
            return False

        # Record pre-movement position
        pre_move_pos = self.robot.getField("translation").getSFVec3f()

        # Move forward
        for _ in range(self.tau_w):
            self.sense()
            self.compute_pcn_activations()
            self.update_hmaps(update_loc=True, update_pcn=True, update_gcn=True)
            self.forward()
            self.check_goal_reached()

            # Update rotation accumulator (kept for detection)
            if hasattr(self, 'last_heading_deg') and self.last_heading_deg is not None:
                heading_diff = self.current_heading_deg - self.last_heading_deg
                heading_diff = ((heading_diff + 180) % 360) - 180
                self.rotation_accumulator += abs(heading_diff)
                self.last_heading_deg = self.current_heading_deg
            else:
                # Initialize last_heading_deg if it's None
                self.last_heading_deg = self.current_heading_deg

        # Verify movement if debug
        if show_debug:
            post_move_pos = self.robot.getField("translation").getSFVec3f()
            actual_dx = post_move_pos[0] - pre_move_pos[0]
            actual_dy = post_move_pos[2] - pre_move_pos[2]
            actual_distance = np.sqrt(actual_dx**2 + actual_dy**2)

            if actual_distance > 0.001:
                actual_angle = np.degrees(np.arctan2(actual_dy, actual_dx))
                actual_angle = (actual_angle + 360) % 360
                angle_error = abs(actual_angle - heading_deg)
                if angle_error > 180:
                    angle_error = 360 - angle_error

                status = "✓" if angle_error < 15 else "⚠" if angle_error < 30 else "✗"
                print(f"Moved {actual_distance:.3f}m at {actual_angle:.0f}° (target: {heading_deg}°) {status}")

        return True

    def turn(self, angle: float, circle: bool = False):
        """Rotates the robot by the specified angle.

        Args:
            angle (float): Rotation angle in radians. Positive for counterclockwise, negative for clockwise.
            circle (bool, optional): If True, only right wheel moves, causing rotation around left wheel.
                   If False, wheels move in opposite directions. Defaults to False.
        """
        self.stop()
        self.move()
        l_offset = self.left_position_sensor.getValue()
        r_offset = self.right_position_sensor.getValue()
        self.sense()
        neg = -1.0 if (angle < 0.0) else 1.0
        if circle:
            self.left_motor.setVelocity(0)
        else:
            self.left_motor.setVelocity(neg * self.max_speed / 2)
        self.right_motor.setVelocity(-neg * self.max_speed / 2)
        while True:
            l = self.left_position_sensor.getValue() - l_offset
            r = self.right_position_sensor.getValue() - r_offset
            dl = l * self.wheel_radius
            dr = r * self.wheel_radius
            orientation = neg * (dl - dr) / self.axle_length
            self.sense()
            if not orientation < neg * angle:
                break
        self.stop()
        self.sense()

    def stop(self):
        """Stops the robot by setting both wheel velocities to zero.

        Sets both left and right motor velocities to 0, bringing the robot to a complete stop.
        """
        self.left_motor.setVelocity(0)
        self.right_motor.setVelocity(0)

    def move(self):
        """Updates motor positions and velocities based on current speed settings.

        Sets motor positions to infinity for continuous rotation and applies
        the current left_speed and right_speed values to the motors.

        Note:
            Position is set to infinity to allow continuous rotation rather than
            targeting a specific angle.
        """
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        self.left_motor.setVelocity(self.left_speed)
        self.right_motor.setVelocity(self.right_speed)

    def compute_path_length(self):
        """
        Computes the total path length based on the agent's movement in the environment.

        Returns:
            float: Total path length computed from the differences in consecutive coordinates.
        """
        path_length = 0
        for i in range(self.hmap_loc[:, 0].shape[0] - 1):
            current_position = np.array(
                [self.hmap_loc[:, 2][i], self.hmap_loc[:, 0][i]]
            )
            next_position = np.array(
                [self.hmap_loc[:, 2][i + 1], self.hmap_loc[:, 0][i + 1]]
            )
            path_length += np.linalg.norm(next_position - current_position)

        return path_length

    def update_hmaps(self,
                    update_loc=False,
                    update_hdn=False,
                    update_pcn=False,
                    update_gcn=False,
                    update_scale_priority=False,
                    update_prox=False):
        """
        Store agent position, head direction activations, place cell activations,
        grid cell activations, scale priority (previously alpha), and proximity values.

        Parameters:
        - update_loc (bool): Whether to update agent location history.
        - update_hdn (bool): Whether to update head direction activations.
        - update_pcn (bool): Whether to update place cell activations.
        - update_gcn (bool): Whether to update grid cell activations.
        - update_scale_priority (bool): Whether to update scale priority (dominant scale index).
        - update_prox (bool): Whether to update proximity values.
        """
        curr_pos = self.robot.getField("translation").getSFVec3f()

        if self.step_count < self.num_steps:
            # 1) Update agent location if requested
            if update_loc:
                self.hmap_loc[self.step_count] = curr_pos

            # 2) Update head direction activations (Direct assignment)
            if update_hdn:
                self.hmap_hdn[self.step_count] = self.hd_activations

            # 3) Dynamically resize hmap_pcn_activities if needed
            if update_pcn and len(self.hmap_pcn_activities) != len(self.pcn_activations_list):
                self.hmap_pcn_activities = [
                    torch.zeros((self.num_steps, act.shape[0]), device="cuda", dtype=torch.float32)
                    for act in self.pcn_activations_list
                ]

        # 4) Update place cell activations for each scale (Direct assignment)
        scale_idx_map = {scale_def["scale_index"]: i for i, scale_def in enumerate(self.scales)}

        if update_pcn:
            for scale_def, act in zip(self.scales, self.pcn_activations_list):
                scale_idx = scale_def["scale_index"]

                # Ensure the scale index exists in the mapping
                if scale_idx not in scale_idx_map:
                    continue

                mapped_index = scale_idx_map[scale_idx]  # Convert scale index to valid list index

                # Ensure correct shape
                if self.hmap_pcn_activities[mapped_index].shape[1] != act.shape[0]:
                    self.hmap_pcn_activities[mapped_index] = torch.zeros(
                        (self.num_steps, act.shape[0]), device="cuda", dtype=torch.float32
                    )

                # Store activations directly
                self.hmap_pcn_activities[mapped_index][self.step_count] = act

        # 4.5) Update grid cell activations for each scale
        if update_gcn:
            for scale_def, act in zip(self.scales, self.grid_activations_list):
                if act is None:  # Skip if no grid cells for this scale
                    continue

                scale_idx = scale_def["scale_index"]

                # Ensure the scale index exists in the mapping
                if scale_idx not in scale_idx_map:
                    continue

                mapped_index = scale_idx_map[scale_idx]  # Convert scale index to valid list index

                # Ensure correct shape
                if self.hmap_gcn_activities[mapped_index].shape[1] != act.shape[0]:
                    self.hmap_gcn_activities[mapped_index] = torch.zeros(
                        (self.num_steps, act.shape[0]), device="cuda", dtype=torch.float32
                    )

                # Store activations directly
                self.hmap_gcn_activities[mapped_index][self.step_count] = act

        # 5) Update scale priority
        if update_scale_priority and hasattr(self, 'scale_idx'):
            self.hmap_scale_priority[self.step_count] = self.scale_idx

        # 6) Update proximity value if available
        if update_prox and hasattr(self, 'prox'):
            self.hmap_prox[self.step_count] = self.prox

        self.step_count += 1

    def get_actual_reward(self):
        """
        Computes the actual reward based on current distance to the goal.

        Returns:
            float: The actual reward value (1.0 if at goal, 0.0 otherwise)
        """
        # Get current position from the robot node
        curr_pos = self.robot.getField("translation").getSFVec3f()

        # Distance from current position to goal location
        distance_to_goal = torch.norm(
            torch.tensor(
                [
                    curr_pos[0] - self.goal_location[0],
                    curr_pos[2] - self.goal_location[1],
                ],
                dtype=self.dtype,
                device=self.device,
            )
        )

        # Determine the correct goal radius based on the current mode
        if self.mode == RobotMode.EXPLOIT:
            goal_radius = self.goal_r["exploit"]
        else:  # Default to "explore" goal radius for all other modes
            goal_radius = self.goal_r["explore"]

        # Return 1.0 reward if within goal radius, else 0.0
        if distance_to_goal <= goal_radius:
            return 1.0  # Goal reached
        else:
            return 0.0

    def save(
        self,
        include_pcn: bool = False,
        include_rcn: bool = False,
        include_gcn: bool = False,
        include_hmaps: bool = False,
        save_trajectory: bool = False,
    ):
        """
        Saves:
        - PCN networks (one file per scale) if include_pcn=True
        - RCN networks (one file per scale) if include_rcn=True
        - GCN networks (one file per scale) if include_gcn=True
        - The history maps if include_hmaps=True
        - The agent's path if save_trajectory=True
        """
        files_saved = []

        # Ensure directories exist
        os.makedirs(self.hmap_dir, exist_ok=True)
        os.makedirs(self.network_dir, exist_ok=True)

        # ----------------------------------------------------------------------
        # 1) Save each scale's PCN (if requested)
        # ----------------------------------------------------------------------
        if include_pcn:
            for scale_def, pcn in zip(self.scales, self.pcns):
                scale_idx = scale_def["scale_index"]  # Get correct scale index
                pcn_path = os.path.join(self.network_dir, f"pcn_scale_{scale_idx}.pkl")
                with open(pcn_path, "wb") as f:
                    pickle.dump(pcn, f)
                files_saved.append(pcn_path)

        # ----------------------------------------------------------------------
        # 2) Save each scale's RCN (if requested)
        # ----------------------------------------------------------------------
        if include_rcn:
            for scale_def, rcn in zip(self.scales, self.rcns):
                scale_idx = scale_def["scale_index"]
                rcn_path = os.path.join(self.network_dir, f"rcn_scale_{scale_idx}.pkl")
                with open(rcn_path, "wb") as f:
                    pickle.dump(rcn, f)
                files_saved.append(rcn_path)

        # ----------------------------------------------------------------------
        # 2.5) Save each scale's GCN (if requested)
        # ----------------------------------------------------------------------
        if include_gcn:
            for scale_def, gcn in zip(self.scales, self.gcns):
                if gcn is not None:
                    scale_idx = scale_def["scale_index"]
                    gcn_path = os.path.join(self.network_dir, f"gcn_scale_{scale_idx}.pkl")
                    with open(gcn_path, "wb") as f:
                        pickle.dump(gcn, f)
                    files_saved.append(gcn_path)

        # ----------------------------------------------------------------------
        # 3) Save the history maps if requested
        # ----------------------------------------------------------------------
        if include_hmaps:
            # Determine if we should use trial_id prefix (for multi-trial modes like EXPLOIT_LOCATIONS_RANDOM)
            # Check if we're in a multi-trial mode by seeing if hmaps_folder was explicitly provided
            use_trial_prefix = self.robot_mode in {RobotMode.EXPLOIT_LOCATIONS_RANDOM, RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO}

            if use_trial_prefix:
                trial_id = getattr(self, "trial_id", "default")
                prefix = f"{trial_id}_"
            else:
                prefix = ""

            # (a) Agent location
            hmap_loc_path = os.path.join(self.hmap_dir, f"{prefix}hmap_loc.pkl")
            with open(hmap_loc_path, "wb") as f:
                pickle.dump(self.hmap_loc[: self.step_count], f)
            files_saved.append(hmap_loc_path)

            # (b) Head direction history
            hmap_hdn_path = os.path.join(self.hmap_dir, f"{prefix}hmap_hdn.pkl")
            with open(hmap_hdn_path, "wb") as f:
                pickle.dump(self.hmap_hdn[: self.step_count].cpu(), f)
            files_saved.append(hmap_hdn_path)

            # (c) Place-cell history maps for each scale
            for scale_def, pc_history in zip(self.scales, self.hmap_pcn_activities):
                scale_idx = scale_def["scale_index"]  # Get correct scale index
                hmap_scale_path = os.path.join(self.hmap_dir, f"{prefix}hmap_pcn_scale_{scale_idx}.pkl")

                with open(hmap_scale_path, "wb") as f:
                    pc_data = pc_history[: self.step_count].cpu().numpy()
                    pickle.dump(pc_data, f)
                files_saved.append(hmap_scale_path)

            # (d) Grid-cell history maps for each scale
            for scale_def, gc_history in zip(self.scales, self.hmap_gcn_activities):
                if gc_history.numel() > 0:  # Only save if there are grid cells
                    scale_idx = scale_def["scale_index"]
                    hmap_scale_path = os.path.join(self.hmap_dir, f"{prefix}hmap_gcn_scale_{scale_idx}.pkl")

                    with open(hmap_scale_path, "wb") as f:
                        gc_data = gc_history[: self.step_count].cpu().numpy()
                        pickle.dump(gc_data, f)
                    files_saved.append(hmap_scale_path)

            # (e) Prox values
            if hasattr(self, "hmap_prox"):
                hmap_prox_path = os.path.join(self.hmap_dir, f"{prefix}hmap_prox.pkl")
                with open(hmap_prox_path, "wb") as f:
                    prox_data = self.hmap_prox[: self.step_count].cpu().numpy()
                    pickle.dump(prox_data, f)
                files_saved.append(hmap_prox_path)

            # (f) Scale priority (only for multi-trial modes)
            if hasattr(self, "hmap_scale_priority") and use_trial_prefix:
                hmap_scale_priority_path = os.path.join(self.hmap_dir, f"{prefix}hmap_scale_priority.pkl")
                with open(hmap_scale_priority_path, "wb") as f:
                    scale_priority_data = self.hmap_scale_priority[: self.step_count].cpu().numpy()
                    pickle.dump(scale_priority_data, f)
                files_saved.append(hmap_scale_priority_path)

        # ----------------------------------------------------------------------
        # 4) Save the agent's path if requested
        # ----------------------------------------------------------------------
        if save_trajectory:
            # Get world name and parse scale names
            scale_name_list = [scale["name"] for scale in self.scales]
            scale_order = ["small", "medium", "large", "xlarge"]
            scale_name_list = sorted(scale_name_list, key=lambda x: scale_order.index(x))
            scale_combination = "_".join(scale_name_list)

            # Define the correct base directory
            base_stats_dir = os.path.join(PROJECT_ROOT, "analysis", "stats", self.world_name, scale_combination)
            hmaps_path_dir = os.path.join(base_stats_dir, "hmaps")
            os.makedirs(hmaps_path_dir, exist_ok=True)

            # Trial ID-based filename
            trial_id = getattr(self, "trial_id", "default")
            hmap_loc_file = os.path.join(hmaps_path_dir, f"{trial_id}_hmap_loc.pkl")
            hmap_scale_priority_file = os.path.join(hmaps_path_dir, f"{trial_id}_hmap_scale_priority.pkl")

            with open(hmap_loc_file, "wb") as f:
                pickle.dump(self.hmap_loc[:self.step_count], f)
                files_saved.append(hmap_loc_file)

            with open(hmap_scale_priority_file, "wb") as f:
                pickle.dump(self.hmap_scale_priority[: self.step_count].cpu().numpy(), f)
                files_saved.append(hmap_scale_priority_file)

            print(f"Saved path data for trial {trial_id} in {scale_combination}.")

        # ----------------------------------------------------------------------
        # 5) Print saved files
        # ----------------------------------------------------------------------
        # Show messagebox only if:
        # - No stats collector AND
        # - (Not in AUTO mode OR this is the last trial)
        auto_modes = {RobotMode.LEARN_LOCATIONS_COVERAGE_AUTO,
                      RobotMode.EXPLOIT_LOCATIONS_RANDOM_AUTO,
                      RobotMode.PLOTTING_AUTO,
                      RobotMode.PLOTTING_COVERAGE_AUTO}
        show_messagebox = (not self.stats_collector and
                          (self.robot_mode not in auto_modes or
                           self.current_auto_trial == self.num_auto_trials))

        if show_messagebox:
             root = tk.Tk()
             root.withdraw()
             root.attributes("-topmost", True)
             root.update()
             messagebox.showinfo("Information", "Press OK to save data")
             root.destroy()

        print(f"Files Saved: {files_saved}")
        print("Saving Done!")

    def clear(self):
        """
        Removes all scale-specific PCN/RCN/GCN files and any hmap files.

        This includes:
        - pcn_scale_*.pkl
        - rcn_scale_*.pkl
        - gcn_scale_*.pkl
        - pcn.pkl, rcn.pkl, gcn.pkl (legacy)
        - hmap_* files in self.hmap_dir
        """
        # 1. Remove all per-scale PCN/RCN/GCN files
        if os.path.exists(self.network_dir):
            for fname in os.listdir(self.network_dir):
                # Delete pcn_scale_*, rcn_scale_*, or gcn_scale_* files
                if (fname.startswith("pcn_scale_") or
                    fname.startswith("rcn_scale_") or
                    fname.startswith("gcn_scale_")):
                    full_path = os.path.join(self.network_dir, fname)
                    try:
                        os.remove(full_path)
                        print(f"Removed: {full_path}")
                    except FileNotFoundError:
                        pass

            # 2. Remove the old single-scale files if present
            for legacy_file in ["pcn.pkl", "rcn.pkl", "gcn.pkl"]:
                path = os.path.join(self.network_dir, legacy_file)
                if os.path.exists(path):
                    try:
                        os.remove(path)
                        print(f"Removed: {path}")
                    except FileNotFoundError:
                        pass

        # 3. Remove any scale-specific hmap files (and all hmap files) from self.hmap_dir
        if os.path.exists(self.hmap_dir):
            for fname in os.listdir(self.hmap_dir):
                # For example: hmap_scale_0.pkl, hmap_scale_1.pkl, or any other hmap_*
                if fname.startswith("hmap_"):
                    full_path = os.path.join(self.hmap_dir, fname)
                    try:
                        os.remove(full_path)
                        print(f"Removed: {full_path}")
                    except FileNotFoundError:
                        pass

        print("[DRIVER] Finished clearing old scale PCNs, RCNs, GCNs, and hmap files.")
