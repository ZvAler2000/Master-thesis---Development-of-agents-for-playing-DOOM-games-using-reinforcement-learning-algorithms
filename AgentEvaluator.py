import cv2
import gymnasium
from matplotlib import lines
import numpy as np
import os
import json
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from datetime import datetime
from vizdoom import GameVariable
import vizdoom.gymnasium_wrapper
from gymnasium.envs.registration import register
from stable_baselines3.common.vec_env import VecTransposeImage, VecNormalize, DummyVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
import omg
from stable_baselines3 import PPO, A2C, DQN
from sb3_contrib import RecurrentPPO

BASE_PATH  = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = "./evaluation_results"
FRAME_SKIP = 4
CFG_PATH   = os.path.join(BASE_PATH, "ViZDoom", "scenarios", "doom2Map1.cfg")
WAD_PATH   = os.path.join(BASE_PATH, "ViZDoom", "scenarios", "doom2.wad")

MAP_CONFIG = {
    "MAP01": {"exit_coords": (980, 1199)},
    "MAP02": {"exit_coords": (750, 1620)},
    "MAP03": {"exit_coords": (2700, 1960)},
}

MAP = "MAP01"
N_EVAL_EPISODES = 3  
TRAJECTORY_EPISODE = 0

AGENTS = [
    {
        "name": "PPO (PPO_18 log)",
        "algorithm": "PPO",
        "model_path": "realTest/doom2map1/final_model_ppo_map1_reduced_exploration_high_lambda",
        "vecnorm": "realTest/doom2map1/vecnorm_final_ppo_map1_reduced_exploration_high_lambda.pkl",
        "maps": [MAP],
        "frame_stack": True,
    },
    {
        "name": "Recurrent PPO (RecurrentPPO_7 log)",
        "algorithm": "RecurrentPPO",
        "model_path": "realTest/doom2map1/final_model_recurrentppo_FINAL",
        "vecnorm": "realTest/doom2map1/vecnorm_final_recurrentppo_FINAL.pkl",
        "maps": [MAP],
        "frame_stack": False,  
    },
    {
        "name": "A2C (A2C_1 log)",
        "algorithm": "A2C",
        "model_path": "realTest/doom2map1/final_model_a2c_map1_final",
        "vecnorm": "realTest/doom2map1/vecnorm_final_a2c_map1_final.pkl",
        "maps": [MAP],
        "frame_stack": True,
    },
]

def load_map_geometry(wad_path, map_name):
    wad = omg.WAD(wad_path)
    map_data = wad.maps[map_name]

    vertex_data = map_data["VERTEXES"].data
    vertices = [
        (
            int.from_bytes(vertex_data[i:i+2], 'little', signed=True),
            int.from_bytes(vertex_data[i+2:i+4], 'little', signed=True),
        )
        for i in range(0, len(vertex_data), 4)
    ]

    linedef_data = map_data["LINEDEFS"].data
    lines = [
        (
            vertices[int.from_bytes(linedef_data[i:i+2],   'little', signed=False)],
            vertices[int.from_bytes(linedef_data[i+2:i+4], 'little', signed=False)],
        )
        for i in range(0, len(linedef_data), 14)
    ]
    return lines

class DoomRewardWrapper(gymnasium.Wrapper):

    def __init__(self, env):
        super().__init__(env)
        self.prev_ammo = 0
        self.prev_health = None
        self.prev_kills = 0
        self.prev_items = 0
        self.prev_weapon = None
        self.prev_x = None
        self.prev_y = None
        self.stuck_steps = 0
        self.current_total_step = 0

        self.visited_grids = set()
        self.grid_size = 128  

        self.initial_exploration_reward = 1.0
        self.final_exploration_reward = 0.5
        self.total_training_steps = 999_999_999

        self.prev_grid = None
        self.max_dist_from_start = 0.0
        self.start_x = None
        self.start_y = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        game = self.env.unwrapped.game

        self.prev_ammo = game.get_game_variable(GameVariable.SELECTED_WEAPON_AMMO)
        self.prev_items = game.get_game_variable(GameVariable.ITEMCOUNT)
        self.prev_weapon = game.get_game_variable(GameVariable.SELECTED_WEAPON)
        self.prev_health = game.get_game_variable(GameVariable.HEALTH)
        self.prev_kills = game.get_game_variable(GameVariable.KILLCOUNT)
        self.prev_x = game.get_game_variable(GameVariable.POSITION_X)
        self.prev_y = game.get_game_variable(GameVariable.POSITION_Y)

        self.stuck_steps = 0
        self.visited_grids.clear()
        self.prev_grid = None
        self.max_dist_from_start = 0.0
        self.start_x = self.prev_x
        self.start_y = self.prev_y

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_total_step += 1

        game = self.env.unwrapped.game
        x = game.get_game_variable(GameVariable.POSITION_X)
        y = game.get_game_variable(GameVariable.POSITION_Y)
        health = game.get_game_variable(GameVariable.HEALTH)
        ammo = game.get_game_variable(GameVariable.SELECTED_WEAPON_AMMO)
        kills = game.get_game_variable(GameVariable.KILLCOUNT)
        is_dead = game.get_game_variable(GameVariable.DEAD)
        current_weapon = game.get_game_variable(GameVariable.SELECTED_WEAPON)
        items = game.get_game_variable(GameVariable.ITEMCOUNT)

        shaped_reward = 0.0

        if terminated:
            shaped_reward += 150.0 if (health > 0 and not is_dead) else -10.0
        elif truncated:
            shaped_reward -= 10.0

        kill_delta = kills - self.prev_kills
        if kill_delta > 0:
            shaped_reward += 5.0 * kill_delta

        if self.prev_health is not None:
            health_delta = health - self.prev_health
            shaped_reward += 0.05 * health_delta if health_delta < 0 else 0.02 * health_delta

        if self.prev_weapon is not None and current_weapon == self.prev_weapon:
            if ammo > self.prev_ammo:
                shaped_reward += 0.5

        if items > self.prev_items:
            shaped_reward += 1.0

        fraction = min(self.current_total_step / self.total_training_steps, 1.0)
        exploration_val = self.initial_exploration_reward + (
            (self.final_exploration_reward - self.initial_exploration_reward) * fraction
        )
        grid_x, grid_y = int(x // self.grid_size), int(y // self.grid_size)
        if (grid_x, grid_y) not in self.visited_grids:
            shaped_reward += exploration_val
            self.visited_grids.add((grid_x, grid_y))
        elif (grid_x, grid_y) == self.prev_grid:
            shaped_reward -= 0.005  
        self.prev_grid = (grid_x, grid_y)

        velocity_sq = (x - self.prev_x) ** 2 + (y - self.prev_y) ** 2
        if velocity_sq > 25.0:
            shaped_reward += 0.002 * min(np.sqrt(velocity_sq) / 100, 1.0)
        if velocity_sq < 1.0:
            self.stuck_steps += 1
            shaped_reward -= 0.005 * min(self.stuck_steps, 20)
        else:
            self.stuck_steps = 0

        dist_from_start = np.sqrt((x - self.start_x) ** 2 + (y - self.start_y) ** 2)
        if dist_from_start > self.max_dist_from_start:
            shaped_reward += 0.005 * (dist_from_start - self.max_dist_from_start) / 100
            self.max_dist_from_start = dist_from_start

        shaped_reward -= 0.002

        info["raw_reward"] = shaped_reward
        info["health"] = float(health)
        info["kills"] = int(kills)
        info["items"] = int(items)
        info["pos_x"] = float(x)
        info["pos_y"] = float(y)

        if terminated or truncated:
            info["level_completed"] = bool(terminated and health > 0 and not is_dead)
            info["player_dead"] = bool(is_dead)
            info["timed_out"] = bool(truncated)

        self.prev_health = health
        self.prev_kills = kills
        self.prev_items = items
        self.prev_ammo = ammo
        self.prev_weapon = current_weapon
        self.prev_x = x
        self.prev_y = y

        return obs, shaped_reward, terminated, truncated, info

class ObservationWrapper(gymnasium.ObservationWrapper):

    def __init__(self, env, shape=(84, 84)):
        super().__init__(env)
        self.image_shape_reverse = (shape[1], shape[0])  # cv2 uses (width, height)
        self.observation_space = gymnasium.spaces.Box(
            0, 255, shape=(shape[0], shape[1], 1), dtype=np.uint8
        )

    def observation(self, observation):
        gray = cv2.resize(observation["screen"], self.image_shape_reverse)
        if gray.ndim == 2:
            gray = gray[:, :, np.newaxis]
        return gray

def make_eval_env(map_name, seed=0):
    def _init():
        env = gymnasium.make("Doom2-Eval-v0")
        game = env.unwrapped.game
        game.set_doom_map(map_name)
        env.reset()
        game.set_doom_map(map_name)  
        env.reset()
        env = ObservationWrapper(env)
        env = DoomRewardWrapper(env)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init

def build_eval_env(map_name, vecnorm_path=None, frame_stack=True):
    envs = DummyVecEnv([make_eval_env(map_name, seed=0)])
    envs = VecTransposeImage(envs)
    if frame_stack:
        envs = VecFrameStack(envs, n_stack=4)
    if vecnorm_path and os.path.exists(vecnorm_path):
        envs = VecNormalize.load(vecnorm_path, envs)
        envs.training = False
        envs.norm_reward = False
    return envs

def load_model(algorithm, model_path, env):
    algo = algorithm.upper()
    loaders = {
        "PPO": PPO,
        "RECURRENTPPO": RecurrentPPO,
        "A2C": A2C,
        "DQN": DQN,
    }
    if algo not in loaders:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return loaders[algo].load(model_path, env=env)

def run_episode(model, envs, algorithm, record_trajectory=False):
    obs = envs.reset()
    done = False
    ep_reward = 0.0
    ep_steps = 0
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    max_kills = 0
    max_items = 0
    min_health = 100.0
    trajectory = []

    while not done:
        if algorithm.upper() == "RECURRENTPPO":
            action, lstm_states = model.predict(
                obs, state=lstm_states,
                episode_start=episode_starts, deterministic=False,
            )
            episode_starts = np.array([done])
        else:
            action, _ = model.predict(obs, deterministic=False)

        obs, _, dones, infos = envs.step(action)
        done = dones[0]
        info = infos[0]
        ep_reward += float(info.get("raw_reward", 0.0))
        ep_steps += 1

        max_kills = max(max_kills,  info.get("kills",  0))
        max_items = max(max_items,  info.get("items",  0))
        min_health = min(min_health, info.get("health", 100.0))

        if record_trajectory:
            x, y = info.get("pos_x"), info.get("pos_y")
            if x is not None and y is not None:
                trajectory.append((x, y))

    if info.get("level_completed", False):
        outcome = "completed"
    elif info.get("player_dead", False):
        outcome = "death"
    else:
        outcome = "timeout"

    return {
        "reward": ep_reward,
        "steps": ep_steps,
        "kills": max_kills,
        "items": max_items,
        "min_health": min_health,
        "outcome": outcome,
        "completed": outcome == "completed",
        "trajectory": trajectory if record_trajectory else [],
    }

def compute_stats(episodes):
    stats = {}
    for key in ["reward", "steps", "kills", "items", "min_health"]:
        vals = [ep[key] for ep in episodes]
        stats[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    outcomes = [ep["outcome"] for ep in episodes]
    n = len(outcomes)
    stats["outcomes"] = {
        "completed": outcomes.count("completed") / n,
        "death": outcomes.count("death")     / n,
        "timeout": outcomes.count("timeout")   / n,
        "n_episodes": n,
    }
    return stats

def print_stats(agent_name, map_name, stats):
    pad = max(1, 40 - len(agent_name) - len(map_name))
    print(f"\n  ┌─ {agent_name} on {map_name} {'─' * pad}")
    print(f"  │  Episodes:    {stats['outcomes']['n_episodes']}")
    print(f"  │  Completion:  {stats['outcomes']['completed']:.1%}")
    print(f"  │  Deaths:      {stats['outcomes']['death']:.1%}")
    print(f"  │  Timeouts:    {stats['outcomes']['timeout']:.1%}")
    print(f"  │  Mean reward: {stats['reward']['mean']:7.2f} ±{stats['reward']['std']:.2f}")
    print(f"  │  Mean steps:  {stats['steps']['mean']:7.1f} ±{stats['steps']['std']:.1f}")
    print(f"  │  Mean kills:  {stats['kills']['mean']:7.2f} ±{stats['kills']['std']:.2f}")
    print(f"  │  Mean items:  {stats['items']['mean']:7.2f} ±{stats['items']['std']:.2f}")
    print(f"  │  Mean min HP: {stats['min_health']['mean']:7.1f} ±{stats['min_health']['std']:.1f}")
    print(f"  └{'─' * 52}")

def plot_trajectory(trajectory, agent_name, map_name, output_path):
    
    if len(trajectory) < 2:
        print(f"Trajectory too short.")
        return

    xs = [p[0] for p in trajectory]
    ys = [p[1] for p in trajectory]
    n = len(xs)

    fig, ax = plt.subplots(figsize=(9, 7))

    if os.path.exists(WAD_PATH):
        for (x1, y1), (x2, y2) in load_map_geometry(WAD_PATH, map_name):
            ax.plot([x1, x2], [y1, y2], color="grey", alpha=0.4, linewidth=0.5, zorder=1)

    cmap   = LinearSegmentedColormap.from_list("traj", ["#2196F3", "#4CAF50", "#FFC107", "#F44336"])
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]
    for i in range(n - 1):
        ax.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]],
                color=colors[i], linewidth=1.5, alpha=0.85, zorder=2)

    ax.scatter(xs[0],  ys[0],  color="green",  s=120, zorder=5, marker="o",
               label="Start", edgecolors="white", linewidths=1.2)
    ax.scatter(xs[-1], ys[-1], color="red",    s=120, zorder=5, marker="X",
               label="End",   edgecolors="white", linewidths=1.2)
    exit_coords = MAP_CONFIG.get(map_name, {}).get("exit_coords")
    if exit_coords:
        ax.scatter(exit_coords[0], exit_coords[1], color="gold", s=250, zorder=6,
                   marker="*", label="Exit", edgecolors="white", linewidths=1.2)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, n))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Step", fontsize=10)

    ax.set_title(f"{agent_name} — Movement Trajectory ({map_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_comparison(all_results, output_dir):

    combinations = [
        (agent, map_name, stats)
        for agent, maps_data in all_results.items()
        for map_name, stats in maps_data.items()
    ]
    if not combinations:
        print("No combinations to plot.")
        return

    metrics = ["completion", "mean_kills", "mean_items", "mean_steps", "mean_reward"]
    titles = ["Completion Rate (%)", "Avg Kills", "Avg Items", "Avg Episode Length", "Avg Reward"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(20, 5))
    fig.suptitle("Agent Comparison — Doom RL Evaluation", fontsize=13, fontweight="bold")

    for ax, metric, title in zip(axes, metrics, titles):
        vals, errs, names = [], [], []
        for agent_name, map_name, stats in combinations:
            if metric == "completion":
                vals.append(stats["outcomes"]["completed"] * 100)
                errs.append(0)
            elif metric == "mean_kills":
                vals.append(stats["kills"]["mean"]);  errs.append(stats["kills"]["std"])
            elif metric == "mean_items":
                vals.append(stats["items"]["mean"]);  errs.append(stats["items"]["std"])
            elif metric == "mean_steps":
                vals.append(stats["steps"]["mean"]);  errs.append(stats["steps"]["std"])
            elif metric == "mean_reward":
                vals.append(stats["reward"]["mean"]); errs.append(stats["reward"]["std"])
            names.append(f"{agent_name}\n{map_name}")

        bars = ax.bar(range(len(vals)), vals, alpha=0.8, edgecolor="black", linewidth=0.5)
        ax.errorbar(range(len(vals)), vals, yerr=errs,
                    fmt="none", color="black", capsize=4, linewidth=1.2)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=7, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
        if metric == "completion":
            ax.set_ylim(0, 115)

        max_val = max(vals) if vals else 1
        for bar, val in zip(bars, vals):
            label = f"{val:.1f}%" if metric == "completion" else f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max_val * 0.02,
                    label, ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(output_dir, "comparison_chart.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_outcome_pie(all_results, output_dir):
    combinations = [
        (agent, map_name, stats)
        for agent, maps_data in all_results.items()
        for map_name, stats in maps_data.items()
    ]

    n   = len(combinations)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.suptitle("Episode Outcomes", fontsize=13, fontweight="bold")
    if n == 1:
        axes = [axes]

    for ax, (agent_name, map_name, stats) in zip(axes, combinations):
        o = stats["outcomes"]
        sizes = [o["completed"], o["death"], o["timeout"]]
        labels = ["Completed",   "Death",    "Timeout"]
        colors = ["#4CAF50",     "#F44336",  "#FF9800"]
        explode = [0.05, 0, 0]

        data = [(s, l, c, e) for s, l, c, e in zip(sizes, labels, colors, explode) if s > 0]
        if not data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        else:
            fs, fl, fc, fe = zip(*data)
            _, _, autotexts = ax.pie(
                fs, labels=fl, colors=fc, explode=fe,
                autopct="%1.1f%%", startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5},
            )
            for at in autotexts:
                at.set_fontweight("bold")

        ax.set_title(f"{agent_name}\n{map_name}", fontsize=10, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(output_dir, "outcome_pies.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def export_csv(all_episodes, output_dir):
    path = os.path.join(output_dir, "episode_data.csv")
    fields = ["agent", "map", "episode", "outcome", "reward", "steps", "kills", "items", "min_health"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for agent_name, maps_data in all_episodes.items():
            for map_name, episodes in maps_data.items():
                for ep_idx, ep in enumerate(episodes):
                    writer.writerow({
                        "agent": agent_name,
                        "map": map_name,
                        "episode": ep_idx + 1,
                        "outcome": ep["outcome"],
                        "reward": round(ep["reward"], 2),
                        "steps": ep["steps"],
                        "kills": ep["kills"],
                        "items": ep["items"],
                        "min_health": ep["min_health"],
                    })
    print(f"  Episode CSV saved: {path}")

def main():
    try:
        register(
            id="Doom2-Eval-v0",
            entry_point="vizdoom.gymnasium_wrapper.gymnasium_env_defns:VizdoomScenarioEnv",
            kwargs={"scenario_config_file": CFG_PATH, "frame_skip": FRAME_SKIP},
            max_episode_steps=4000,
        )
    except Exception:
        pass

    timestamp  = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(OUTPUT_DIR, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"DOOM RL AGENT EVALUATION")
    print(f"Episodes per agent: {N_EVAL_EPISODES}")

    all_results  = {}
    all_episodes = {}

    for agent_cfg in AGENTS:
        agent_name = agent_cfg["name"]
        algorithm = agent_cfg["algorithm"]
        model_path = agent_cfg["model_path"]
        vecnorm = agent_cfg.get("vecnorm")

        all_results[agent_name] = {}
        all_episodes[agent_name] = {}

        for map_name in agent_cfg["maps"]:
            print(f"\n  -- Evaluating: {agent_name} on {map_name} --")

            try:
                envs = build_eval_env(map_name, vecnorm_path=vecnorm,
                                      frame_stack=agent_cfg.get("frame_stack", True))
            except Exception:
                print(f"Error building env")
                continue

            try:
                model = load_model(algorithm, model_path, envs)
            except Exception:
                print(f"Error loading model")
                envs.close()
                continue

            episodes = []
            for ep_idx in range(N_EVAL_EPISODES):
                record_traj = (ep_idx == TRAJECTORY_EPISODE)
                ep = run_episode(model, envs, algorithm, record_trajectory=record_traj)
                episodes.append(ep)

                if record_traj and len(ep["trajectory"]) > 1:
                    safe_name  = agent_name.replace(" ", "_").replace("/", "_").replace("—", "-")
                    traj_path  = os.path.join(output_dir, f"trajectory_{safe_name}_{map_name}.png")
                    plot_trajectory(ep["trajectory"], agent_name, map_name, traj_path)

                print(f"  Ep {ep_idx+1:3d}/{N_EVAL_EPISODES} | "
                      f"reward={ep['reward']:7.2f} | steps={ep['steps']:4d} | "
                      f"kills={ep['kills']} | outcome={ep['outcome']}")

            envs.close()
            stats = compute_stats(episodes)
            all_results[agent_name][map_name]  = stats
            all_episodes[agent_name][map_name] = episodes
            print_stats(agent_name, map_name, stats)

    plot_comparison(all_results, output_dir)
    plot_outcome_pie(all_results, output_dir)
    export_csv(all_episodes, output_dir)

    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"JSON results saved: {json_path}")

    print(f"Results saved to: {output_dir}")

    print(f"{'='*60}")


if __name__ == "__main__":
    main()