#? Episode logging for LegSuspension: raw CSV data, TensorBoard scalars and matplotlib plots.
#? 
#? Every step's info (weighted and raw reward terms, named observation) is gathered per env.
#? When an episode ends it becomes one row of episodes.csv: return and length (from SB3's
#? Monitor), final stage, the episode total of every reward term, and the max, mean and final
#? value of every observation entry. Every `trace_every`-th episode is also kept step by step
#? in steps.csv, so its course within the episode can be plotted.

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import patheffects
from numpy.lib.stride_tricks import sliding_window_view
from matplotlib.figure import Figure
from stable_baselines3.common.callbacks import BaseCallback

from leg import OBS_NAMES

OBS_STATS = ("max", "mean", "final")

#? y-axis units; names missing here (the reward terms and the return) are unitless rewards
UNITS = {
    "hip_angle": "rad", "knee_angle": "rad", "hip_velocity": "rad/s", "knee_velocity": "rad/s",
    "tip_x": "m", "tip_z": "m", "hip_start": "rad", "knee_start": "rad",
    "motor_energy": "J", "push_energy": "J", "pushing": "0 = no, 1 = yes",
    "time_since_start": "s", "time_since_push": "s", "energy_since_push": "J",
    "target": "m", "half_width": "m", "sigma": "m",
    "length": "steps", "stage": "0 starting, 1 compressed, 2 recovered",
}
#? median and mean lines: rolling over the last TRIM_WINDOW readings, with the TRIM_DROP
#? highest and lowest discarded; the white mean line gets a thin black outline so it
#? stays visible on the white background
TRIM_WINDOW = 10
TRIM_DROP = 2
TRIM_KEPT = TRIM_WINDOW - 2 * TRIM_DROP
MEDIAN_STYLE = dict(color="purple", linewidth=1.2)
MEAN_STYLE = dict(color="white", linewidth=1.2,
                  path_effects=[patheffects.withStroke(linewidth=2.5, foreground="black")])


def run_name():
    #? Timestamp that names one run's logging, plot and TensorBoard folders.
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _color(name):
    #? Green for reward terms and the return, orange for penalties, blue for information.
    if name.startswith(("r_", "return")):
        return "green"
    return "orange" if name.startswith("p_") else "blue"


class EpisodeLog:
    #? Turns the per-step infos of n_envs vectorised envs into episode rows and step traces.

    def __init__(self, n_envs, trace_every):
        self.trace_every = trace_every
        self.current = [[] for _ in range(n_envs)]  #?step records of each env's running episode
        self.episodes = []
        self.traces = []

    def add(self, infos, dones):
        #? Record one vec-env step; return the rows of the episodes that ended on it.
        ended = []
        for i, (info, done) in enumerate(zip(infos, dones)):
            raw = {f"{k}_raw": v for k, v in info["reward_raw"].items()}
            self.current[i].append({**info["reward"], **raw, **info["obs"]})
            if done:
                ended.append(self._close(i, info))
        return ended

    def _close(self, i, info):
        steps = pd.DataFrame(self.current[i])
        self.current[i] = []
        n = len(self.episodes)
        obs = steps[list(OBS_NAMES)]
        row = {
            "episode": n, "env": i,
            "return": info["episode"]["r"], "length": info["episode"]["l"], "stage": info["stage"],
            **steps.drop(columns=list(OBS_NAMES)).sum().to_dict(),
            **{f"{k}_max": v for k, v in obs.max().items()},
            **{f"{k}_mean": v for k, v in obs.mean().items()},
            **{f"{k}_final": v for k, v in obs.iloc[-1].items()},
        }
        self.episodes.append(row)
        if n % self.trace_every == 0:
            self.traces.append(steps.assign(episode=n))
        return row

    def save(self, log_dir):
        log_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.episodes).to_csv(log_dir / "episodes.csv", index=False)
        if self.traces:
            pd.concat(self.traces).to_csv(log_dir / "steps.csv", index=False)


def _figure(nrows, ncols, size):
    fig = Figure(figsize=size, facecolor="white", layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
    for ax in axes:
        ax.set_facecolor("white")
    return fig, axes


def _ylabel(name, what):
    """Axis label: the unit for measured quantities, `what` the reward is for the rest."""
    return f"{name} ({UNITS[name]})" if name in UNITS else f"{name} ({what})"


def _trimmed(y):
    #? Median and mean of each run of TRIM_WINDOW consecutive readings, after dropping
    #? its TRIM_DROP highest and TRIM_DROP lowest; the value is placed at the run's last reading.
    middle = np.sort(sliding_window_view(y, TRIM_WINDOW), axis=1)[:, TRIM_DROP:-TRIM_DROP]
    return np.median(middle, axis=1), middle.mean(axis=1)


def _line(ax, x, y, title, color, xlabel, ylabel):
    #? Raw line plus the trimmed rolling median (purple) and mean (white).
    ax.plot(x, y, color=color, linewidth=0.8)
    if len(y) >= TRIM_WINDOW:
        median, mean = _trimmed(np.asarray(y, dtype=float))
        x_end = np.asarray(x)[TRIM_WINDOW - 1:]
        ax.plot(x_end, median, label=f"median of middle {TRIM_KEPT} of last {TRIM_WINDOW}", **MEDIAN_STYLE)
        ax.plot(x_end, mean, label=f"mean of middle {TRIM_KEPT} of last {TRIM_WINDOW}", **MEAN_STYLE)
        ax.legend(fontsize=7)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_run(log_dir, plot_dir):
    #? Draw plain plots from a run's CSVs: one per episode metric, one per observation entry
    #? (max, mean, final stacked), and one grid per traced episode.
    episodes = pd.read_csv(log_dir / "episodes.csv")
    reward_cols = [c for c in episodes if c.startswith(("r_", "p_")) and not c.endswith("_raw")]
    (plot_dir / "episodes").mkdir(parents=True, exist_ok=True)
    for name in ["return", "length", "stage", *reward_cols]:
        fig, (ax,) = _figure(1, 1, (8, 4))
        _line(ax, episodes["episode"], episodes[name], name, _color(name),
              "episode (index)", _ylabel(name, "reward, episode total"))
        fig.savefig(plot_dir / "episodes" / f"{name}.png")

    (plot_dir / "obs").mkdir(exist_ok=True)
    for name in OBS_NAMES:
        fig, axes = _figure(len(OBS_STATS), 1, (8, 8))
        for ax, stat in zip(axes, OBS_STATS):
            _line(ax, episodes["episode"], episodes[f"{name}_{stat}"], f"{name}: {stat} per episode",
                  _color(name), "episode (index)", _ylabel(name, ""))
        fig.savefig(plot_dir / "obs" / f"{name}.png")

    if not (log_dir / "steps.csv").exists():
        return
    (plot_dir / "traces").mkdir(exist_ok=True)
    names = reward_cols + list(OBS_NAMES)
    for n, steps in pd.read_csv(log_dir / "steps.csv").groupby("episode"):
        fig, axes = _figure(-(-len(names) // 4), 4, (20, 20))
        for ax, name in zip(axes, names):
            _line(ax, steps["time_since_start"], steps[name], name, _color(name),
                  "time since start (s)", _ylabel(name, "reward per step"))
        for ax in axes[len(names):]:
            ax.set_visible(False)
        fig.savefig(plot_dir / "traces" / f"episode_{n:05d}.png")


class LogCallback(BaseCallback):
    #? Feeds training steps to an EpisodeLog. Episode metrics go to TensorBoard as means over each rollout
    #? The CSVs are rewritten after every rollout, so an interrupted run keeps
    #? its data, and the plots are drawn when training ends.

    def __init__(self, log_dir: Path, plot_dir: Path, trace_every: int):
        super().__init__()
        self.log_dir, self.plot_dir, self.trace_every = log_dir, plot_dir, trace_every

    def _on_training_start(self):
        self.log = EpisodeLog(self.training_env.num_envs, self.trace_every)

    def _on_step(self):
        for row in self.log.add(self.locals["infos"], self.locals["dones"]):
            for key, value in row.items():
                if key.startswith(("r_", "p_")):
                    group = "reward" if key.startswith("r_") else "penalty"
                elif key in ("return", "length", "stage"):
                    group = "episode"
                elif key in ("episode", "env"):
                    continue
                else:
                    group = "obs"
                self.logger.record_mean(f"{group}/{key}", value)
        return True

    def _on_rollout_end(self):
        self.log.save(self.log_dir)

    def _on_training_end(self):
        self.log.save(self.log_dir)
        plot_run(self.log_dir, self.plot_dir)
