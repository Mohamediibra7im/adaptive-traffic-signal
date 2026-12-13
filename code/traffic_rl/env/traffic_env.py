"""Multi-agent traffic-signal environment on top of SUMO / SUMO-RL.

One agent per signalised intersection (4 agents on the 2x2 grid).

MDP of every agent i
--------------------
State  s_i : current green phase (one-hot), "can switch" flag, elapsed green time,
             queue per approach (N,S,E,W), mean waiting time per approach (N,S,E,W)
             + [communication] total queue of the neighbour in each direction (N,S,E,W)
Action a_i : index of the green phase to serve next (4 phases). Choosing the current
             phase = "keep", any other = "switch" (SUMO-RL inserts the yellow phase and
             enforces the minimum green time for safety).
Reward r_i : -(queued vehicles + waiting seconds of queued vehicles / 100) / 10
             i.e. a negative weighted sum of queue length and waiting time. Optionally the
             neighbours' mean reward is mixed in (cooperative reward, used by MAPPO).
"""
import math
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")  # in-process SUMO, ~2x faster than a TraCI socket
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = sumo.SUMO_HOME

import sumo_rl  # noqa: E402
from sumo_rl.environment.observations import ObservationFunction  # noqa: E402
from gymnasium import spaces  # noqa: E402

from .scenarios import NET_FILE, SCENARIOS, write_routes  # noqa: E402

DIRS = ["N", "S", "E", "W"]
WAIT_NORM = 120.0      # seconds, mean waiting time normalisation
GREEN_NORM = 60.0      # seconds, elapsed green normalisation


def _approach_of(sumo, lane, junction):
    """Which side (N/S/E/W) an incoming lane comes from, using its geometry."""
    x0, y0 = sumo.lane.getShape(lane)[0]
    jx, jy = sumo.junction.getPosition(junction)
    dx, dy = x0 - jx, y0 - jy
    if abs(dx) > abs(dy):
        return "E" if dx > 0 else "W"
    return "N" if dy > 0 else "S"


class LocalObservation(ObservationFunction):
    """Readable per-approach observation; neighbour features are appended by TrafficEnv."""

    def __call__(self):
        ts = self.ts
        meta = ts.env._meta.get(ts.id)
        if meta is None:  # very first observation, before lane metadata is built
            return np.zeros(self.observation_space().shape, dtype=np.float32)
        phase = [1.0 if ts.green_phase == i else 0.0 for i in range(ts.num_green_phases)]
        can_switch = [1.0 if ts.time_since_last_phase_change >= ts.min_green + ts.yellow_time else 0.0]
        elapsed = [min(ts.time_since_last_phase_change / GREEN_NORM, 1.0)]
        lane_q = dict(zip(ts.lanes, ts.get_lanes_queue()))  # halting vehicles / lane capacity, in [0,1]
        q = [np.mean([lane_q[l] for l in meta["lanes"][d]]) if meta["lanes"][d] else 0.0 for d in DIRS]
        w = []
        for d in DIRS:  # per-lane aggregates (2 SUMO calls per lane instead of one per vehicle)
            n = sum(ts.sumo.lane.getLastStepVehicleNumber(l) for l in meta["lanes"][d])
            total = sum(ts.sumo.lane.getWaitingTime(l) for l in meta["lanes"][d])
            w.append(min(total / n / WAIT_NORM, 1.0) if n else 0.0)
        return np.array(phase + can_switch + elapsed + q + w, dtype=np.float32)

    def observation_space(self):
        n = self.ts.num_green_phases + 2 + 2 * len(DIRS)
        return spaces.Box(0.0, 1.0, shape=(n,), dtype=np.float32)


def local_reward(ts):
    """Negative weighted sum of queue length and waiting time on the incoming lanes.

    No explicit switching penalty: every switch already costs a 3 s yellow (lost green time),
    which shows up as longer queues, and phase flipping is monitored by the XAI flip analysis.
    """
    queued = ts.get_total_queued()                                   # halted vehicles (speed < 0.1 m/s)
    wait = sum(ts.sumo.lane.getWaitingTime(l) for l in ts.lanes)     # seconds those vehicles have been stopped
    return -(queued + wait / 100.0) / 10.0


class TrafficEnv:
    """Parallel multi-agent API: obs = reset(); obs, rewards, done, info = step(actions)."""

    def __init__(self, scenario="peak", seed=0, comm=True, coop_reward=0.0, episode_seconds=3600,
                 delta_time=5, yellow_time=3, min_green=10, record_vehicles=False):
        self.scenario, self.seed, self.comm, self.coop = scenario, seed, comm, coop_reward
        self.T, self.record_vehicles = episode_seconds, record_vehicles
        self.work = Path(tempfile.mkdtemp(prefix="traffic_rl_"))
        self.tripinfo = self.work / "tripinfo.xml"
        route = write_routes("off_peak", 0, episode_seconds, self.work)
        self.sumo_env = sumo_rl.SumoEnvironment(
            net_file=NET_FILE, route_file=route, num_seconds=episode_seconds, single_agent=False,
            delta_time=delta_time, yellow_time=yellow_time, min_green=min_green, max_green=60,
            observation_class=LocalObservation, reward_fn=local_reward, sumo_warnings=False,
            add_system_info=False, add_per_agent_info=False,  # we compute cheaper per-lane KPIs in step()
            additional_sumo_cmd=f"--tripinfo-output {self.tripinfo} --tripinfo-output.write-unfinished "
                                f"--no-step-log",
            time_to_teleport=300,
        )
        self.sumo_env._meta = {}
        orig_step = self.sumo_env._sumo_step
        def sumo_step():  # SUMO-RL advances 1 s at a time; record a GUI frame every 2 simulated seconds
            orig_step()
            if self.record_vehicles and int(self.sumo_env.sim_step) % 2 == 0:
                self.frames.append(self.snapshot())
        self.sumo_env._sumo_step = sumo_step
        self.agent_ids = list(self.sumo_env.ts_ids)
        self.n_actions = 4
        self.feature_names = (["phase_NS_through", "phase_NS_left", "phase_EW_through", "phase_EW_left",
                               "can_switch", "elapsed_green"]
                              + [f"queue_{d}" for d in DIRS] + [f"wait_{d}" for d in DIRS]
                              + ([f"nbr_queue_{d}" for d in DIRS] if comm else []))
        self.obs_dim = len(self.feature_names)

    # ------------------------------------------------------------------ helpers
    def _build_meta(self):
        """Lanes per approach and neighbour per direction for every traffic light (done once per sim)."""
        s = self.sumo_env.sumo
        ids = set(self.agent_ids)
        meta = {}
        for tid, ts in self.sumo_env.traffic_signals.items():
            lanes = {d: [] for d in DIRS}
            nbr = {d: None for d in DIRS}
            for lane in ts.lanes:
                d = _approach_of(s, lane, tid)
                lanes[d].append(lane)
                upstream = s.edge.getFromJunction(s.lane.getEdgeID(lane)) if hasattr(s.edge, "getFromJunction") else None
                if upstream in ids:
                    nbr[d] = upstream
            meta[tid] = {"lanes": lanes, "nbr": nbr}
        self.sumo_env._meta = meta
        self.meta = meta
        self.all_lanes = [l for l in s.lane.getIDList() if not l.startswith(":")]
        # human readable phase names, checked against the signal program
        self.phase_names = {}
        for tid, ts in self.sumo_env.traffic_signals.items():
            self.phase_names[tid] = [self._phase_label(ts, p.state) for p in ts.green_phases]

    def _phase_label(self, ts, state):
        s = self.sumo_env.sumo
        links = s.trafficlight.getControlledLinks(ts.id)
        served, left = set(), True
        for i, ch in enumerate(state):
            if ch in "Gg" and i < len(links) and links[i]:
                inc = links[i][0][0]
                served.add(_approach_of(s, inc, ts.id))
                if ch == "G":
                    out_dirs = [l[6] for l in s.lane.getLinks(inc) if l[0] == links[i][0][1]]
                    left = left and bool(out_dirs) and out_dirs[0] in ("l", "L")
        axis = "NS" if served & {"N", "S"} else "EW"
        return f"{axis}_{'left' if left else 'through'}"

    def _augment(self, raw):
        if not self.comm:
            return {a: raw[a] for a in self.agent_ids}
        totals = {a: float(np.mean(raw[a][6:10])) for a in self.agent_ids}  # mean queue of the intersection
        out = {}
        for a in self.agent_ids:
            nb = [totals[self.meta[a]["nbr"][d]] if self.meta[a]["nbr"][d] else 0.0 for d in DIRS]
            out[a] = np.concatenate([raw[a], np.array(nb, dtype=np.float32)])
        return out

    def neighbours(self, a):
        return [n for n in self.meta[a]["nbr"].values() if n]

    # ------------------------------------------------------------------ API
    def reset(self, scenario=None, seed=None):
        self.scenario = scenario or self.scenario
        self.seed = self.seed if seed is None else seed
        sc = self.scenario
        if sc == "mixed":  # training curriculum: random scenario every episode
            sc = SCENARIOS[np.random.default_rng(self.seed).integers(len(SCENARIOS))]
        self.current_scenario = sc
        self.sumo_env._route = write_routes(sc, self.seed, self.T, self.work)
        self.sumo_env.close()
        raw = self.sumo_env.reset(seed=self.seed)
        self._build_meta()
        raw = self.sumo_env._compute_observations()  # recompute now that lane metadata exists
        self.t_decide, self.steps, self.switches = 0.0, 0, {a: 0 for a in self.agent_ids}
        self.queue_trace, self.wait_trace, self.reward_sum = [], [], 0.0
        self.last_phase = {a: 0 for a in self.agent_ids}
        self.frames, self._vid = [], {}
        self.obs = self._augment(raw)
        return self.obs

    def step(self, actions):
        actions = {a: int(actions[a]) for a in self.agent_ids}
        for a, act in actions.items():
            ts = self.sumo_env.traffic_signals[a]
            if act != ts.green_phase and ts.time_since_last_phase_change >= ts.min_green + ts.yellow_time:
                self.switches[a] += 1
        raw, rew, dones, _ = self.sumo_env.step(actions)
        s = self.sumo_env.sumo
        n_veh = sum(s.lane.getLastStepVehicleNumber(l) for l in self.all_lanes)
        info = {"system_total_stopped": sum(s.lane.getLastStepHaltingNumber(l) for l in self.all_lanes),
                "system_mean_waiting_time": sum(s.lane.getWaitingTime(l) for l in self.all_lanes) / max(n_veh, 1)}
        self.reward_sum += sum(rew.values())  # local reward only (added after training: train_mappo.csv still includes the coop term)
        if self.coop > 0:
            rew = {a: rew[a] + self.coop * float(np.mean([rew[n] for n in self.neighbours(a)])) for a in self.agent_ids}
        self.obs = self._augment(raw)
        self.steps += 1
        self.queue_trace.append(info["system_total_stopped"])
        self.wait_trace.append(info["system_mean_waiting_time"])
        done = dones["__all__"]
        return self.obs, rew, done, info

    def snapshot(self):
        """Compact state of the whole network for the GUI / demo."""
        s = self.sumo_env.sumo
        lights = {}
        for a, ts in self.sumo_env.traffic_signals.items():
            lights[a] = {
                "phase": int(ts.green_phase), "phase_name": self.phase_names[a][ts.green_phase],
                "yellow": bool(ts.is_yellow), "state": s.trafficlight.getRedYellowGreenState(a),
                "queue": {d: int(sum(s.lane.getLastStepHaltingNumber(l) for l in self.meta[a]["lanes"][d])) for d in DIRS},
            }
        vehicles = []
        for v in s.vehicle.getIDList():  # [stable int id, x, y, heading in degrees, stopped?, broken-down?]
            x, y = s.vehicle.getPosition(v)
            vid = self._vid.setdefault(v, len(self._vid))
            vehicles.append([vid, round(x, 1), round(y, 1), int(s.vehicle.getAngle(v)),
                             int(s.vehicle.getSpeed(v) < 0.1), int(v == "incident")])
        return {"t": int(self.sumo_env.sim_step), "lights": lights, "vehicles": vehicles}

    def episode_metrics(self):
        """Close the simulation and compute episode KPIs from SUMO's tripinfo file."""
        self.sumo_env.close()
        trips = ET.parse(self.tripinfo).getroot().findall("tripinfo") if self.tripinfo.exists() else []
        trips = [t for t in trips if t.get("id") != "incident"]
        done = [t for t in trips if float(t.get("arrival", -1)) >= 0]
        def mean(key, rows):
            return float(np.mean([float(t.get(key)) for t in rows])) if rows else math.nan
        return {
            "scenario": self.current_scenario, "seed": self.seed,
            "avg_waiting_time": mean("waitingTime", trips),   # s per vehicle (incl. unfinished)
            "avg_travel_time": mean("duration", trips),       # s per vehicle
            "avg_time_loss": mean("timeLoss", trips),
            "throughput": len(done),                          # vehicles that left the network
            "avg_queue": float(np.mean(self.queue_trace)) if self.queue_trace else 0.0,
            "cumulative_reward": self.reward_sum,
            "switches_per_hour": float(np.mean(list(self.switches.values()))) * 3600.0 / self.T,
        }

    def close(self):
        self.sumo_env.close()
