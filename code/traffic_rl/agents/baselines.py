"""Classical (non-learning) controllers used as baselines.

FixedTime  - the classic pre-timed plan: every phase gets a constant green time, whatever the traffic.
Actuated   - queue-actuated control: keep green while vehicles are still queued on the served
             approaches (gap-out) up to a maximum green, then move to the next phase in the cycle;
             phases with no waiting vehicles are skipped.

Both expose the same act(obs) -> {agent: action} interface as the RL agents, so the
evaluation code treats every controller identically.
"""
import numpy as np

# green phase index -> (approaches served, lane index of that movement on every approach)
PHASE_SERVES = {0: ("NS", 0), 1: ("NS", 1), 2: ("EW", 0), 3: ("EW", 1)}  # lane 0 = right+through, lane 1 = left only


class FixedTime:
    name = "Fixed-time"

    def __init__(self, env, greens=(30, 10, 30, 10)):
        self.env, self.greens = env, greens
        self.reset()

    def reset(self):
        self.phase = {a: 0 for a in self.env.agent_ids}
        self.timer = {a: 0 for a in self.env.agent_ids}

    def act(self, obs):
        dt = self.env.sumo_env.delta_time
        out = {}
        for a in self.env.agent_ids:
            self.timer[a] += dt
            if self.timer[a] >= self.greens[self.phase[a]] + self.env.sumo_env.yellow_time:
                self.phase[a] = (self.phase[a] + 1) % 4
                self.timer[a] = 0
            out[a] = self.phase[a]
        return out


class Actuated:
    name = "Actuated"

    def __init__(self, env, max_green=(40, 15, 40, 15)):
        self.env, self.max_green = env, max_green

    def reset(self):
        pass

    def _demand(self, a, phase):
        """Halting vehicles that phase `phase` would serve at intersection a."""
        s, meta = self.env.sumo_env.sumo, self.env.meta[a]["lanes"]
        axis, lane_idx = PHASE_SERVES[phase]
        lanes = [l for d in axis for l in meta[d] if l.endswith(f"_{lane_idx}")]
        return sum(s.lane.getLastStepHaltingNumber(l) for l in lanes)

    def act(self, obs):
        out = {}
        for a in self.env.agent_ids:
            ts = self.env.sumo_env.traffic_signals[a]
            cur, elapsed = ts.green_phase, ts.time_since_last_phase_change - ts.yellow_time
            if elapsed < ts.min_green or (self._demand(a, cur) > 0 and elapsed < self.max_green[cur]):
                out[a] = cur  # keep green: minimum green not over, or vehicles still discharging
                continue
            nxt = cur
            for k in range(1, 4):  # next phase in cycle order that has demand
                cand = (cur + k) % 4
                if self._demand(a, cand) > 0:
                    nxt = cand
                    break
            out[a] = nxt
        return out
