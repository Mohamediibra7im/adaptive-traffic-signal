"""Traffic demand scenarios for the 2x2 SUMO grid.

Every scenario is written as a SUMO route file (.rou.xml) made of <flow> elements.
Arrivals are Poisson (period="exp(rate)"), so the SUMO seed changes the exact cars
while the scenario fixes the *average* demand pattern.

Network (junction ids of the 4 traffic lights, north is up):

        N            N
     -> [1] ------- [2] <-
          |           |
     -> [5] ------- [6] <-
        S            S
"""
import random
from pathlib import Path

NET_FILE = str(Path(__file__).with_name("2x2.net.xml"))

# entry edge -> (direction the car comes FROM, exit edge of the straight-through movement)
ENTRIES = {
    "-h11": ("W", "-h13"), "-h21": ("W", "-h23"),   # from the west, driving east
    "h13": ("E", "h11"),   "h23": ("E", "h21"),     # from the east, driving west
    "-v11": ("N", "-v13"), "-v21": ("N", "-v23"),   # from the north, driving south
    "v13": ("S", "v11"),   "v23": ("S", "v21"),     # from the south, driving north
}
EXITS = ["h11", "-h13", "h21", "-h23", "v11", "v21", "-v13", "-v23"]
# exit edge that would be a U-turn back to the same side for each entry
U_TURN = {"-h11": "h11", "-h21": "h21", "h13": "-h13", "h23": "-h23",
          "-v11": "v11", "-v21": "v21", "v13": "-v13", "v23": "-v23"}

SCENARIOS = ["off_peak", "peak", "surge", "incident"]
STRAIGHT_SHARE = 0.6  # 60% go straight through, the rest spread over the other exits


def demand_profile(scenario: str, T: int, rng: random.Random):
    """Return a list of (begin, end, {entry_edge: vehicles_per_hour}) windows."""
    ns = [e for e, (d, _) in ENTRIES.items() if d in "NS"]
    ew = [e for e, (d, _) in ENTRIES.items() if d in "EW"]

    def level(ns_vph, ew_vph):
        return {**{e: ns_vph for e in ns}, **{e: ew_vph for e in ew}}

    if scenario == "off_peak":
        return [(0, T, level(200, 200))]
    if scenario == "peak":  # morning rush: north-south commuter flow dominates in the middle
        a, b = int(0.25 * T), int(0.75 * T)
        return [(0, a, level(300, 300)), (a, b, level(650, 300)), (b, T, level(350, 300))]
    if scenario == "surge":  # random burst on two random entries (e.g. a stadium emptying)
        start = rng.randint(int(0.2 * T), int(0.5 * T))
        end = start + int(0.25 * T)
        hot = rng.sample(list(ENTRIES), 2)
        burst = level(300, 300)
        for e in hot:
            burst[e] += 700
        return [(0, start, level(300, 300)), (start, end, burst), (end, T, level(300, 300))]
    if scenario == "incident":  # moderate demand + a broken-down car blocks one lane (see write_routes)
        return [(0, T, level(380, 380))]
    raise ValueError(f"unknown scenario {scenario!r}, choose from {SCENARIOS}")


def write_routes(scenario: str, seed: int, T: int, out_dir: Path) -> str:
    """Write the route file for (scenario, seed) and return its path."""
    rng = random.Random(seed)
    lines = ['<routes>',
             '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>']
    k = 0
    for begin, end, vph in demand_profile(scenario, T, rng):
        for entry, rate in vph.items():
            straight = ENTRIES[entry][1]
            others = [x for x in EXITS if x not in (straight, U_TURN[entry])]
            shares = {straight: STRAIGHT_SHARE, **{x: (1 - STRAIGHT_SHARE) / len(others) for x in others}}
            for exit_edge, share in shares.items():
                per_sec = rate * share / 3600.0
                if per_sec <= 0:
                    continue
                lines.append(f'  <flow id="f{k}" type="car" begin="{begin}" end="{end}" from="{entry}" to="{exit_edge}" '
                             f'period="exp({per_sec:.6f})" departLane="best" departSpeed="max"/>')
                k += 1
    if scenario == "incident":
        # A broken-down vehicle stops on the right lane of the 1->2 link for half of the episode.
        t0, dur = int(0.25 * T), int(0.5 * T)
        lines.append('  <vType id="broken" vClass="passenger" color="1,0,0" length="5"/>')
        lines.append(f'  <vehicle id="incident" type="broken" depart="{t0}" departLane="0" departPos="60">'
                     f'<route edges="-h12"/><stop lane="-h12_0" endPos="70" duration="{dur}"/></vehicle>')
    lines.append('</routes>')
    # SUMO wants vehicles/flows sorted by departure time
    body = sorted(lines[2:-1], key=lambda s: float(s.split('begin="')[1].split('"')[0]) if 'begin="' in s
                  else float(s.split('depart="')[1].split('"')[0]) if 'depart="' in s else -1)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{scenario}_s{seed}.rou.xml"
    path.write_text("\n".join(lines[:2] + body + lines[-1:]))
    return str(path)
