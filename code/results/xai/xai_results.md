# XAI results

## MAPPO

* Surrogate tree fidelity (depth 4): **70.5%**
* Fidelity by depth: d1: 48.7%, d2: 60.8%, d3: 68.1%, d4: 70.5%, d5: 75.8%, d6: 77.9%, d8: 80.8%
* Agreement with actuated controller: **30.7%**
* Top SHAP features: `phase_NS_through` (0.125), `queue_S` (0.109), `queue_W` (0.101), `queue_N` (0.091), `queue_E` (0.080), `can_switch` (0.071)
* Phase flipping (peak): J1: 29 flips / 318 switches, J2: 37 flips / 338 switches, J5: 22 flips / 338 switches, J6: 50 flips / 332 switches

### Example decisions

* **t=3300s** - Intersection 1: SWITCH to EW_left, mainly because W avg wait ≈ 33 s; current phase is EW_through; current phase is not NS_through. Factors arguing against it: N neighbour queue ≈ 0 veh/lane; S neighbour queue ≈ 1 veh/lane. (actuated would choose EW_left)
  * Counterfactual: If N queue ≈ 0 veh/lane had instead been 4 veh/lane, the agent would have chosen NS_through instead of EW_left.
* **t=3325s** - Intersection 1: SWITCH to EW_through, mainly because E queue ≈ 2 veh/lane; S queue ≈ 1 veh/lane; N avg wait ≈ 0 s. Factors arguing against it: current phase is not EW_left; current phase is not EW_through. (actuated would choose NS_through)
  * Counterfactual: If S queue ≈ 1 veh/lane had instead been 2 veh/lane, the agent would have chosen NS_left instead of EW_through.
* **t=2955s** - Intersection 2: SWITCH to EW_through, mainly because E queue ≈ 3 veh/lane; W queue ≈ 3 veh/lane; S queue ≈ 0 veh/lane. Factors arguing against it: N queue ≈ 2 veh/lane. (actuated would choose NS_through)
  * Counterfactual: If S queue ≈ 0 veh/lane had instead been 3 veh/lane, the agent would have chosen NS_left instead of EW_through.
* **t=2825s** - Intersection 1: KEEP EW_through, mainly because S queue ≈ 0 veh/lane; minimum green NOT yet satisfied; S avg wait ≈ 0 s. Factors arguing against it: current phase is not NS_through; current phase is EW_through. (actuated would choose EW_through)
  * Counterfactual: If W avg wait ≈ 6 s had instead been 18 s, the agent would have chosen EW_left instead of EW_through.
* **t=2890s** - Intersection 2: KEEP EW_through, mainly because S queue ≈ 0 veh/lane; E queue ≈ 1 veh/lane; S avg wait ≈ 0 s. Factors arguing against it: N queue ≈ 2 veh/lane; W avg wait ≈ 25 s. (actuated would choose EW_through)
  * Counterfactual: If W avg wait ≈ 25 s had instead been 39 s, the agent would have chosen EW_left instead of EW_through.

## IDQN

* Surrogate tree fidelity (depth 4): **59.8%**
* Fidelity by depth: d1: 32.1%, d2: 47.5%, d3: 57.9%, d4: 59.8%, d5: 63.1%, d6: 66.6%, d8: 69.1%
* Agreement with actuated controller: **28.7%**
* Top SHAP features: `queue_W` (3.070), `queue_N` (3.035), `queue_S` (2.631), `queue_E` (2.165), `wait_E` (0.639), `wait_S` (0.631)
* Phase flipping (peak): J1: 106 flips / 496 switches, J2: 112 flips / 460 switches, J5: 80 flips / 361 switches, J6: 120 flips / 516 switches

### Example decisions

* **t=840s** - Intersection 6: SWITCH to EW_through, mainly because S queue ≈ 0 veh/lane; current phase is NS_through; W queue ≈ 2 veh/lane. Factors arguing against it: N queue ≈ 3 veh/lane; E queue ≈ 2 veh/lane. (actuated would choose NS_left)
  * Counterfactual: If E queue ≈ 2 veh/lane had instead been 1 veh/lane, the agent would have chosen NS_left instead of EW_through.
* **t=875s** - Intersection 1: SWITCH to EW_through, mainly because W queue ≈ 0 veh/lane; N queue ≈ 0 veh/lane; E queue ≈ 0 veh/lane. Factors arguing against it: current phase is EW_left; S queue ≈ 3 veh/lane. (actuated would choose EW_left)
  * Counterfactual: If S avg wait ≈ 5 s had instead been 6 s, the agent would have chosen NS_through instead of EW_through.
* **t=2175s** - Intersection 5: SWITCH to NS_through, mainly because W queue ≈ 0 veh/lane; E avg wait ≈ 12 s; N queue ≈ 1 veh/lane. Factors arguing against it: S queue ≈ 6 veh/lane; current phase is EW_through. (actuated would choose EW_through)
  * Counterfactual: If W queue ≈ 0 veh/lane had instead been 3 veh/lane, the agent would have chosen EW_through instead of NS_through.
* **t=2270s** - Intersection 2: KEEP NS_through, mainly because W queue ≈ 1 veh/lane; S queue ≈ 0 veh/lane; N avg wait ≈ 13 s. Factors arguing against it: E queue ≈ 5 veh/lane; N queue ≈ 3 veh/lane. (actuated would choose NS_through)
  * Counterfactual: If E queue ≈ 5 veh/lane had instead been 6 veh/lane, the agent would have chosen EW_through instead of NS_through.
* **t=2810s** - Intersection 5: KEEP EW_through, mainly because W queue ≈ 0 veh/lane; S avg wait ≈ 2 s; E queue ≈ 1 veh/lane. Factors arguing against it: N queue ≈ 3 veh/lane; current phase is EW_through. (actuated would choose EW_through)
  * Counterfactual: If W avg wait ≈ 0 s had instead been 12 s, the agent would have chosen NS_through instead of EW_through.
