<div class="cover">
<div class="kicker">Study guide, Member 6</div>
<h1>Explainable AI: why did the traffic light do that?</h1>
<p class="sub">SHAP attributions, a decision-tree surrogate, counterfactual what-ifs and plain-language explanations of the real decisions taken by the IDQN and MAPPO signal controllers</p>
<div class="meta">Dai Abdelhamid Gebril</div>
</div>

<div class="pagebreak"></div>

## Your part in one paragraph

You own the explainability layer. IDQN and MAPPO are neural networks, so nobody can read their weights and say why a junction switched to east-west green. Your module, `code/traffic_rl/xai/explain.py`, opens them up in four ways. **SHAP** (KernelExplainer) tells, for one real decision, how much each of the 18 features pushed the chosen action up or down. A **decision-tree surrogate** of depth 4 imitates the whole policy with readable IF-THEN rules, and its **fidelity** says how far those rules can be trusted. **Counterfactuals** find the smallest change of one traffic feature that would have flipped the decision. **Natural-language text** turns this into a sentence an engineer can read. Two sanity checks complete it: how often the agent agrees with the actuated controller, and how often it "flips" a phase away and straight back. Everything runs on decisions the agents actually took (logged by `collect`), is written to `code/results/xai/`, and is shown on the Explainability page of the website, including a What-if lab whose sliders re-query the trained network live.

### What you must be able to do in the discussion

- [ ] Say the Shapley formula in words and explain coalitions, weights and marginal contributions.
- [ ] Name efficiency, symmetry, dummy and additivity, with a traffic example of each.
- [ ] Explain how KernelSHAP becomes a weighted linear regression, and what the k-means background does.
- [ ] Say exactly what is explained: the **probability** of the chosen action (MAPPO), the **Q-value** of the chosen action (IDQN).
- [ ] Explain local SHAP versus global SHAP (mean absolute SHAP over 120 logged decisions).
- [ ] Explain the surrogate, fidelity, why fidelity and not accuracy, and the depth trade-off.
- [ ] Explain the counterfactual search and its limits.
- [ ] Walk through `describe` and `explain_decision`.
- [ ] Explain agreement with actuated and quick flips as trust checks.
- [ ] Defend KernelSHAP against LIME, saliency, attention, DeepSHAP and GradientSHAP.
- [ ] State the caveats: correlated features for SHAP, and "the surrogate is not the policy".
- [ ] Point to where the rubric rows "at least two XAI methods" and "explanations of actual agent decisions" are answered.

{{file:docs/src/_system_overview.md}}

<div class="pagebreak"></div>

## Theory from first principles

### Why explainability matters here

A traffic authority will not hand a junction to a black box. If a learned controller keeps north-south green while a long queue waits on the east approach, an engineer must know whether that was clever (the junction downstream is full) or a bug. The assignment asks us to explain **actual agent decisions** and to show how this improves **interpretability** (a person can follow the logic), **transparency** (we see what the model looks at) and **trustworthiness** (we can check the logic and find failure modes).

| Question an engineer asks | Method | Scope |
|---|---|---|
| Why this action, right now? | Local SHAP + text | one decision |
| What does the agent look at in general? | Global SHAP (mean absolute value) | many decisions |
| What rules does it roughly follow? | Decision-tree surrogate + fidelity | whole policy |
| What would have changed its mind? | Counterfactual | one decision |
| Is it sensible? Does it oscillate? | Agreement with actuated, flip analysis | whole run |

### Shapley values

Shapley values come from cooperative game theory (Shapley, 1953): M players earn a payout together; how do we share it fairly? Look at every order in which the players could join, measure what each one adds when joining, and average over all orders.

In XAI the **players are the features** and the **payout is the model output** for one state x compared with the average output. The value of a coalition S is the expected output when the features in S keep their values from x and the others come from background data:

`v(S) = E[ f(x_S, X_rest) ]`

The Shapley value of feature i is:

`phi_i = sum over subsets S of the other features of [ |S|! * (M - |S| - 1)! / M! ] * ( v(S with i) - v(S) )`

In words: for every group S of other features, take the gain when i joins S, and average with weight |S|! (M minus |S| minus 1)! over M!. That weight is the fraction of joining orders in which exactly the features of S come before i, so it is "the average over all orders" written as a formula. The reference is the **base value** `phi_0 = E[f(X)]`, the mean output over the background.

### The four properties

1. **Efficiency.** `phi_0 + phi_1 + ... + phi_M = f(x)`. If the chosen phase has probability 0.2 above average, the bars split exactly that 0.2. Nothing is hidden.
2. **Symmetry.** Two features that add the same to every coalition get the same value. If the policy treated north and south queues identically, they would get equal credit.
3. **Dummy.** A feature that never changes the output gets zero. In our project, IDQN only receives 14 local features (`policy_fn` cuts the 4 neighbour features), so the true SHAP of `nbr_queue_*` for IDQN is zero. In our run KernelSHAP's sampled regression still gives them small values (0.009 to 0.020, against 3.07 for the top feature), so they pass the 1e-9 cutoff in `shap_global` and appear as the shortest bars.
4. **Additivity.** `phi_i(f + g) = phi_i(f) + phi_i(g)`, so attributions stay consistent when models are added or averaged.

Shapley values are the **only** attribution with all four properties. That is the main argument for SHAP.

### KernelSHAP

Exact values need every subset: 2^18 = 262,144 coalitions per decision, each an expectation over the background. KernelSHAP (Lundberg and Lee, 2017) writes a coalition as a binary vector z' (1 = value from x, 0 = value from the background) and fits a linear model `g(z') = phi_0 + sum_i phi_i * z'_i` by **weighted least squares**:

`minimise sum over sampled z' of pi(z') * ( f(h_x(z')) - g(z') )^2`, with `pi(z') = (M - 1) / [ C(M, |z'|) * |z'| * (M - |z'|) ]`

|z'| is the number of ones and C(M, k) is "M choose k". The weight is largest for coalitions with very few or almost all features, because they say the most about single features. With exactly this weight, the regression coefficients are the Shapley values. Efficiency is enforced as a constraint, so the bars always add up to `f(x) - phi_0`. Our code samples 300 coalitions for a local explanation and 200 per decision for the global plot. The installed SHAP 0.54 also uses the default `l1_reg="num_features(10)"`: a LARS path first picks the 10 most relevant features, so each explanation has at most 10 non-zero values, which reduces noise when only 300 coalitions are sampled.

### Background data and k-means

"Removing" a feature means filling it from the **background data**, which therefore defines the average state, the base value, and what each feature is compared against. It should contain realistic states the agent really meets. The cost is about `nsamples x background size` model evaluations per decision, so 300 raw states would mean 90,000 forward passes. `shap.kmeans(background, 15)` compresses them to **15 weighted centres** (weight = cluster size), 20 times cheaper while keeping the data's shape. It also rounds each coordinate to a value that occurs in the data, so binary features like `can_switch` stay 0 or 1. In `shap_global` the 300 states are drawn from all four scenarios.

### What is explained

`policy_fn` returns four scores, and `ShapExplainer.explain` keeps the chosen action's column:

- **MAPPO:** `action_probs` returns `softmax(actor(o))`, so SHAP explains the **probability** of the chosen phase, not the logit. +0.1 means "raised the probability by 0.1 compared with the average state". Easy to read, but it saturates: near probability 1 the bars shrink even if the logits are far apart.
- **IDQN:** `q_values`, so SHAP explains the **Q-value of the chosen action**. The decision depends on *differences* between Q-values. A long queue lowers all four Q-values, so it may get a big negative SHAP on the chosen action without arguing against it relative to the others. The counterfactual, which uses the argmax, complements this.

### Local versus global

**Local**: the vector phi for one decision ("why this decision"). **Global**: `importance_i = mean over decisions of |phi_i|` over 120 logged decisions. The absolute value stops a feature that pushes up in some states and down in others from cancelling out. Global tells *which* features matter, not the direction; the direction is in the local plots and the rules.

### The surrogate tree

A surrogate is a simple model trained to **imitate** a complex one. We fit a classification tree from the 18 logged features to the action the policy chose. Each root-to-leaf path is a rule, giving a global, rule-based explanation.

**Fidelity** is the share of held-out logged states on which the tree chooses the same action as the policy. It is not accuracy, because there is no correct action to compare with: the tree is graded only on copying the agent. A tree that made *better* traffic decisions than the agent would be a *worse* explanation, since it would describe a different controller.

**Interpretability versus fidelity:** a depth-d tree has up to 2^d leaves. Depth 1 is one readable rule but crude; depth 8 can have 256 leaves that nobody can read, even if it copies the policy better. We sweep depths 1, 2, 3, 4, 5, 6, 8 and present depth 4 (at most 16 rules). `min_samples_leaf=20` stops leaves that only memorise a few states.

### Counterfactuals

A counterfactual answers "what is the smallest change that would have made the agent choose a different phase?". People explain this way naturally, and it shows where the decision boundary lies near the current state. For each traffic feature (queues, waits, neighbour queues) we try 41 values from 0 to 1, keep everything else fixed, and keep the closest value that changes the argmax. We use **single-feature, minimal** changes because they give one short sentence and stay close to the real state (sparsity and proximity, the classic quality criteria).

**Limits.** Features are correlated: a longer queue usually means a longer wait, so moving one alone can describe a state that never happens. Some combinations are physically impossible, like a full lane with zero waiting. Distances are in normalised units, so 0.1 of queue (about 1.8 vehicles per lane) counts the same as 0.1 of wait (12 s). The grid step is 0.025, so "smallest" is exact only to that step.

### Natural language and sanity checks

`describe` inverts each feature's normalisation (queue times 17.9 vehicles, wait times 120 s, elapsed green times 60 s), and `explain_decision` builds a sentence from the action, the three strongest positive SHAP features and the two most negative ones.

Explanations can be self-consistent and still describe a bad policy, so two checks link them to traffic sense. **Agreement with actuated**: at every logged step the actuated baseline is asked what it would do in the same situation. High agreement means the agent learned familiar logic; disagreements are the decisions most worth explaining. **Flip analysis**: a quick flip is A, B, A in three consecutive decisions (about 10 s). Each executed switch costs a 3 s yellow, so flipping is a known failure mode.

<div class="pagebreak"></div>

## Code deep dive

Python paths are relative to `code/`.

### 1. Policy access and words: `traffic_rl/xai/explain.py`, lines 42-71

```python
def policy_fn(ctrl, agent):
    """Return f(X) -> per-action scores (probabilities for MAPPO, Q-values for IDQN) on FULL observations."""
    inner = getattr(ctrl, "ctrl", ctrl)
    local = hasattr(ctrl, "ctrl")  # LocalView: model only sees the first N_LOCAL features
    def f(X):
        X = np.asarray(X, np.float32)
        X = X[:, :N_LOCAL] if local else X
        return inner.action_probs(agent, X) if hasattr(inner, "action_probs") else inner.q_values(agent, X)
    return f


def feature_names_for(ctrl, env):
    return env.feature_names[:N_LOCAL] if hasattr(ctrl, "ctrl") else env.feature_names


def describe(feature, value):
    """Turn a normalised feature value into words a traffic engineer understands."""
    if feature.startswith("queue_"):
        return f"{feature[6:]} queue ≈ {value * LANE_CAPACITY:.0f} veh/lane"
    if feature.startswith("nbr_queue_"):
        return f"{feature[10:]} neighbour queue ≈ {value * LANE_CAPACITY:.0f} veh/lane"
    if feature.startswith("wait_"):
        return f"{feature[5:]} avg wait ≈ {value * WAIT_NORM:.0f} s"
    if feature == "elapsed_green":
        return f"green running for ≈ {value * 60:.0f} s"
    if feature == "can_switch":
        return "minimum green satisfied" if value > 0.5 else "minimum green NOT yet satisfied"
    if feature.startswith("phase_"):
        return f"current phase {'is' if value > 0.5 else 'is not'} {feature[6:]}"
    return f"{feature}={value:.2f}"
```

- `policy_fn` is the single interface between the algorithms and every XAI method: a plain function from a batch of observations to 4 scores, which is all a model-agnostic explainer needs.
- Line 44: IDQN is wrapped in `LocalView` by `load_controller`, which stores the model in `.ctrl`; MAPPO is not wrapped.
- Line 48: the explainer always passes 18 features, and the wrapper's network gets only the first 14. That is why neighbour features are dummy players for IDQN.
- Line 49: `action_probs` (MAPPO, softmax) or `q_values` (IDQN), the methods Members 3 and 2 provide.
- `describe` turns each family back into units. `LANE_CAPACITY = 17.9` is a 134 m lane over 7.5 m per car (5 m car + 2.5 m gap); `WAIT_NORM = 120` and the 60 s green scale come from the environment. `[6:]` and `[10:]` strip the prefixes to leave the direction letter.

### 2. Logging real decisions: lines 75-93 (`collect`)

`collect` builds `TrafficEnv(comm=True)`, loads the trained controller, and also builds an `Actuated` controller that never controls: it is only *asked* what it would do (`ref = act_ref.act(obs)`). For every agent and step it stores scenario, time, agent, `action`, `phase_before`, `actuated_action` and all 18 features. `run_all` calls it on all four scenarios, 3600 s each, with seed 2000.

### 3. SHAP: lines 97-113 (`ShapExplainer`)

```python
class ShapExplainer:
    def __init__(self, ctrl, env, background):
        self.ctrl, self.env = ctrl, env
        self.names = env.feature_names
        self.bg = shap.kmeans(background, 15)
        self._cache = {}

    def explain(self, agent, x, action=None, nsamples=300):
        f = policy_fn(self.ctrl, agent)
        if action is None:
            action = int(np.argmax(f(x[None])[0]))
        if agent not in self._cache:
            self._cache[agent] = shap.KernelExplainer(f, self.bg, silent=True)
        sv = self._cache[agent].shap_values(x[None], nsamples=nsamples, silent=True)
        sv = np.asarray(sv)
        vals = sv[0, :, action] if sv.ndim == 3 else np.asarray(sv[action])[0]  # handle both shap layouts
        return action, vals
```

- Line 101: background compressed once to 15 k-means centres.
- Lines 106-107: with no action given, explain the policy's argmax.
- Lines 108-109: one `KernelExplainer` per agent, cached. Each agent is a different function (IDQN has one network per junction; MAPPO's shared actor gets an agent one-hot inside `action_probs`), and building the explainer evaluates the base value on the background, so caching saves that work.
- Line 110: KernelSHAP with 300 sampled coalitions.
- Lines 111-112: SHAP returns values for all 4 outputs, as a list (older versions) or a (samples, features, outputs) array (newer). Both are handled, and only the chosen action's column is kept.

### 4. Global SHAP: lines 116-132 (`shap_global`)

```python
def shap_global(df, ctrl, env, method, n=120):
    X = df[env.feature_names].to_numpy(np.float32)
    ex = ShapExplainer(ctrl, env, X[np.random.default_rng(0).choice(len(X), 300, replace=False)])
    idx = np.random.default_rng(1).choice(len(df), n, replace=False)
    S = np.zeros((n, len(env.feature_names)))
    for k, i in enumerate(idx):
        r = df.iloc[i]
        _, S[k] = ex.explain(r.agent, X[i], int(r.action), nsamples=200)
    imp = pd.Series(np.abs(S).mean(0), index=env.feature_names).sort_values()
    used = imp[imp > 1e-9]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(used.index, used.values, color="#2563eb")
    ax.set_xlabel("mean |SHAP value|  (impact on the chosen action)")
    ax.set_title(f"Global feature importance (SHAP) - {method}")
    fig.tight_layout(); fig.savefig(OUT / f"shap_global_{method}.png", dpi=150); plt.close(fig)
    imp.sort_values(ascending=False).to_csv(OUT / f"shap_global_{method}.csv", header=["mean_abs_shap"])
    return ex, imp.sort_values(ascending=False)
```

- Lines 118-119: 300 logged states (seed 0) form the background; 120 other random decisions (seed 1) are explained. Seeded, so reproducible.
- Line 123: `int(r.action)` explains the **logged** action, the real decision.
- Lines 124-125: mean absolute SHAP per feature; zero features are left out of the chart but kept in the CSV.
- `ex` is returned so the same background serves the local examples.

### 5. Surrogate tree: lines 147-157 (`surrogate`)

```python
def surrogate(df, env, method, depth=4):
    names = env.feature_names
    X, y = df[names].to_numpy(), df["action"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=None)
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
    fidelity = float((tree.predict(Xte) == yte).mean())
    by_depth = {}
    for d in (1, 2, 3, 4, 5, 6, 8):
        t = DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
        by_depth[d] = float((t.predict(Xte) == yte).mean())
    classes = [PHASES[c] for c in tree.classes_]
```

- Line 149: inputs are the 18 logged features, labels are the **policy's own actions**, so the tree models the agent, not good traffic control.
- Line 150: 70/30 random split over all rows, pooling all scenarios and all four junctions.
- Line 152: fidelity = tree-policy agreement on the held-out 30 %.
- Lines 153-156: the same fit for each depth gives the website's fidelity-versus-depth curve.
- Lines 158-167 export the rules (`export_text`) to `surrogate_rules_{method}.txt` and draw `surrogate_tree_{method}.png`.

### 6. Counterfactuals: lines 170-186

```python
def counterfactual(ctrl, agent, x, names, action):
    """Smallest single-feature change (among traffic features) that changes the decision."""
    f = policy_fn(ctrl, agent)
    best = None
    for j, nm in enumerate(names):
        if not (nm.startswith("queue_") or nm.startswith("wait_") or nm.startswith("nbr_queue_")):
            continue
        for v in np.linspace(0, 1, 41):
            x2 = x.copy(); x2[j] = v
            new = int(np.argmax(f(x2[None])[0]))
            if new != action and (best is None or abs(v - x[j]) < best["delta"]):
                best = {"feature": nm, "from": float(x[j]), "to": float(v), "delta": float(abs(v - x[j])), "new_action": PHASES[new]}
    if best:
        best["text"] = (f"If {describe(best['feature'], best['from'])} had instead been "
                        f"{describe(best['feature'], best['to']).split('≈')[-1].strip()}, the agent would have chosen "
                        f"{best['new_action']} instead of {PHASES[action]}.")
    return best
```

- Lines 175-176: only traffic features change. Phase, `can_switch` and `elapsed_green` are the controller's own state, and flipping one bit of the one-hot alone would be an invalid state.
- Line 177: 41 values, step 0.025 (about 0.45 vehicles per lane, or 3 s of wait).
- Lines 178-180: change one feature, ask the real policy, keep the candidate if the action changes and the change is smaller. With strict `<`, ties go to the earlier feature.
- Lines 182-185: the sentence template is "If [feature] had instead been [new value], the agent would have chosen [B] instead of [A]." `split('≈')[-1]` keeps just the new value and unit.
- `None` means no single change flips the decision: the decision is robust.

### 7. The full explanation: lines 190-206 (`explain_decision`)

```python
def explain_decision(ctrl, env, ex, agent, x, phase_before=None):
    names = env.feature_names
    f = policy_fn(ctrl, agent)
    scores = f(x[None])[0]
    action = int(np.argmax(scores))
    _, vals = ex.explain(agent, x, action)
    top = np.argsort(-vals)[:3]
    reasons = [describe(names[i], x[i]) for i in top if vals[i] > 0]
    against = [describe(names[i], x[i]) for i in np.argsort(vals)[:2] if vals[i] < 0]
    keep = phase_before is not None and action == phase_before
    verb = f"KEEP {PHASES[action]}" if keep else f"SWITCH to {PHASES[action]}"
    text = f"Intersection {agent}: {verb}, mainly because " + "; ".join(reasons or ["no single dominant factor"])
    if against:
        text += f". Factors arguing against it: {'; '.join(against)}"
    return {"agent": agent, "action": action, "action_name": PHASES[action], "keep": bool(keep),
            "scores": [float(s) for s in scores], "shap": {names[i]: float(vals[i]) for i in range(len(names))},
            "text": text + ".", "counterfactual": counterfactual(ctrl, agent, x, names, action)}
```

- Lines 193-195: scores, greedy action (what the deterministic controller does), and its SHAP values.
- Lines 196-198: the three largest values, if positive, are reasons; the two most negative are counter-arguments.
- Lines 199-200: KEEP if the action equals the previous green phase, else SWITCH.
- Lines 201-203: template "Intersection [id]: SWITCH to [phase], mainly because [r1]; [r2]; [r3]. Factors arguing against it: [a1]; [a2]." With no positive feature it honestly says "no single dominant factor".
- Lines 204-206: one dictionary (scores, all SHAP values, text, counterfactual), also sent to the website.

### 8. Sanity checks and orchestration

`flip_analysis` (lines 210-218) sorts each junction's decisions by time and counts `switch_requests` (consecutive decisions with a different requested phase; "request" because SUMO-RL ignores a change before minimum green plus yellow) and `quick_flips` (`acts[i] == acts[i - 2] != acts[i - 1]`). In `run_all` (lines 222-252), agreement is `(df.action == df.actuated_action).mean()` over all scenarios, while flips and examples use only the requested scenario (`peak` by default). For MAPPO and IDQN, `run_all` saves `decisions_{method}.csv`, runs global SHAP and the surrogate, samples **3 switches and 2 keeps** (`random_state=0`), explains each, draws `shap_local_{method}_{k}.png`, and writes `xai_report.json`; `write_markdown` makes `xai_results.md`. `main.py explain` calls `run_all(scenario, seed)` with defaults `peak` and 2000.

`demo` (`main.py demo`, defaults MAPPO, peak, seed 3000, 40 steps) collects 600 s at seed 3001 only as background, then runs at seed 3000 and prints an explanation and a what-if for each switch with `time_since_last_phase_change >= 13` (10 s minimum green + 3 s yellow), so only switches that really happen.

### 9. Backend: `traffic_rl/server/api.py`, lines 191-205

```python
@app.post("/api/explain")
def api_explain(r: ExplainRequest):
    if r.method not in ("IDQN", "MAPPO", "MAPPO-noComm"):
        raise HTTPException(400, "explanations exist only for the learning agents")
    with LOCK:
        e = env()
        if r.agent not in e.agent_ids or len(r.obs) != e.obs_dim:
            raise HTTPException(400, f"agent must be one of {e.agent_ids} and obs must have {e.obs_dim} values")
        x = np.clip(np.asarray(r.obs, np.float32), 0, 1)
        ctrl = controller(r.method)
        if not r.shap:  # fast path for the what-if sliders
            scores = policy_fn(ctrl, r.agent)(x[None])[0]
            return clean({"action": int(np.argmax(scores)), "action_name": PHASES[int(np.argmax(scores))],
                          "scores": scores.tolist()})
        return clean(explain_decision(ctrl, e, explainer(r.method), r.agent, x, r.phase_before))
```

- Only learning controllers have a policy to explain. The observation must have 18 values and is clipped to [0, 1], the training range.
- `shap: false`: one forward pass, 4 scores back. This makes the sliders live.
- `shap: true`: full `explain_decision`. `explainer(method)` (lines 46-56) builds one `ShapExplainer` per method from 300 rows of `decisions_{method}.csv`, or from a short peak run if none exists.
- In `simulate` (lines 111-113) every RL switch gets an `explanation`; the Simulator page shows the latest one with your `ShapBars`.

### 10. Website: `web/src/app/explain/page.tsx`, lines 166-189 (What-if lab)

```tsx
  const sliders = featureNames.filter((f) => f.startsWith("queue_") || f.startsWith("wait_") || f.startsWith("nbr_queue_") || f === "elapsed_green");
  const vector = useMemo(
    () =>
      featureNames.map((f) => {
        if (f.startsWith("phase_")) return ["phase_NS_through", "phase_NS_left", "phase_EW_through", "phase_EW_left"].indexOf(f) === phase ? 1 : 0;
        if (f === "can_switch") return 1;
        return x[f] ?? 0;
      }),
    [featureNames, x, phase],
  );

  useEffect(() => {
    if (!live) return;
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      explain(method, agent, vector, false)
        .then((r) => {
          setScores(r.scores);
          setErr(null);
        })
        .catch((e) => setErr(String(e)));
    }, 120);
    setFull(null);
  }, [vector, method, agent, live]);
```

- Line 166: sliders for traffic features and elapsed green (all start at 0.2).
- Lines 167-175: the 18-value observation is rebuilt with a valid one-hot phase and `can_switch` fixed to 1.
- Lines 177-189: after a 120 ms debounce, call `/api/explain` with `shap=false` (in the current source, offline the call runs the exported policy in the browser instead, via `explainOffline` in `web/src/lib/policy.ts`); scores appear as bars (probabilities for MAPPO, min-max scaled Q-values for IDQN). A stale full explanation is cleared.
- "Explain this decision" calls the same endpoint with `shap=true` and shows text, `ShapBars` and counterfactual.

The rest of the page: a MAPPO/IDQN toggle, four tiles (fidelity, agreement, most influential input, total quick flips), the global SHAP chart (top 10), the fidelity-versus-depth chart, example cards with text, bars, the actuated choice and the counterfactual, and the surrogate rules.

### 11. `web/src/components/shap-bars.tsx`, lines 7-16

```tsx
export function ShapBars({ shap, top = 7, values }: { shap: Record<string, number>; top?: number; values?: Record<string, number> }) {
  const items = Object.entries(shap)
    .filter(([, v]) => Math.abs(v) > 1e-6)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, top);
  const max = Math.max(...items.map(([, v]) => Math.abs(v)), 1e-6);
  if (!items.length) return <p className="text-sm text-muted">No feature had a measurable effect.</p>;
  return (
    <ul className="flex flex-col gap-2">
      {items.map(([k, v], i) => (
```

Zero features are dropped, the rest sorted by size, top N kept; if nothing is left the card says so. Each bar is `|v| / max` of half the row, green to the right (supports the action), red to the left (against). It is the web version of `plot_local`.

## Design decisions and rejected alternatives

| Decision | Why | Rejected alternative |
|---|---|---|
| KernelSHAP, model-agnostic | One code path for IDQN and MAPPO through `policy_fn`, including `LocalView` slicing and softmax. 18 features and a small MLP keep the cost acceptable. | DeepSHAP / GradientSHAP: faster, but need each network's PyTorch internals and approximation rules. TreeSHAP: trees only. Exact Shapley: 2^18 coalitions. |
| SHAP, not LIME | Shapley guarantees; KernelSHAP is LIME with the one kernel that yields Shapley values. | LIME: arbitrary kernel width, unstable, no efficiency. |
| No gradients or saliency | Gradients measure sensitivity, not contribution against a reference, and saturate. | Saliency, Integrated Gradients (need gradients and a baseline). |
| No attention | Our networks are MLPs; attention weights are not faithful explanations on their own. | Adding attention would change the agent. |
| k-means background of 15 | 20 times cheaper than 300 states, keeps the data's shape. | Full background (too slow live); all-zero baseline (an empty road is not average). |
| Probability (MAPPO), chosen Q (IDQN) | The scores the controllers take the argmax of. | Logits; all four outputs. |
| Depth 4, `min_samples_leaf=20` | At most 16 readable rules, with measured fidelity. | Deeper trees (unreadable), linear surrogates (no IF-AND rules). |
| Single-feature grid counterfactual | Simple, exact to the grid, one sentence, uses the real policy. | Optimised multi-feature counterfactuals (need plausibility constraints). |
| Logged real decisions, fixed seed 2000 | The rubric asks for actual decisions; outside the training seeds and the evaluation seeds 1000-1002; reproducible. | Synthetic states only (the What-if lab is the extra). |

## Connections to neighbouring members

- **Member 1 (environment):** feature names, order and normalisation (queue / lane capacity, wait / `WAIT_NORM = 120`, green / `GREEN_NORM = 60`). `describe` inverts them, so a changed normalisation would print wrong units.
- **Member 2 (IDQN):** `q_values(agent_id, obs_batch)` in `agents/dqn.py`, lines 120-123. One network per junction, 14 inputs.
- **Member 3 (MAPPO):** `action_probs(agent_id, obs_batch)` in `agents/ppo.py`, lines 75-81: softmax of the shared actor with an agent one-hot, which is why explainers are cached per agent.
- **Member 4 (coordination, baselines, simulator):** `Actuated` is your trust reference. Global SHAP on `nbr_queue_*` shows whether MAPPO really uses communication; in our run these four features rank last of MAPPO's 18 (about 0.002 to 0.005 against 0.125 for the top), so SHAP gives no evidence that MAPPO relies on the message. The Simulator page shows your switch explanations.
- **Member 5 (evaluation, CLI, backend):** `load_controller`, `LocalView`, `N_LOCAL`, `RESULTS` from `evaluation/evaluate.py`; `main.py explain` and `demo`; `/api/explain` and `/api/simulate`; `export.py` copies your PNGs to the static site.

## Results

**Global SHAP plot:** each bar is a feature's mean absolute SHAP over 120 real decisions; longer means it moves the chosen action's probability (MAPPO) or Q-value (IDQN) more, but says nothing about direction.

**Surrogate tree:** from the root, go left when the feature is at or below the threshold; each leaf names the predicted action and the share of decisions reaching it, and the title gives the fidelity, which says how far the rules can be trusted.

**Example explanation:** the sentence names keep or switch, the strongest features for and against in physical units, the counterfactual names the one change that flips it, and "actuated would choose" shows whether a classic controller agrees.

![](code/results/xai/shap_global_MAPPO.png)

![](code/results/xai/surrogate_tree_MAPPO.png)

{{file:code/results/xai/xai_results.md}}

{{file:code/results/results_snapshot.md}}

<div class="pagebreak"></div>

## Discussion questions with model answers

<div class="qa" markdown="1"><p class="q">Which XAI methods did you implement, and does that meet "at least two XAI methods"?</p><div class="a" markdown="1">Three, plus text and two sanity checks: SHAP (local and global attributions), a depth-4 surrogate tree (global rules with measured fidelity), and counterfactuals (smallest single-feature change that flips a decision). They answer different questions: why, which rules, and what would change it. All are in `traffic_rl/xai/explain.py`.</div></div>

<div class="qa" markdown="1"><p class="q">How do you show you explain actual agent decisions?</p><div class="a" markdown="1">`collect` logs every decision of the trained controller on all four scenarios into `decisions_{method}.csv`. Global SHAP explains the logged action of 120 rows, the tree learns the logged actions, and the five example cards are real switch and keep decisions from the peak run. On the website, `/api/simulate` explains every real switch. Only the What-if lab uses synthetic states.</div></div>

<div class="qa" markdown="1"><p class="q">Say the Shapley formula in words.</p><div class="a" markdown="1">For feature i, take every coalition S of the other features and compute how much the expected output rises when i joins S. Average these gains with weight |S|! (M minus |S| minus 1)! over M!, the share of joining orders in which exactly S comes before i. The result is i's average marginal contribution.</div></div>

<div class="qa" markdown="1"><p class="q">What is efficiency and why does it help you?</p><div class="a" markdown="1">The SHAP values plus the base value add up exactly to the output. If the chosen phase is 0.3 more probable than on average, the bars split exactly 0.3. Nothing is hidden, so a reader can say which features explain the gap.</div></div>

<div class="qa" markdown="1"><p class="q">Give an example of the dummy property in your project.</p><div class="a" markdown="1">IDQN sees only 14 local features; `policy_fn` cuts the 4 neighbour features before the network. They never change the output, so their true SHAP is zero. KernelSHAP's sampled estimate still gives them small values (0.009 to 0.020, against 3.07 for `queue_W`), so they appear as the shortest bars in the IDQN plot instead of being dropped; that residue is estimation noise.</div></div>

<div class="qa" markdown="1"><p class="q">How does KernelSHAP approximate Shapley values?</p><div class="a" markdown="1">It samples coalitions as binary vectors (1 = from the state, 0 = from the background), evaluates the model on the mixed inputs, and fits a linear model with weighted least squares, using the Shapley kernel (M minus 1) / [C(M,|z|) |z| (M minus |z|)]. With this weight the coefficients equal the Shapley values. We use 300 samples locally and 200 per decision globally.</div></div>

<div class="qa" markdown="1"><p class="q">What does the background do, and why k-means with 15 centres?</p><div class="a" markdown="1">It defines the "average" state: the base value is the mean output over it, and missing features are filled from it. We take 300 real logged states and compress them with `shap.kmeans` to 15 weighted centres. Cost scales with samples times background size, so this is 20 times cheaper, which matters for the live website, while keeping the data's shape.</div></div>

<div class="qa" markdown="1"><p class="q">Which number do you explain for each algorithm?</p><div class="a" markdown="1">MAPPO: the softmax probability of the chosen phase, from `action_probs`, not the logit. IDQN: the Q-value of the chosen phase, from `q_values`. `ShapExplainer.explain` keeps that column of the four outputs.</div></div>

<div class="qa" markdown="1"><p class="q">Is a negative SHAP value on an IDQN Q-value always an argument against the action?</p><div class="a" markdown="1">No. IDQN takes the argmax, so only differences between Q-values decide. A long queue lowers every action's expected return, so it can push the chosen Q-value down while pushing the others down more. The counterfactual and the raw scores speak about the decision itself. For MAPPO the softmax already makes the actions compete.</div></div>

<div class="qa" markdown="1"><p class="q">Local versus global SHAP in your code?</p><div class="a" markdown="1">Local is one 18-value vector for one decision, drawn by `plot_local` and `ShapBars`. Global, in `shap_global`, is the mean absolute SHAP over 120 random logged decisions. The absolute value prevents positive and negative effects from cancelling. Global shows which features matter; local shows the direction.</div></div>

<div class="qa" markdown="1"><p class="q">Why is the explainer cached per agent?</p><div class="a" markdown="1">Each agent is a different function: IDQN has one network per junction, and MAPPO's shared actor adds an agent one-hot, so the same state can give different actions at J1 and J6. Building a KernelExplainer evaluates the base value on the background, so caching avoids repeating that for every decision.</div></div>

<div class="qa" markdown="1"><p class="q">What is a surrogate, and what is fidelity?</p><div class="a" markdown="1">A simple model trained to imitate the complex one. Our tree takes the 18 logged features and predicts the policy's chosen action. Fidelity is the share of the held-out 30 % of decisions where tree and policy choose the same action, so it says how far the rules describe the agent.</div></div>

<div class="qa" markdown="1"><p class="q">Why fidelity and not accuracy?</p><div class="a" markdown="1">There is no ground-truth correct phase; the target is the agent's behaviour. A tree that made better decisions than the agent would be a worse explanation, because it would describe a different controller.</div></div>

<div class="qa" markdown="1"><p class="q">Explain the depth trade-off.</p><div class="a" markdown="1">A depth-d tree has up to 2 to the d leaves. Deeper trees copy the policy better but a depth-8 tree can have 256 rules nobody can read; depth 1 is readable but crude. We compute fidelity for depths 1 to 8, show the curve, and present depth 4 (at most 16 rules). `min_samples_leaf=20` prevents leaves that memorise a few states.</div></div>

<div class="qa" markdown="1"><p class="q">Is the surrogate tree the policy?</p><div class="a" markdown="1">No. Where it disagrees (one minus fidelity) its rules are wrong about the agent. It is one tree pooled over four junctions whose policies differ. It can even split on features the policy never sees: the IDQN tree gets the neighbour queues and may use them as a proxy for local traffic. So we always show the rules with the fidelity next to them: 70.5% for MAPPO and 59.8% for IDQN at depth 4, so the rules are wrong about the agent on about 30% and 40% of held-out decisions.</div></div>

<div class="qa" markdown="1"><p class="q">Is your held-out fidelity fully independent?</p><div class="a" markdown="1">Not fully. `train_test_split` splits rows at random, and consecutive 5 s decisions are very similar, so test rows have near-twins in training. It is measured on held-out decisions, not held-out episodes, and may be a little optimistic. Holding out a whole scenario or seed would be stricter.</div></div>

<div class="qa" markdown="1"><p class="q">How does the counterfactual search work?</p><div class="a" markdown="1">For each queue, wait and neighbour-queue feature, we try 41 values from 0 to 1 with everything else fixed and ask the real policy for its argmax. Among values that change the action, we keep the closest to the original. The sentence reads "If [feature] had instead been [value], the agent would have chosen [B] instead of [A]". No result means no single change flips the decision.</div></div>

<div class="qa" markdown="1"><p class="q">Why single-feature, minimal changes?</p><div class="a" markdown="1">Good counterfactuals are sparse and close to the real state. One feature gives one sentence a person can check against the road. The search is exact up to the 0.025 grid step and cheap: at most 12 features times 41 forward passes. Multi-feature counterfactuals need an optimiser and plausibility constraints.</div></div>

<div class="qa" markdown="1"><p class="q">What are the limits of your counterfactuals?</p><div class="a" markdown="1">Correlated features: moving a queue while its wait stays fixed may describe a state that never happens, and some combinations are impossible, like a full lane with zero wait. Distances are in normalised units, so 0.1 of queue (about 1.8 vehicles) equals 0.1 of wait (12 s). Phase, `can_switch` and elapsed green are never changed.</div></div>

<div class="qa" markdown="1"><p class="q">How is the sentence built, and where does 17.9 come from?</p><div class="a" markdown="1">`describe` converts features to units: queue times 17.9 vehicles per lane (a 134 m lane over 7.5 m per stopped car), wait times 120 s, green times 60 s, words for `can_switch` and phase. `explain_decision` says KEEP or SWITCH, lists the three largest positive SHAP features as reasons and the two most negative as counter-arguments, and adds the counterfactual.</div></div>

<div class="qa" markdown="1"><p class="q">What does agreement with actuated tell you, and what not?</p><div class="a" markdown="1">At each logged step the actuated controller is asked what it would do, without controlling. Agreement shows how much learned behaviour matches classic logic. Ours is low, 30.7% for MAPPO and 28.7% for IDQN, so both agents mostly decide differently from Actuated. It is not a performance score: disagreement may be where the agent is better (both learners beat Actuated in peak and incident) or worse (Actuated is best in off_peak). The cards show the actuated choice so each disagreement can be judged.</div></div>

<div class="qa" markdown="1"><p class="q">What is a quick flip and why count it?</p><div class="a" markdown="1">The pattern A, B, A in three consecutive 5 s decisions of one junction. Each executed switch costs 3 s of yellow, so flipping wastes green; it is a known failure mode. The reward has no explicit switching penalty, so this check shows whether the agent learned not to oscillate. We count it per junction on the peak run. There MAPPO made 22 to 50 quick flips per junction (138 in total) and IDQN 80 to 120 (418 in total), so IDQN oscillates clearly more.</div></div>

<div class="qa" markdown="1"><p class="q">Why KernelSHAP and not DeepSHAP or GradientSHAP?</p><div class="a" markdown="1">KernelSHAP needs only a function. `policy_fn` hides that IDQN sits in `LocalView` with 14 inputs while MAPPO adds an agent one-hot and a softmax, so one explainer serves both. DeepSHAP and GradientSHAP are faster but need the PyTorch modules and approximation rules. Our cost is fine: 18 features, a small MLP, about 300 times 15 evaluations per decision.</div></div>

<div class="qa" markdown="1"><p class="q">Why not LIME?</p><div class="a" markdown="1">LIME also fits a local linear model on perturbed samples, but its kernel and width are arbitrary, so results change with settings and between runs, and contributions need not add up to the output. KernelSHAP is LIME with the one kernel that gives Shapley values, so we keep the idea and gain the guarantees.</div></div>

<div class="qa" markdown="1"><p class="q">Why not saliency maps or attention?</p><div class="a" markdown="1">A gradient measures sensitivity to a tiny change, not contribution against a reference, and saturates in flat ReLU and softmax regions; it also needs network internals. Our networks are plain MLPs without attention, and attention weights alone are not faithful explanations. Adding attention would change the agent we want to explain.</div></div>

<div class="qa" markdown="1"><p class="q">What is the main faithfulness problem of SHAP with your features?</p><div class="a" markdown="1">KernelSHAP fills missing features from the background independently. Our features are correlated: queue and wait of one approach move together, and the four phase features form a one-hot. Mixing them creates states that never occur, like two phases green or a long queue with no wait, and the model's output there means little. So SHAP explains the model's behaviour, not causal effects in traffic.</div></div>

<div class="qa" markdown="1"><p class="q">How does the What-if lab work?</p><div class="a" markdown="1">It rebuilds an 18-value observation from sliders, a valid one-hot phase and `can_switch` set to 1. After a 120 ms debounce it posts to `/api/explain` with `shap: false`: one forward pass returns 4 scores, so bars move while you drag. Full SHAP plus counterfactual is slower, so it runs only on "Explain this decision".</div></div>

<div class="qa" markdown="1"><p class="q">How do your methods improve interpretability, transparency and trustworthiness?</p><div class="a" markdown="1">Interpretability: rules and sentences explain the policy without weights. Transparency: global SHAP shows which inputs the agent uses, for example that MAPPO barely uses the neighbour queues (they rank last); local SHAP shows the inputs behind each decision. Trustworthiness: fidelity bounds how far the rules are believed, counterfactuals show how stable a decision is, agreement compares with engineering practice, and flip analysis looks for a known failure.</div></div>

<div class="qa" markdown="1"><p class="q">How would your explanations reveal a bad policy?</p><div class="a" markdown="1">High SHAP on features that should not matter, rules with no traffic sense, counterfactuals where a tiny change of an irrelevant feature flips the decision, many quick flips, or low agreement with actuated in easy off-peak traffic. Each points to a learned shortcut. Honestly, our agents show two of these signs: agreement with actuated is only about 30% (we did not break it down by scenario), and IDQN makes many quick flips at peak. We treat them as open warnings, not as solved.</div></div>

<div class="qa" markdown="1"><p class="q">Why at most 10 non-zero SHAP features?</p><div class="a" markdown="1">We call `shap_values` without `l1_reg`, and in SHAP 0.54 the default is `num_features(10)`: a LARS path selects 10 features before the weighted regression. With 300 of 2^18 coalitions sampled, this reduces noise. The text uses only the top three anyway.</div></div>

<div class="qa" markdown="1"><p class="q">Why seed 2000, and is it unseen traffic?</p><div class="a" markdown="1">It is fixed for reproducibility. Training used the episode number as seed (0 to 99 for IDQN, 0 to 299 for MAPPO) and evaluation uses 1000 to 1002, so seed 2000 is outside both: the explained traffic is new to every agent.</div></div>

<div class="pagebreak"></div>

## Cheat sheet (one page)

<div class="grid2" markdown="1">
<div class="box key" markdown="1">

**Files**

- `traffic_rl/xai/explain.py`: everything XAI
- `main.py explain` (peak, seed 2000); `main.py demo` (MAPPO, peak, seed 3000, 40 steps)
- `server/api.py`: `POST /api/explain` (`shap:false` fast path); switch explanations in `/api/simulate`
- `web/src/app/explain/page.tsx`, `components/shap-bars.tsx`
- `code/results/xai/`: `decisions_{m}.csv`, `shap_global_{m}.png/.csv`, `shap_local_{m}_{k}.png`, `surrogate_rules_{m}.txt`, `surrogate_tree_{m}.png`, `xai_report.json`, `xai_results.md`

</div>
<div class="box key" markdown="1">

**SHAP**

- phi_i = sum over S of |S|!(M-|S|-1)!/M! x (v(S+i) - v(S))
- Efficiency, symmetry, dummy, additivity
- Kernel: (M-1)/[C(M,|z|) |z| (M-|z|)], weighted least squares
- Background: 300 logged states, `shap.kmeans` to 15
- 300 samples local, 200 global, 120 decisions, mean |SHAP|
- MAPPO: chosen-action probability. IDQN: chosen Q-value
- Default `l1_reg`: at most 10 non-zero features

</div>
<div class="box key" markdown="1">

**Surrogate and counterfactual**

- Tree on 18 features, label = policy action, depth 4, `min_samples_leaf=20`
- 70/30 split, fidelity = agreement on held-out 30 %
- Depths 1, 2, 3, 4, 5, 6, 8
- Counterfactual: queue, wait, nbr_queue; 41 values in [0,1]; one feature; smallest change that flips the argmax

</div>
<div class="box key" markdown="1">

**Text and checks**

- `describe`: queue x 17.9 veh/lane, wait x 120 s, green x 60 s
- KEEP or SWITCH; top 3 positive; 2 most negative; counterfactual
- Agreement = share equal to actuated's choice (all scenarios)
- Quick flip = A, B, A in 3 decisions (peak, per junction)
- 5 example cards: 3 switches + 2 keeps

</div>
</div>

<div class="box warn" markdown="1">

**Caveats to say first:** SHAP fills features independently, so correlated features (queue and wait, the phase one-hot) create unrealistic states; IDQN Q-value SHAP is not "for or against" the decision; the surrogate is not the policy (pooled over junctions, may use proxies, fidelity below 100 %, random row split); counterfactuals ignore correlations and treat normalised units as equal.

</div>

<div class="box ok" markdown="1">

**Rubric:** "At least two XAI methods": SHAP, surrogate tree, counterfactuals (plus text). "Explanations of actual agent decisions": `decisions_*.csv`, SHAP of logged actions, 5 example cards in `xai_report.json` and the report, switch explanations on the Simulator page.

</div>
