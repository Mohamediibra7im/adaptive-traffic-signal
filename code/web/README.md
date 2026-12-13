# SignalMind website

Next.js front end for the traffic-signal project: simulator, results, explainability and team pages.

```bash
pnpm install
pnpm dev        # http://localhost:3000
pnpm build      # production build (reads ../traffic_rl to prerender the code viewer)
```

Data comes from `public/data/`, written by `python main.py export-web` in the parent folder.
Without the Python backend the site replays pre-computed runs and runs the trained policies in the browser.
Set `NEXT_PUBLIC_API_URL` to a running `python main.py serve` to enable live SUMO runs.
