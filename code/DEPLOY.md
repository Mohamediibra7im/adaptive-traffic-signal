# Deploying SignalMind

The project has two parts that deploy to different places:

| Part | What it is | Where it runs |
|---|---|---|
| Website (`code/web`) | Next.js app. Works on its own in **replay mode**, using the pre-computed runs in `web/public/data` | **Vercel** (recommended, free) |
| Backend (`code/`, `Dockerfile`) | FastAPI + SUMO + the trained agents. Runs **new** simulations and the live what-if lab | **Hugging Face Spaces** (free, Docker), or Render / Railway / Fly.io |

The website alone is enough to show everything: the simulator replays, results, explanations, team page and share images. The backend is optional. It adds live simulations with any seed and duration, plus the interactive what-if sliders. Vercel cannot run SUMO (its functions are short-lived and serverless), so the backend needs a container host.

## Before deploying

Export the final data once training, evaluation and XAI are done, so the website ships the real numbers:

```bash
cd code
python main.py export-web
```

## 1. Website on Vercel

**Through the dashboard (easiest):**

1. Push the project to a GitHub repository.
2. On vercel.com, choose *Add New, Project* and import the repository.
3. Set **Root Directory** to `code/web`. Vercel detects Next.js and pnpm automatically.
4. Optional environment variables:
   - `NEXT_PUBLIC_SITE_URL`: your final domain, e.g. `https://signalmind.vercel.app`. Vercel's production domain is used if this is not set.
   - `NEXT_PUBLIC_API_URL`: the backend URL from step 2. Leave it unset for replay-only mode.
5. Deploy.

**Or from the terminal:**

```bash
cd code/web
npx vercel        # first time: log in and link the project
npx vercel --prod
```

### What is generated for SEO and sharing

- Page titles and descriptions per route, canonical URLs, Open Graph and Twitter cards.
- Share images generated on request by `opengraph-image.tsx`:
  - the home, simulator and team pages draw the real junction layout from `meta.json`;
  - the results page shows the measured waiting time of every controller from `results.json`;
  - the explainability page shows MAPPO's top SHAP features.

  Re-export the data and redeploy, and the share cards update with it.
- `icon.svg` (favicon), `apple-icon` (home-screen icon), `manifest.webmanifest`, `robots.txt`, `sitemap.xml`, and JSON-LD structured data.

To check the share cards after deploying, paste the URL into opengraph.xyz, or into a LinkedIn or X post preview.

## 2. Backend on Hugging Face Spaces (optional)

1. Create a new Space on huggingface.co and pick the **Docker** SDK (blank template).
2. Copy these items from `code/` into the Space repository: `Dockerfile`, `requirements.txt`, `main.py`, `traffic_rl/`, `models/` and `results/`. Then push. The Space builds the image and serves on port 7860.
3. The Space URL looks like `https://<user>-<space>.hf.space`. Check that `https://<user>-<space>.hf.space/api/health` returns `{"ok": true}`.
4. In Vercel, set `NEXT_PUBLIC_API_URL` to that URL and redeploy. The badge in the nav changes from **Replay mode** to **Live SUMO**.

Free Spaces sleep after a period without visits. The first request then takes about a minute while the container wakes up, and in the meantime the site keeps working in replay mode.

**Other container hosts:** the same `Dockerfile` runs on Render, Railway or Fly.io. Set the `PORT` variable if the host requires a different port. The image needs about 1 GB of RAM (PyTorch plus SUMO), so very small free instances may be too tight.

## Running everything locally

```bash
cd code && python main.py serve            # backend on http://localhost:8000
cd code/web && pnpm install && pnpm dev    # website on http://localhost:3000
```
