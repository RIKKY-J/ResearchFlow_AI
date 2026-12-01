# ResearchFlow-AI Frontend

React + TypeScript + Vite SPA dashboard for **ResearchFlow-AI**, visualizing the 7-node LangGraph research pipeline in real time and rendering citation-verified research reports.

## Local Development

```bash
cd frontend
npm install
cp .env.example .env.local
# Set VITE_API_BASE_URL=http://localhost:8000 in .env.local
npm run dev
```

Build for production:

```bash
npm run build
```

## Environment Variables

| Variable | Description | Default |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | Base URL of the FastAPI backend (Render or local) | `http://localhost:8000` |

## Vercel Deployment

- **Root Directory:** `frontend`
- **Framework Preset:** `Vite`
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **SPA Routing:** Configured via [`vercel.json`](vercel.json) (`/(.*)` → `/index.html`).
- **Environment Variable:** Set `VITE_API_BASE_URL` to your Render backend URL.
