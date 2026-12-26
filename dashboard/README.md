# VISD27 dashboard

React + TypeScript + Vite operator UI. The FastAPI backend (`ui/server.py`) serves the production build from `dist/`.

```bash
npm ci
npm run build     # production build into dist/ (served by python ui/server.py)
npm run dev       # dev server on http://localhost:5173, proxies /api to :8000
npm run lint      # oxlint
```

| Path | Purpose |
|---|---|
| `src/App.tsx` | Shell, tabs, status polling |
| `src/api.ts` | Typed client for the backend API |
| `src/components/Try.tsx`, `src/components/try/*` | Try tab: clip list, stage/player, run bar, events, results |
| `src/components/Benchmarks.tsx` | Saved benchmark results and benchmark runs |
| `src/components/HardNegatives.tsx` | Hard-negative review and site context |
| `src/index.css` | Theme: Inter + JetBrains Mono, slate/indigo palette; red = relay alarm, amber = pre-alarm |
