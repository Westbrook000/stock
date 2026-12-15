# React TypeScript Frontend and OpenAPI Contract

We are replacing the hand-written static HTML/CSS/vanilla JS UI with a decoupled `frontend` workspace built on React, TypeScript, Vite, Tailwind CSS, TanStack Query, React Router, and ECharts, consuming typed clients generated from FastAPI's Pydantic v2 OpenAPI schema. In local production mode, FastAPI serves the built static assets directly so the workbench remains a single-command local launch.

## Considered Options

- **Keep vanilla JS with incremental cleanup**: Rejected because the lack of static types, component boundaries, and URL-synced state makes UI changes error-prone as scan, pattern evidence, and backtest views grow.
- **Vue 3 or Svelte 5**: Rejected in favor of React + TypeScript due to stronger ecosystem tooling, OpenAPI codegen integration, and consistent AI-assisted maintainability.
- **Server-rendered templates with HTMX**: Rejected because interactive K-line zooming, pattern overlay geometry, thumbnail rendering, and background job polling require rich client-side state.

## Consequences

- Existing static ECharts geometry mapping and evidence formatting logic must be ported to pure TypeScript modules and verified with Vitest before retiring the legacy JS files.
- Full-stack verification must run both Python gates (`ruff`, `pyright`, `pytest`) and frontend gates (`tsc --noEmit`, `vitest`, `vite build`).
