# Domain Docs

Before exploring, read `GLOSSARY.md` at the repo root and relevant decisions in `docs/adr/`. If a `GLOSSARY-MAP.md` exists, read each glossary it points to that is relevant to the topic. If these files don't exist, proceed silently; don't suggest creating them upfront.

Use the glossary's vocabulary in issue titles, refactor proposals, hypotheses, and test names. If a needed concept is missing, note it for domain modeling. If work conflicts with an ADR, call out the conflict explicitly.

Search source code with the built-in `grep` tool (it honors `.gitignore`); avoid shell `grep -R .`, which scans local artifacts under `research/`, `data/`, `.venv/`, and `frontend/node_modules/`.
