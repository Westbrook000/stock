# Issue tracker: Local Markdown

Issues and specs for this repo live as markdown files in `.scratch/`.

## Conventions
- One feature per directory: `.scratch/<feature-slug>/`
- The spec is `.scratch/<feature-slug>/spec.md`
- Implementation issues are one file per ticket at `.scratch/<feature-slug>/issues/<NN>-<slug>.md`, numbered from `01`, never a single combined tickets file
- Triage state is recorded as a `Status:` line near the top of each issue file
- Comments and conversation history append to the bottom under `## Comments`

## When a skill says "publish to the issue tracker"
Create a new file under `.scratch/<feature-slug>/`.

## When a skill says "fetch the relevant ticket"
Read the file at the referenced path.

## Wayfinding operations
- Map: `.scratch/<effort>/map.md`
- Child ticket: `.scratch/<effort>/issues/NN-<slug>.md`
- Blocking: `Blocked by: NN, NN`; a ticket is unblocked when every listed file is resolved
- Claim: set `Status: claimed` before work
- Resolve: append an `## Answer`, set `Status: resolved`, and update the map
