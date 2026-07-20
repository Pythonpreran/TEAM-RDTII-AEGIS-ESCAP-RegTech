# RDTII-AEGIS Audit UI

React 18 + TypeScript + TailwindCSS frontend for the human-in-the-loop audit
interface. Reviewers inspect each finding side-by-side with its source evidence
and approve / reject / flag / edit it, with a mandatory sign-off gate before
export (Requirement 10).

## Toolchain

- **Vite** — dev server and build.
- **Vitest** — test runner.
- **fast-check** — property-based testing for the pure audit view-model
  (design Property 34).

## Commands

```bash
npm install        # install dependencies
npm run dev        # start the dev server on :3000
npm run build      # type-check and produce a production build
npm test           # run the test suite once
```
