/* Minimal ESLint config for the RDTII-AEGIS Audit UI. */
module.exports = {
  root: true,
  env: { browser: true, es2020: true, node: true },
  parserOptions: { ecmaVersion: "latest", sourceType: "module" },
  ignorePatterns: ["dist", "node_modules"],
};
