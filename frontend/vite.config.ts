import { defineConfig } from "vitest/config";

export default defineConfig({
  // The site is served from https://dkirkby.github.io/attention/; every fetch
  // goes through import.meta.env.BASE_URL (src/model/snapshot.ts).
  base: "/attention/",
  test: {
    // Node: the tests here are numerical and read the snapshot off disk.
    environment: "node",
  },
});
