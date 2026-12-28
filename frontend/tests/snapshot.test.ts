// The committed snapshot passes the same validation the app runs, and its
// files match the manifest's hashes.
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { validateDomain } from "../src/model/snapshot";
import { domains, manifest, readBytes } from "./load";

describe("snapshot", () => {
  it("lists the three domains", () => expect(manifest.domains).toEqual(["audio", "image", "text"]));
  it.each(domains.map((d) => [d.id, d] as const))("%s validates", (_, dom) => expect(validateDomain(dom)).toEqual([]));
  it("every file matches its SHA-256", () => {
    for (const [rel, sha] of Object.entries(manifest.files)) {
      expect(createHash("sha256").update(readBytes(`public/data/${rel}`)).digest("hex"), rel).toBe(sha);
    }
  });
});
