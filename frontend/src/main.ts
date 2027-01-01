// Entry: load and validate the snapshot, then build the shell around one
// session state kept in step with the URL hash.

import "./styles.css";
import { loadSnapshot } from "./model/snapshot";
import type { Domain } from "./model/types";
import { DOMAIN_IDS, formatHash, parseHash, Store, type Bounds, type DomainId } from "./state";
import { mountAct1 } from "./view/act1";
import { mountAct2 } from "./view/act2";
import { mountAct3 } from "./view/act3";
import { mountActs } from "./view/acts";
import { buildShell } from "./view/shell";
import { Stream } from "./view/stream";

const root = document.getElementById("app")!;

loadSnapshot()
  .then(({ domains }) => {
    const byId = new Map<string, Domain>(domains.map((d) => [d.id, d]));
    const per = <T>(f: (d: Domain) => T) =>
      Object.fromEntries(DOMAIN_IDS.map((id) => [id, f(byId.get(id)!)])) as Record<DomainId, T>;
    const bounds: Bounds = { examples: per((d) => d.examples.length), tokens: per((d) => d.n), aims: per((d) => d.examples.map((ex) => ex.others.map((o) => o.target))) };

    const store = new Store(parseHash(location.hash, bounds));
    const shell = buildShell(store, byId);
    const stream = new Stream(store, byId);
    const bodies = mountActs(shell, stream, store);
    mountAct1(bodies[1][1], bodies[1][2], store, byId, stream);
    mountAct2(bodies[2], store, byId, stream);
    mountAct3(bodies[3], store, byId, stream);
    root.replaceWith(shell.el);

    // The hash follows the state without adding history entries (a lecture
    // clicks a lot); a pasted or edited hash sets the state.
    const write = () => {
      const want = formatHash(store.get());
      if (location.hash !== want) history.replaceState(null, "", want);
    };
    store.subscribe(write);
    write();
    addEventListener("hashchange", () => store.set(parseHash(location.hash, bounds), "hash"));
  })
  .catch((err: unknown) => {
    root.textContent = `Could not load the snapshot: ${String(err)}`;
  });
