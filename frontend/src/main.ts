// Stage 1 placeholder: proves the snapshot loads and validates through
// BASE_URL in dev and in the built site. Stage 2 replaces it with the shell.

import { attentionTrace } from "./model/attention";
import { loadSnapshot } from "./model/snapshot";

const app = document.getElementById("app")!;

loadSnapshot()
  .then(({ manifest, domains }) => {
    const rows = domains.map((dom) => {
      const ex = dom.examples[0];
      const tr = attentionTrace(dom.params.attention, ex.X, ex.target);
      const pred = dom.classes[tr.probs.indexOf(Math.max(...tr.probs))];
      return `<li><b>${dom.title}</b>: ${dom.n} tokens, d = ${dom.d}; example ${ex.id} → ${pred} (true: ${dom.classes[ex.label]})</li>`;
    });
    app.innerHTML = `<h1>Attention Explorer</h1><p>Snapshot schema ${manifest.schema_version}, torch ${manifest.torch}.</p><ul>${rows.join("")}</ul>`;
  })
  .catch((err: unknown) => {
    app.textContent = `Could not load the snapshot: ${String(err)}`;
  });
