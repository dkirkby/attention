// The shell: title, the three Act tabs, the theme toggle, and the domain strip
// (domain, example, a one-line stream summary). It renders the state and sets
// it; it knows nothing about what the Acts draw.

import { currentExample } from "../model/target";
import type { Domain } from "../model/types";
import { ACTS, DOMAIN_IDS, type Act, type DomainId, type Store } from "../state";
import { h } from "./dom";
import { tokenName, tokenNouns } from "./tokens/names";

export const ACT_TITLES: Record<Act, string> = {
  1: "1 · Why attention?",
  2: "2 · The math",
  3: "3 · What is learned?",
};

/** The student guide, on GitHub where its links and math render. */
export const WALKTHROUGH_URL = "https://github.com/dkirkby/attention/blob/main/WALKTHROUGH.md";

/** The tool that comes before this one, opened where it turns this domain's tokens into vectors. */
export const tokensUrl = (domain: DomainId): string => `https://dkirkby.github.io/tokens/#act2/${domain}`;

const DOMAIN_LABELS: Record<DomainId, string> = { audio: "Audio", image: "Image", text: "Text" };

// ---- theme ------------------------------------------------------------------

type Theme = "light" | "dark";
const THEME_KEY = "attention-theme";

function systemTheme(): Theme {
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function storedTheme(): Theme | null {
  try {
    const t = localStorage.getItem(THEME_KEY);
    return t === "light" || t === "dark" ? t : null;
  } catch {
    return null;
  }
}

/** Follows the system until toggled; the toggle is remembered on this browser. */
function themeToggle(): HTMLButtonElement {
  const btn = h("button", { type: "button", class: "theme-toggle" });
  const current = (): Theme => (document.documentElement.dataset.theme as Theme | undefined) ?? systemTheme();
  const paint = () => {
    const t = current();
    btn.textContent = t === "dark" ? "☾ Dark" : "☀ Light";
    btn.setAttribute("aria-label", `Theme: ${t}. Switch to ${t === "dark" ? "light" : "dark"}.`);
  };
  const saved = storedTheme();
  if (saved) document.documentElement.dataset.theme = saved;
  btn.addEventListener("click", () => {
    const next: Theme = current() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      /* private mode: the toggle still works for this page */
    }
    paint();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
  paint();
  return btn;
}

// ---- shell ------------------------------------------------------------------

export interface Shell {
  el: HTMLElement;
  panels: Record<Act, HTMLElement>;
}

export function buildShell(store: Store, domains: Map<string, Domain>): Shell {
  const tabs = ACTS.map((a) =>
    h("button", { type: "button", role: "tab", id: `tab-act${a}`, "aria-controls": `act${a}`, class: "tab" }, ACT_TITLES[a]),
  );
  const tablist = h("nav", { class: "tabs", role: "tablist", "aria-label": "Acts" }, ...tabs);
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => store.set({ act: ACTS[i] }));
    t.addEventListener("keydown", (e) => {
      const k = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!k) return;
      e.preventDefault();
      const next = (i + k + ACTS.length) % ACTS.length;
      store.set({ act: ACTS[next] });
      tabs[next].focus();
    });
  });

  const header = h(
    "header",
    { class: "top" },
    h("div", { class: "brand" }, h("h1", {}, "Attention Explorer"), h("p", { class: "subtitle" }, "How a token gathers context from the others")),
    tablist,
    h(
      "div",
      { class: "top-tools" },
      h("a", { class: "guide-link", href: WALKTHROUGH_URL, target: "_blank", rel: "noopener" }, "Walkthrough ↗"),
      themeToggle(),
    ),
  );

  // domain strip
  const domainButtons = DOMAIN_IDS.map((id) =>
    h("button", { type: "button", class: "seg", "data-domain": id }, DOMAIN_LABELS[id]),
  );
  domainButtons.forEach((b, i) => b.addEventListener("click", () => store.set({ domain: DOMAIN_IDS[i] })));
  const prev = h("button", { type: "button", class: "step", "aria-label": "Previous example" }, "‹");
  const next = h("button", { type: "button", class: "step", "aria-label": "Next example" }, "›");
  const exLabel = h("span", { class: "example-label", "aria-live": "polite" });
  const summary = h("p", { class: "summary" });
  const n = (id: string) => domains.get(id)!.examples.length;
  prev.addEventListener("click", () => {
    const st = store.get();
    store.set({ example: (st.example - 1 + n(st.domain)) % n(st.domain) });
  });
  next.addEventListener("click", () => {
    const st = store.get();
    store.set({ example: (st.example + 1) % n(st.domain) });
  });
  const strip = h(
    "div",
    { class: "domain-strip" },
    h("div", { class: "seg-group", role: "group", "aria-label": "Domain" }, ...domainButtons),
    h("div", { class: "example-stepper", role: "group", "aria-label": "Example" }, prev, exLabel, next),
    summary,
  );

  const panels = {} as Record<Act, HTMLElement>;
  for (const a of ACTS) {
    panels[a] = h("section", { class: "act", role: "tabpanel", id: `act${a}`, "aria-labelledby": `tab-act${a}`, tabindex: 0 });
  }

  const el = h("main", { id: "app" }, header, strip, ...ACTS.map((a) => panels[a]));

  const render = () => {
    const st = store.get();
    tabs.forEach((t, i) => {
      const on = ACTS[i] === st.act;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
    });
    for (const a of ACTS) panels[a].hidden = a !== st.act;
    domainButtons.forEach((b, i) => b.setAttribute("aria-pressed", String(DOMAIN_IDS[i] === st.domain)));
    const dom = domains.get(st.domain)!;
    const ex = currentExample(dom, st);
    exLabel.textContent = `Example ${st.example + 1} of ${dom.examples.length}`;
    summary.textContent = `${dom.title}: ${dom.summary} · ${dom.n} ${tokenNouns(dom)} · d = ${dom.d} · target: ${tokenName(dom, ex, ex.target)}`;
  };
  store.subscribe(render);
  render();
  return { el, panels };
}
