const STYLES = `
  :host {
    display: block;
    min-width: 0;
    margin: 1.25em 0 1.5em;
    --m-card: #ffffff;
    --m-muted: #f7f8fa;
    --m-fg: var(--fg, #1f2430);
    --m-muted-fg: var(--muted, #5c6675);
    --m-border: var(--line, #dfe4ec);
    --m-accent: #2563eb;
    --m-teal: #0f766e;
    --m-amber: #c26d06;
    --m-font: var(--font-ui, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans CJK SC", sans-serif);
    --m-mono: var(--font-code, ui-monospace, SFMono-Regular, Menlo, Consolas, "Noto Sans Mono CJK SC", monospace);
  }
  :host([data-scheme="dark"]) {
    --m-card: #191c22;
    --m-muted: #20242c;
    --m-fg: var(--fg, #e3e7ef);
    --m-muted-fg: var(--muted, #9aa5b6);
    --m-border: var(--line, #2f3642);
    --m-accent: #60a5fa;
    --m-teal: #2dd4bf;
    --m-amber: #f59e0b;
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 640px) {
    .grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
  .card {
    background: var(--m-card);
    border: 1px solid var(--m-border);
    border-radius: 9px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    position: relative;
  }
  .card[data-tone="blue"] {
    border-top: 2px solid var(--m-accent);
  }
  .card[data-tone="teal"] {
    border-top: 2px solid var(--m-teal);
  }
  .card[data-tone="amber"] {
    border-top: 2px solid var(--m-amber);
  }
  .label {
    font: 500 11.5px/1.35 var(--m-font);
    color: var(--m-muted-fg);
  }
  .value {
    font: 650 18px/1.25 var(--m-mono);
    letter-spacing: -0.02em;
    color: var(--m-fg);
    font-variant-numeric: tabular-nums;
  }
  .sub {
    font: 400 11.5px/1.4 var(--m-font);
    color: var(--m-muted-fg);
  }
`;

export default class MetricGrid extends HTMLElement {
  static observedAttributes = ["notist-items"];
  #grid;
  #media;
  #observer;

  constructor() {
    super();
    const root = this.attachShadow({ mode: "open" });
    root.innerHTML = `<style>${STYLES}</style><div class="grid"></div>`;
    this.#grid = root.querySelector(".grid");
  }

  #syncTheme = () => {
    const view = this.ownerDocument.defaultView;
    const schemes = (view?.getComputedStyle(this).colorScheme ?? "").split(/\s+/);
    const hasDark = schemes.includes("dark");
    const hasLight = schemes.includes("light");
    const isDark = hasDark !== hasLight ? hasDark : Boolean(this.#media?.matches);
    this.dataset.scheme = isDark ? "dark" : "light";
  };

  #render() {
    this.#grid.replaceChildren();
    let items = [];
    try {
      const parsed = JSON.parse(this.getAttribute("notist-items") ?? "[]");
      if (Array.isArray(parsed)) items = parsed;
    } catch {
      return;
    }
    if (items.length === 4) {
      this.#grid.style.gridTemplateColumns = "repeat(2, minmax(0, 1fr))";
    } else {
      this.#grid.style.gridTemplateColumns = "";
    }
    for (const item of items) {
      if (!item || typeof item !== "object") continue;
      const card = document.createElement("div");
      card.className = "card";
      if (typeof item.tone === "string" && item.tone) {
        card.dataset.tone = item.tone;
      }
      const label = document.createElement("div");
      label.className = "label";
      label.textContent = String(item.label ?? "");
      const value = document.createElement("div");
      value.className = "value";
      value.textContent = String(item.value ?? "");
      const sub = document.createElement("div");
      sub.className = "sub";
      sub.textContent = String(item.sub ?? "");
      card.append(label, value, sub);
      this.#grid.append(card);
    }
  }

  connectedCallback() {
    const view = this.ownerDocument.defaultView;
    this.#media = view?.matchMedia?.("(prefers-color-scheme: dark)");
    this.#media?.addEventListener?.("change", this.#syncTheme);
    this.#observer = new MutationObserver(this.#syncTheme);
    for (let node = this; node; node = node.parentElement ?? node.getRootNode()?.host) {
      if (node.nodeType === 1) {
        this.#observer.observe(node, {
          attributes: true,
          attributeFilter: ["data-theme", "class", "style"],
        });
      }
    }
    this.#syncTheme();
    this.#render();
  }

  disconnectedCallback() {
    this.#media?.removeEventListener?.("change", this.#syncTheme);
    this.#observer?.disconnect();
  }

  attributeChangedCallback() {
    this.#render();
  }
}
