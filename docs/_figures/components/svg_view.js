const STYLES = `
  :host {
    display: block;
    min-width: 0;
    margin: 1.4em 0;
    --fig-bg: var(--bg, #ffffff);
    --fig-card: #ffffff;
    --fig-muted: #f7f8fa;
    --fig-node: #ffffff;
    --fig-pill: #eef1f6;
    --fig-fg: var(--fg, #1f2430);
    --fig-muted-fg: var(--muted, #5c6675);
    --fig-border: var(--line, #dfe4ec);
    --fig-border-strong: #cbd3df;
    --fig-arrow: #8590a2;
    --fig-blue: #2563eb;
    --fig-blue-bg: #eff6ff;
    --fig-blue-bd: #bfd8fe;
    --fig-blue-soft: #93b4f6;
    --fig-amber: #c26d06;
    --fig-amber-bg: #fff8eb;
    --fig-amber-bd: #f5d491;
    --fig-teal: #0f766e;
    --fig-teal-bg: #eefbf8;
    --fig-teal-bd: #9be5d8;
    --fig-teal-soft: #5eead4;
    --fig-purple: #6d5bd0;
    --fig-purple-bg: #f4f2ff;
    --fig-purple-bd: #d4cbfa;
    --fig-slate: #64748b;
    --fig-slate-soft: #94a3b8;
    --fig-grid: #e6ebf2;
    --fig-axis: #b8c2d1;
    --fig-red: #dc2626;
    --fig-red-bg: #fef2f2;
    --fig-red-bd: #fecaca;
    --fig-font: var(--font-ui, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans CJK SC", sans-serif);
    --fig-mono: var(--font-code, ui-monospace, SFMono-Regular, Menlo, Consolas, "Noto Sans Mono CJK SC", monospace);
  }
  :host([data-scheme="dark"]) {
    --fig-bg: var(--bg, #15171b);
    --fig-card: #191c22;
    --fig-muted: #20242c;
    --fig-node: #16191f;
    --fig-pill: #272c36;
    --fig-fg: var(--fg, #e3e7ef);
    --fig-muted-fg: var(--muted, #9aa5b6);
    --fig-border: var(--line, #2f3642);
    --fig-border-strong: #414b5c;
    --fig-arrow: #758196;
    --fig-blue: #60a5fa;
    --fig-blue-bg: #1a2740;
    --fig-blue-bd: #2e4a7a;
    --fig-blue-soft: #3b6fd8;
    --fig-amber: #f59e0b;
    --fig-amber-bg: #2b2213;
    --fig-amber-bd: #5e4419;
    --fig-teal: #2dd4bf;
    --fig-teal-bg: #142a28;
    --fig-teal-bd: #22544f;
    --fig-teal-soft: #115e59;
    --fig-purple: #a78bfa;
    --fig-purple-bg: #231e38;
    --fig-purple-bd: #463a75;
    --fig-slate: #94a3b8;
    --fig-slate-soft: #64748b;
    --fig-grid: #272e3a;
    --fig-axis: #434e61;
    --fig-red: #f87171;
    --fig-red-bg: #2c181a;
    --fig-red-bd: #5e272b;
  }
  figure {
    margin: 0;
    padding: 0;
  }
  .svg-frame {
    border: 1px solid var(--fig-border);
    border-radius: 10px;
    background: var(--fig-card);
    padding: 12px;
    overflow-x: auto;
  }
  .svg-frame svg {
    display: block;
    width: 100%;
    max-width: 100%;
    height: auto;
    margin-inline: auto;
    font-family: var(--fig-font);
    color: var(--fig-fg);
  }
  .svg-frame svg text,
  .svg-frame svg tspan {
    stroke: none;
  }
  figcaption {
    margin-top: 8px;
    font: 12.5px/1.55 var(--fig-font);
    color: var(--fig-muted-fg);
    text-align: center;
  }
  figcaption[hidden] {
    display: none;
  }
`;

export default class SvgView extends HTMLElement {
  static observedAttributes = ["notist-markup", "notist-caption"];
  #stage;
  #caption;
  #media;
  #observer;

  constructor() {
    super();
    const root = this.attachShadow({ mode: "open" });
    root.innerHTML = `<style>${STYLES}</style><figure><div class="svg-frame"></div><figcaption hidden></figcaption></figure>`;
    this.#stage = root.querySelector(".svg-frame");
    this.#caption = root.querySelector("figcaption");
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
    const markup = this.getAttribute("notist-markup") ?? "";
    const caption = (this.getAttribute("notist-caption") ?? "").trim();
    this.#stage.innerHTML = markup;
    if (caption) {
      this.#caption.textContent = caption;
      this.#caption.hidden = false;
    } else {
      this.#caption.textContent = "";
      this.#caption.hidden = true;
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
