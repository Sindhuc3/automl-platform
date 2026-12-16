import { isValidElement, useState } from "react";
import { Link } from "react-router-dom";
import { downloadUrl } from "../services/api";
import "../styles/studio.css";

/* Small, dependency-free building blocks used by every page after target selection.
   Everything here renders structured data — nothing prints raw JSON. */

export function Page({ children, wide }) {
  return <div className={`st-page${wide ? " st-wide" : ""}`}>{children}</div>;
}

export function Crumbs({ items }) {
  return (
    <nav className="st-crumbs" aria-label="Breadcrumb">
      {items.map((it, i) => (
        <span key={i} style={{ display: "contents" }}>
          {i > 0 && <span aria-hidden>/</span>}
          {it.to ? <Link to={it.to}>{it.label}</Link> : <span>{it.label}</span>}
        </span>
      ))}
    </nav>
  );
}

export function Header({ eyebrow, title, lead, children }) {
  return (
    <header className="st-head">
      <div className="st-head-row">
        <div style={{ minWidth: 0 }}>
          {eyebrow && <div className="st-eyebrow">{eyebrow}</div>}
          <h1 className="st-title">{title}</h1>
          {lead && <p className="st-lead">{lead}</p>}
        </div>
        {children && <div className="st-row">{children}</div>}
      </div>
    </header>
  );
}

export function Section({ title, hint, right, children }) {
  return (
    <section className="st-section">
      {(title || right) && (
        <div className="st-section-h">
          <div>
            {title && <h2 className="st-h2">{title}</h2>}
            {hint && <p className="st-hint">{hint}</p>}
          </div>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Badge({ tone = "neutral", children }) {
  const map = { success: "st-badge-success", warn: "st-badge-warn", error: "st-badge-error", info: "st-badge-info", wine: "st-badge-wine", muted: "st-badge-muted" };
  return <span className={`st-badge ${map[tone] || ""}`}>{children}</span>;
}

export function Callout({ tone = "info", title, children }) {
  return (
    <div className={`st-callout st-callout-${tone}`} role={tone === "error" ? "alert" : undefined}>
      {title && <strong>{title}</strong>}
      {children && <p>{children}</p>}
    </div>
  );
}

export function Stats({ items }) {
  return (
    <div className="st-stats">
      {(items || []).map((s, i) => (
        <div className="st-stat" key={i}>
          <div className="st-stat-label">{s.label}</div>
          <div className="st-stat-value">{s.value}</div>
          {s.hint && <div className="st-stat-hint">{s.hint}</div>}
        </div>
      ))}
    </div>
  );
}

export function Button({ variant = "primary", size, to, href, onClick, disabled, children, type = "button" }) {
  const cls = `st-btn${variant === "secondary" ? " st-btn-secondary" : variant === "ghost" ? " st-btn-ghost" : ""}${size === "sm" ? " st-btn-sm" : size === "lg" ? " st-btn-lg" : ""}`;
  if (to) return <Link className={cls} to={to}>{children}</Link>;
  if (href) return <a className={cls} href={href}>{children}</a>;
  return <button type={type} className={cls} onClick={onClick} disabled={disabled}>{children}</button>;
}

export function Loading({ children = "Loading…" }) {
  return <div className="st-loading"><span className="st-spinner" /> {children}</div>;
}

export function Empty({ title, children, action }) {
  return (
    <div className="st-empty">
      <h3>{title}</h3>
      {children && <p>{children}</p>}
      {action && <div className="st-mt">{action}</div>}
    </div>
  );
}

export function ErrorNote({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="st-callout st-callout-error" role="alert">
      <strong>Something needs your attention</strong>
      <p>{typeof error === "string" ? error : error.message}</p>
      {onRetry && <div className="st-mt"><Button variant="secondary" size="sm" onClick={onRetry}>Try again</Button></div>}
    </div>
  );
}

export function Downloads({ items }) {
  if (!items || !items.length) return null;
  return (
    <div className="st-downloads">
      {items.map((d, i) => (
        <a className="st-download" key={i} href={downloadUrl(d.url.replace(/^\/api/, ""))}>
          <div><strong>{d.label}</strong><span>{d.description}</span></div>
          <span className="st-dl-icon">Download ↓</span>
        </a>
      ))}
    </div>
  );
}

/* ---- block renderers ------------------------------------------------- */

const toneOf = (t) => (t === "neutral" ? undefined : t);

function Cell({ value }) {
  if (isValidElement(value)) return value;
  if (value && typeof value === "object") {
    return value.tone ? <Badge tone={toneOf(value.tone)}>{value.text}</Badge> : <>{String(value.text ?? "")}</>;
  }
  return <>{value ?? ""}</>;
}

export function DataTable({ columns, rows, title, note }) {
  if (!rows || !rows.length) return null;
  return (
    <div>
      {title && <h3 className="st-h2" style={{ fontSize: 16, marginBottom: 10 }}>{title}</h3>}
      <div className="st-table-wrap">
        <table className="st-table">
          <thead><tr>{columns.map((c) => <th key={c.key} className={c.numeric ? "st-num" : ""}>{c.label}</th>)}</tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {columns.map((c) => (
                  <td key={c.key} className={`${c.numeric ? "st-num" : ""}${c.key === "meaning" || c.key === "why" ? " st-meaning" : ""}`}><Cell value={r[c.key]} /></td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {note && <p className="st-note">{note}</p>}
    </div>
  );
}

export function Bars({ title, items, note }) {
  return (
    <div>
      {title && <h3 className="st-h2" style={{ fontSize: 16, marginBottom: 12 }}>{title}</h3>}
      <div className="st-card st-card-pad">
        <div className="st-bars">
          {(items || []).map((b, i) => (
            <div className="st-bar-row" key={i}>
              <div className="st-bar-label" title={b.label}>{b.label}{b.sub && <small>{b.sub}</small>}</div>
              <div className="st-bar-track"><div className={`st-bar-fill${i > 0 && b.soft ? " st-bar-soft" : ""}`} style={{ width: `${Math.max(2, Math.min(1, Math.max(0, b.value)) * 100)}%` }} /></div>
              <div className="st-bar-val">{b.display}</div>
            </div>
          ))}
        </div>
      </div>
      {note && <p className="st-note">{note}</p>}
    </div>
  );
}

export function KeyValue({ title, items }) {
  return (
    <div>
      {title && <h3 className="st-h2" style={{ fontSize: 16, marginBottom: 10 }}>{title}</h3>}
      <div className="st-kv">
        {(items || []).flatMap((it, i) => [
          <div className="k" key={`k${i}`}>{it.label}</div>,
          <div className="v" key={`v${i}`}>{it.value}{it.hint && <small>{it.hint}</small>}</div>,
        ])}
      </div>
    </div>
  );
}

/* Per-column / per-feature explanations: collapsed rows that expand into
   facts + the plain-language reasoning written for that exact column. */
export function Cards({ title, subtitle, items }) {
  const [open, setOpen] = useState(() => new Set());
  const [query, setQuery] = useState("");
  const list = (items || []).filter((c) => !query || c.title.toLowerCase().includes(query.toLowerCase()));
  const toggle = (t) => setOpen((s) => { const n = new Set(s); n.has(t) ? n.delete(t) : n.add(t); return n; });
  const allOpen = list.length > 0 && list.every((c) => open.has(c.title));
  return (
    <div>
      <div className="st-acc-tools">
        <div>
          {title && <h3 className="st-h2" style={{ fontSize: 16 }}>{title}</h3>}
          {subtitle && <p className="st-hint">{subtitle}</p>}
        </div>
        <div className="st-row">
          {(items || []).length > 7 && <input className="st-input st-input-sm st-search" placeholder="Find a column…" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Find a column" />}
          <button className="st-link-btn" onClick={() => setOpen(allOpen ? new Set() : new Set(list.map((c) => c.title)))}>{allOpen ? "Collapse all" : "Expand all"}</button>
        </div>
      </div>
      <div className="st-acc">
        {list.map((c) => {
          const isOpen = open.has(c.title);
          const brief = (c.facts || []).filter((f) => /fix|encoding|decision|outlier/i.test(f.label)).map((f) => f.value).slice(0, 2).join(" · ") || (c.paragraphs || [])[0] || "";
          return (
            <div className={`st-acc-item${isOpen ? " open" : ""}`} key={c.title}>
              <button className="st-acc-head" onClick={() => toggle(c.title)} aria-expanded={isOpen}>
                <span className="st-acc-chevron">▶</span>
                <span className="st-acc-name">{c.title}</span>
                {c.badge ? <Badge tone={toneOf(c.badge.tone)}>{c.badge.text}</Badge> : <span />}
                <span className="st-acc-brief">{brief}</span>
              </button>
              {isOpen && (
                <div className="st-acc-body">
                  <dl className="st-facts">
                    {(c.facts || []).map((f, i) => <div key={i}><dt>{f.label}</dt><dd>{f.value}</dd></div>)}
                  </dl>
                  <div className="st-acc-text">{(c.paragraphs || []).map((p, i) => <p key={i}>{p}</p>)}</div>
                </div>
              )}
            </div>
          );
        })}
        {!list.length && <div className="st-card-pad st-muted">Nothing matches “{query}”.</div>}
      </div>
    </div>
  );
}

function heatColour(v) {
  const a = Math.min(1, Math.abs(v));
  // wine for positive, slate for negative; light enough that numbers stay readable
  const rgb = v >= 0 ? [143, 24, 95] : [54, 80, 110];
  return { background: `rgba(${rgb.join(",")},${(a * 0.82).toFixed(2)})`, color: a > 0.5 ? "#fff" : "#2B2528" };
}

export function Heatmap({ title, labels, matrix, note }) {
  return (
    <div>
      {title && <h3 className="st-h2" style={{ fontSize: 16, marginBottom: 12 }}>{title}</h3>}
      <div className="st-card st-card-pad" style={{ overflowX: "auto" }}>
        <div className="st-heat" style={{ gridTemplateColumns: `130px repeat(${labels.length}, 52px)` }}>
          <div />
          {labels.map((l) => <div className="st-heat-col" key={l} title={l}><span>{l}</span></div>)}
          {matrix.map((row, i) => [
            <div className="st-heat-label" key={`l${i}`} title={labels[i]}>{labels[i]}</div>,
            ...row.map((v, j) => <div className="st-heat-cell" key={`${i}-${j}`} style={heatColour(v)} title={`${labels[i]} × ${labels[j]}: ${v}`}>{v.toFixed(2)}</div>),
          ])}
        </div>
      </div>
      {note && <p className="st-note">{note}</p>}
    </div>
  );
}

export function Confusion({ title, labels, matrix, note }) {
  const n = matrix.length;
  const total = matrix.flat().reduce((a, b) => a + b, 0) || 1;
  return (
    <div>
      {title && <h3 className="st-h2" style={{ fontSize: 16, marginBottom: 12 }}>{title}</h3>}
      <div className="st-card st-card-pad" style={{ overflowX: "auto" }}>
        <div className="st-confusion" style={{ gridTemplateColumns: `100px repeat(${n}, minmax(110px, 1fr))` }}>
          <div />
          {labels.map((l) => <div className="st-conf-head" key={l}>Predicted {l}</div>)}
          {matrix.map((row, i) => [
            <div className="st-conf-row" key={`r${i}`}>Actual {labels[i]}</div>,
            ...row.map((v, j) => (
              <div className="st-conf-cell" key={`${i}-${j}`} style={i === j ? { background: "#FBF4F8", borderColor: "#8F185F" } : undefined}>
                <b>{v}</b><span>{((v / total) * 100).toFixed(0)}% of test rows · {i === j ? "correct" : "missed"}</span>
              </div>
            )),
          ])}
        </div>
      </div>
      {note && <p className="st-note">{note}</p>}
    </div>
  );
}

/* One renderer for every typed section the backend sends. */
export function Block({ block }) {
  switch (block.type) {
    case "text":
      return (
        <div className="st-card st-card-pad st-prose">
          {block.title && <h3 className="st-h2" style={{ fontSize: 16, marginBottom: 8 }}>{block.title}</h3>}
          {(block.paragraphs || []).map((p, i) => <p key={i}>{p}</p>)}
        </div>
      );
    case "callout": return <Callout tone={block.tone} title={block.title}>{block.body}</Callout>;
    case "table": return <DataTable {...block} />;
    case "cards": return <Cards {...block} />;
    case "bars": return <Bars {...block} />;
    case "kv": return <KeyValue {...block} />;
    case "heatmap": return <Heatmap {...block} />;
    case "confusion": return <Confusion {...block} />;
    default: return null;
  }
}

export function Blocks({ blocks }) {
  return <div className="st-stack">{(blocks || []).map((b, i) => <Block key={i} block={b} />)}</div>;
}

export const fmtDate = (v) => {
  if (!v) return "—";
  const d = new Date(String(v).replace(" ", "T"));
  return isNaN(d) ? String(v) : d.toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
};
export const modeLabel = (m) => (m === "guided" ? "Customised" : "Automatic");
export const statusTone = (s) => (s === "completed" ? "success" : s === "failed" ? "error" : s === "running" || s === "queued" ? "info" : "muted");
export const statusLabel = (s) => ({ completed: "Completed", failed: "Failed", running: "Running", queued: "Queued", pending: "Waiting", skipped: "Skipped" }[s] || s || "—");

// Poll helper hook-free: pages call this inside useEffect.
export function pollUntil(fn, stop, ms = 2500) {
  let alive = true;
  let timer;
  const tick = async () => {
    if (!alive) return;
    try { const v = await fn(); if (stop(v)) return; } catch { /* keep trying */ }
    timer = setTimeout(tick, ms);
  };
  tick();
  return () => { alive = false; clearTimeout(timer); };
}
