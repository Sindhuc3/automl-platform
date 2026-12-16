import { Component } from "react";
import { Link } from "react-router-dom";

/** Keeps a workspace rendering failure visible instead of leaving a blank page. */
export default class PageErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error("Workspace render failed:", error, info?.componentStack || "");
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div style={{ maxWidth: 900, margin: "36px auto", padding: 24, border: "1px solid #d9dde3", background: "#fff", color: "#252a31" }} role="alert">
        <p style={{ color: "#8F185F", fontWeight: 800, letterSpacing: ".08em", fontSize: 12 }}>PAGE PROBLEM</p>
        <h1 style={{ fontSize: 24, margin: "8px 0" }}>This page could not be displayed</h1>
        <p>Something unexpected happened while showing this page. Reloading usually fixes it; your data and runs are safe.</p>
        <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere", padding: 12, background: "#f5f6f8", border: "1px solid #d9dde3" }}>{String(this.state.error?.message || this.state.error)}</pre>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          <button type="button" onClick={() => window.location.reload()} style={{ padding: "9px 14px", border: "1px solid #8F185F", background: "#8F185F", color: "#fff", cursor: "pointer" }}>Reload page</button>
          <Link to="/runs" style={{ padding: "9px 14px", border: "1px solid #d9dde3", color: "#252a31", textDecoration: "none" }}>Back to runs</Link>
        </div>
      </div>
    );
  }
}
