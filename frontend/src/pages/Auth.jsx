import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { login, register } from "../services/api";
import { getGuestId, setSession } from "../services/session";
import { Page, ErrorNote, Button } from "../components/ui";

export default function Auth() {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const [mode, setMode] = useState(params.get("mode") === "register" ? "register" : "login");
  const [f, setF] = useState({ name: "", email: "", password: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });

  async function submit(e) {
    e.preventDefault(); setBusy(true); setError("");
    try {
      const guest_id = getGuestId(); // lets the account adopt anything made as a guest
      const r = mode === "register" ? await register({ ...f, guest_id }) : await login({ email: f.email, password: f.password, guest_id });
      setSession(r.token, r.user);
      navigate("/datasets");
    } catch (err) { setError(err.message); setBusy(false); }
  }
  return (
    <Page>
      <div className="st-auth">
        <div className="st-card">
          <div className="st-tabs" style={{ marginBottom: 0, padding: "0 12px" }}>
            <button className={`st-tab${mode === "login" ? " active" : ""}`} onClick={() => setMode("login")}>Sign in</button>
            <button className={`st-tab${mode === "register" ? " active" : ""}`} onClick={() => setMode("register")}>Create account</button>
          </div>
          <form onSubmit={submit} className="st-stack" style={{ padding: "22px 26px 26px" }}>
            <p className="st-hint">{mode === "register" ? "An account keeps your datasets and runs together. Anything you made as a guest on this browser is moved into it." : "Welcome back. Your datasets and runs are waiting."}</p>
            <ErrorNote error={error} />
            {mode === "register" && <div className="st-field"><label className="st-label" htmlFor="a-name">Name</label><input id="a-name" className="st-input" value={f.name} onChange={set("name")} required autoComplete="name" /></div>}
            <div className="st-field"><label className="st-label" htmlFor="a-email">Email</label><input id="a-email" className="st-input" type="email" value={f.email} onChange={set("email")} required autoComplete="email" /></div>
            <div className="st-field"><label className="st-label" htmlFor="a-pw">Password</label><input id="a-pw" className="st-input" type="password" value={f.password} onChange={set("password")} required minLength={mode === "register" ? 8 : 1} autoComplete={mode === "register" ? "new-password" : "current-password"} />{mode === "register" && <span className="st-help">At least 8 characters.</span>}</div>
            <Button type="submit" disabled={busy}>{busy ? "Please wait…" : mode === "register" ? "Create account" : "Sign in"}</Button>
          </form>
        </div>
        <p className="st-note" style={{ textAlign: "center" }}>Guests can upload datasets and run AutoML without signing up.</p>
      </div>
    </Page>
  );
}
