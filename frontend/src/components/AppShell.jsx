import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useNavigate } from "react-router-dom";
import { clearSession, getUser } from "../services/session";

function AppShell() {
  const navigate = useNavigate();
  const [user, setUser] = useState(getUser());

  useEffect(() => {
    const sync = () => setUser(getUser());
    window.addEventListener("automl-session", sync);
    return () => window.removeEventListener("automl-session", sync);
  }, []);

  const navClass = ({ isActive }) => `top-nav-link${isActive ? " active" : ""}`;

  return (
    <div className="studio-shell studio-top-layout">
      <header className="studio-topbar">
        <Link className="studio-top-brand" to="/" aria-label="AutoML Studio home">
          <span className="brand-primary">AutoML</span><span className="brand-secondary">Studio</span>
        </Link>
        <nav className="studio-top-nav" aria-label="Primary navigation">
          <NavLink to="/" end className={navClass}>Home</NavLink>
          <NavLink to="/datasets" className={navClass}>Datasets</NavLink>
          <NavLink to="/runs" className={navClass}>Runs</NavLink>
          <NavLink to="/settings" className={navClass}>Settings</NavLink>
        </nav>
        <div className="top-account">
          {user ? (
            <>
              <span className="top-account-name">{user.name || user.email}</span>
              <button type="button" className="top-account-action" onClick={() => { clearSession(); navigate("/"); }}>Sign out</button>
            </>
          ) : (
            <Link to="/account" className="top-guest" title="Sign in or create an account">Guest</Link>
          )}
        </div>
      </header>
      <main className="studio-content"><Outlet /></main>
    </div>
  );
}

export default AppShell;
