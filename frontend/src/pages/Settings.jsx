import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { whoAmI } from "../services/api";
import { Page, Header, Callout, Button } from "../components/ui";

export default function Settings() {
  const [me, setMe] = useState(null);
  useEffect(() => { whoAmI().then(setMe).catch(() => setMe({ authenticated: false })); }, []);
  return (
    <Page>
      <Header eyebrow="Account" title="Settings" />
      {me?.authenticated ? (
        <div className="st-card st-card-pad"><h3 className="st-h2" style={{ fontSize: 17 }}>{me.user.name}</h3><p className="st-muted">{me.user.email}</p><p className="st-hint st-mt">Your datasets and runs are saved to this account and available whenever you sign in.</p></div>
      ) : (
        <Callout tone="info" title="You are using a guest session">
          Guests can upload unlimited datasets and run AutoML without signing up. <Link to="/account?mode=register">Create an account</Link> for unlimited use and a saved history — anything you made as a guest comes with you.
        </Callout>
      )}
      {!me?.authenticated && <div className="st-mt"><Button to="/account">Sign in or create account</Button></div>}
    </Page>
  );
}
