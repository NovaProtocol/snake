import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../auth";

export function Login() {
  const { login, register, user } = useAuth();
  const navigate = useNavigate();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (user) {
    return (
      <div className="panel">
        <h2>Already signed in</h2>
        <p className="muted">
          You are {user.username}. Head to your models or the arena.
        </p>
        <div className="row">
          <button className="primary" onClick={() => navigate("/models")}>
            Models
          </button>
          <button onClick={() => navigate("/play")}>Arena</button>
        </div>
      </div>
    );
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (mode === "login") await login(username, password);
      else await register(username, password);
      navigate("/models");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ maxWidth: 460 }}>
      <h1>{mode === "login" ? "Log in" : "Create an account"}</h1>
      <p className="muted">
        Accounts own their models, graphs, reward settings, and training runs.
      </p>

      {error && <div className="error">{error}</div>}

      <form className="panel" onSubmit={submit}>
        <label className="field" style={{ marginBottom: "0.75rem" }}>
          Username
          <input
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            autoComplete="username"
            minLength={3}
            required
          />
        </label>
        <label className="field" style={{ marginBottom: "1rem" }}>
          Password
          <input
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete={mode === "login" ? "current-password" : "new-password"}
            minLength={6}
            required
          />
        </label>
        <div className="row row--between">
          <button className="primary" type="submit" disabled={busy}>
            {busy ? "…" : mode === "login" ? "Log in" : "Register"}
          </button>
          <button
            type="button"
            onClick={() => setMode(mode === "login" ? "register" : "login")}
          >
            {mode === "login" ? "Need an account" : "Have an account"}
          </button>
        </div>
      </form>
    </div>
  );
}
