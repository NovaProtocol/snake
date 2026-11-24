import { NavLink, Route, Routes } from "react-router-dom";
import { useAuth } from "./auth";
import { Home } from "./pages/Home";
import { Login } from "./pages/Login";
import { Models } from "./pages/Models";
import { ModelDetail } from "./pages/ModelDetail";
import { GraphBuilder } from "./pages/GraphBuilder";
import { RewardBuilder } from "./pages/RewardBuilder";
import { RewardPrograms } from "./pages/RewardPrograms";
import { Train } from "./pages/Train";
import { Play } from "./pages/Play";
import { Matches } from "./pages/Matches";
import { Leaderboard } from "./pages/Leaderboard";
import { Admin } from "./pages/Admin";

export function App() {
  const { user, loading, logout } = useAuth();

  return (
    <div className="shell">
      <header className="topbar">
        <NavLink to="/" className="brand">
          SNAKE<span>.</span>
        </NavLink>
        <nav className="nav">
          <NavLink to="/" end>
            Home
          </NavLink>
          <NavLink to="/play">Play</NavLink>
          <NavLink to="/matches">Matches</NavLink>
          <NavLink to="/leaderboard">Leaderboard</NavLink>
          {user && <NavLink to="/models">Models</NavLink>}
          {user && <NavLink to="/reward-programs">Reward programs</NavLink>}
          {user?.role === "admin" && <NavLink to="/admin">Admin</NavLink>}
        </nav>
        <div className="spacer" />
        <div className="row">
          {loading ? (
            <span className="muted">…</span>
          ) : user ? (
            <>
              <span className="muted">{user.username}</span>
              <button className="small" onClick={() => void logout()}>
                Log out
              </button>
            </>
          ) : (
            <NavLink to="/login" className="nav">
              <span className="badge">Log in</span>
            </NavLink>
          )}
        </div>
      </header>

      <main className="main">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/login" element={<Login />} />
          <Route path="/models" element={<Models />} />
          <Route path="/models/:id" element={<ModelDetail />} />
          <Route path="/models/:id/graph" element={<GraphBuilder />} />
          <Route path="/models/:id/train" element={<Train />} />
          <Route path="/models/:id/reward" element={<RewardBuilder />} />
          {/* A program is addressable on its own so it can be shared and inspected. */}
          <Route path="/reward-program/:id" element={<RewardBuilder />} />
          <Route path="/reward-programs" element={<RewardPrograms />} />
          <Route path="/play" element={<Play />} />
          <Route path="/matches" element={<Matches />} />
          <Route path="/leaderboard" element={<Leaderboard />} />
          <Route path="/admin" element={<Admin />} />
          <Route
            path="*"
            element={<div className="empty">That page does not exist.</div>}
          />
        </Routes>
      </main>
    </div>
  );
}
