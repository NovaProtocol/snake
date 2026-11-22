import { Link } from "react-router-dom";
import { useAuth } from "../auth";

export function Home() {
  const { user } = useAuth();

  return (
    <div className="grid">
      <section>
        <h1>Competitive AI Snake</h1>
        <p className="muted" style={{ maxWidth: "60ch" }}>
          Build a neural network on a canvas, train it against your own reward
          settings on the server, promote the trained state, and race or fight it.
          Inference runs in your browser; ranked matches run on the server with a
          fair tick barrier.
        </p>
      </section>

      <section className="grid grid--three">
        <div className="panel">
          <h2>01 · Build</h2>
          <p className="muted">
            Wire any graph you like — activations straight on the board, odd
            branch merges, unusual layer orders. Only tensor shapes are checked.
          </p>
          <Link to={user ? "/models" : "/login"}>
            <button className="primary">
              {user ? "Open models" : "Log in to build"}
            </button>
          </Link>
        </div>

        <div className="panel">
          <h2>02 · Train</h2>
          <p className="muted">
            Solo or versus. The server owns the run and writes checkpoints; you
            can watch the live training state without leaving the page.
          </p>
          <Link to={user ? "/models" : "/login"}>
            <button>{user ? "Start a run" : "Log in to train"}</button>
          </Link>
        </div>

        <div className="panel">
          <h2>03 · Play</h2>
          <p className="muted">
            Solo benchmark or a 2-snake arena. Versus rounds decay your score so
            circling loses, and every match is two rounds with swapped spawns.
          </p>
          <Link to="/play">
            <button>Open the arena</button>
          </Link>
        </div>
      </section>

      <section className="panel">
        <h2>How the arena works</h2>
        <table>
          <tbody>
            <tr>
              <th style={{ width: "35%" }}>Board</th>
              <td>
                Fixed by the administrator (default 20×20). Every compiled model
                records the board it was built for; resizing marks models for
                recompilation.
              </td>
            </tr>
            <tr>
              <th>Inputs</th>
              <td>
                Four tensors: your snake, the opponent&apos;s snake, the food plane,
                and ten extra features (facing, lengths, food offset, tick, score).
              </td>
            </tr>
            <tr>
              <th>Outputs</th>
              <td>
                Four scores in <code>[up, down, left, right]</code> order. Illegal
                directions are masked before the argmax.
              </td>
            </tr>
            <tr>
              <th>Fairness</th>
              <td>
                A versus tick resolves only after both models answer from the same
                snapshot. A slow model delays the tick for everyone.
              </td>
            </tr>
            <tr>
              <th>Decay</th>
              <td>
                In versus, score starts at one grace period, each food buys
                another, and it drains every <code>decay_every</code> ticks. At
                zero the snake is eliminated.
              </td>
            </tr>
          </tbody>
        </table>
      </section>
    </div>
  );
}
