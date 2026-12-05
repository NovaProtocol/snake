/* The save dialog shared by the reward editor and the model graph.

   One button, one dialog: a name, a visibility, and tags for reward programs. The name is
   owner-qualified as `username/name` when saved, so two people can each own an
   "early-game" without the listing showing two identical rows.

   A name the owner already uses updates that program rather than failing: pressing save
   twice must not create a second copy. A name that belongs to someone else is reported
   inline, in red, under the box. */

import { useEffect, useState } from "react";
import { NAME_RE, programSlug, sameProgramName } from "../reward/naming";

export interface SaveDialogProps {
  open: boolean;
  /** What is being saved, used in the dialog's own wording. */
  kind: "reward program" | "model graph";
  /** The owner's username, shown as the prefix that cannot be edited. */
  owner: string;
  initialName: string;
  initialVisibility: "public" | "private";
  initialTags: string[];
  /** Reward programs carry tags; a model graph does not. */
  withTags: boolean;
  busy: boolean;
  error: string | null;
  onCancel: () => void;
  onSave: (value: {
    name: string;
    visibility: "public" | "private";
    tags: string[];
  }) => void;
}

export function SaveDialog({
  open,
  kind,
  owner,
  initialName,
  initialVisibility,
  initialTags,
  withTags,
  busy,
  error,
  onCancel,
  onSave,
}: SaveDialogProps) {
  const [name, setName] = useState(initialName);
  const [visibility, setVisibility] = useState(initialVisibility);
  const [tags, setTags] = useState(initialTags.join(", "));
  const [taken, setTaken] = useState(false);

  // Reopening starts from what is stored, not from the last thing typed.
  useEffect(() => {
    if (!open) return;
    setName(initialName);
    setVisibility(initialVisibility);
    setTags(initialTags.join(", "));
    setTaken(false);
  }, [open, initialName, initialVisibility, initialTags.join(",")]);

  const slug = programSlug(name);
  const valid = NAME_RE.test(slug);

  /* Check the name as it is typed, but only once it is valid: a half-typed name is not a
     collision, it is just incomplete. */
  useEffect(() => {
    if (!open || !valid) {
      setTaken(false);
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void fetch(`/api/reward-programs/check-name?name=${encodeURIComponent(slug)}`, {
        signal: controller.signal,
      })
        .then((response) => (response.ok ? response.json() : null))
        .then((body) => {
          // Only a *different* program is a problem; saving over your own is how you update.
          if (body && body.exists && !sameProgramName(body.name, initialName)) {
            setTaken(true);
          } else {
            setTaken(false);
          }
        })
        .catch(() => undefined);
    }, 250);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [open, slug, valid, initialName]);

  if (!open) return null;

  const problem = !slug
    ? "Give it a name."
    : !valid
      ? "Letters, numbers, dots, dashes or underscores only."
      : taken
        ? `This ${kind} already exists. Pick another name.`
        : null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.72)",
        display: "grid",
        placeItems: "center",
        zIndex: 50,
        padding: "1rem",
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget && !busy) onCancel();
      }}
    >
      <div
        className="panel"
        style={{ width: "min(28rem, 100%)", padding: "1rem", background: "#0d0d0d" }}
      >
        <div className="row row--between" style={{ marginBottom: "0.6rem" }}>
          <strong style={{ fontSize: "0.8rem", letterSpacing: "0.08em" }}>
            SAVE {kind.toUpperCase()}
          </strong>
          <button className="small" onClick={onCancel} disabled={busy}>
            Close
          </button>
        </div>

        <label className="field" style={{ marginBottom: "0.5rem" }}>
          Name
          <span style={{ display: "flex", alignItems: "center", gap: "0.3rem" }}>
            <span className="muted" style={{ fontSize: "0.75rem" }}>
              {owner}/
            </span>
            <input
              autoFocus
              type="text"
              value={name}
              onChange={(event) => setName(event.target.value)}
              onKeyDown={(event) => {
                // An IME confirms a candidate with Enter; do not save half-composed text.
                if (event.key === "Enter" && !event.nativeEvent.isComposing && event.nativeEvent.keyCode !== 229 && !problem && !busy) {
                  onSave({ name: slug, visibility, tags: splitTags(tags) });
                }
                if (event.key === "Escape") onCancel();
              }}
              style={{ flex: 1 }}
            />
          </span>
        </label>

        {problem ? (
          <p style={{ color: "#ff8b8b", fontSize: "0.72rem", margin: "0 0 0.5rem" }}>{problem}</p>
        ) : (
          <p className="muted" style={{ fontSize: "0.7rem", margin: "0 0 0.5rem" }}>
            Saves as {owner}/{slug || "…"}
          </p>
        )}

        <label className="field" style={{ marginBottom: "0.5rem" }}>
          Visible as
          <select
            value={visibility}
            onChange={(event) => setVisibility(event.target.value as "public" | "private")}
          >
            <option value="private">private</option>
            <option value="public">public</option>
          </select>
        </label>

        {withTags ? (
          <label className="field" style={{ marginBottom: "0.5rem" }}>
            Tags
            <input
              type="text"
              placeholder="early-game, versus, maze"
              value={tags}
              onChange={(event) => setTags(event.target.value)}
            />
          </label>
        ) : null}

        {error ? (
          <p style={{ color: "#ff8b8b", fontSize: "0.72rem", margin: "0 0 0.5rem" }}>{error}</p>
        ) : null}

        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button onClick={onCancel} disabled={busy}>
            Cancel
          </button>
          <button
            className="primary"
            disabled={Boolean(problem) || busy}
            onClick={() => onSave({ name: slug, visibility, tags: splitTags(tags) })}
          >
            {busy ? "Saving…" : "Save"}
          </button>
        </div>
      </div>
    </div>
  );
}

function splitTags(raw: string): string[] {
  return raw
    .split(",")
    .map((tag) => tag.trim().toLowerCase())
    .filter(Boolean)
    .slice(0, 12);
}
