import { useState } from "react";

/* Tunables for a server run.

   In a dialog rather than inline, because these are not things a person changes every run -
   they are the knobs you reach for when the curve looks wrong, and leaving four number inputs
   next to Start invites changing them by accident.

   Every value here is stored on the job, so a finished run can say what it actually used. That
   matters more than it sounds: two days went into debugging a reward program that was fine,
   because the learning rate the server ran with was not the one the experiments used. */

export type TrainSettings = {
  learningRate: number;
  batchSize: number;
};

export const DEFAULT_SETTINGS: TrainSettings = {
  learningRate: 1e-3,
  batchSize: 1024,
};

export function TrainSettingsDialog({
  open,
  settings,
  onClose,
  onApply,
  disabled,
}: {
  open: boolean;
  settings: TrainSettings;
  onClose: () => void;
  onApply: (next: TrainSettings) => void;
  disabled: boolean;
}) {
  const [draft, setDraft] = useState<TrainSettings>(settings);
  if (!open) return null;

  const changed =
    draft.learningRate !== settings.learningRate ||
    draft.batchSize !== settings.batchSize;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal settings-dialog"
        onClick={(event) => event.stopPropagation()}
        role="dialog"
        aria-label="Training settings"
      >
        <div className="row row--between">
          <h2 style={{ margin: 0 }}>Training settings</h2>
          <button className="small" onClick={onClose}>
            Close
          </button>
        </div>

        <p className="muted" style={{ fontSize: "0.76rem", marginTop: "0.5rem" }}>
          These apply to the next run. A job keeps the values it was queued with.
        </p>

        <div className="settings-dialog__grid">
          <label className="field">
            Learning rate
            <input
              type="number"
              step="0.0005"
              min="0.0001"
              max="0.1"
              value={draft.learningRate}
              disabled={disabled}
              onChange={(event) =>
                setDraft({ ...draft, learningRate: Number(event.target.value) || 0 })
              }
            />
            <span className="muted" style={{ fontSize: "0.65rem", textTransform: "none" }}>
              How far each update moves the weights - one update per tick. Measured on Sprint
              at batch 128, ten batches: 1e-3 reached length 7.0, 3e-4 reached 5.1, and the old
              single update per 32 ticks reached 6.0 in more wall clock.
            </span>
          </label>

          <label className="field">
            Arenas per batch
            <input
              type="number"
              step="64"
              min="64"
              max="1024"
              value={draft.batchSize}
              disabled={disabled}
              onChange={(event) =>
                setDraft({ ...draft, batchSize: Number(event.target.value) || 64 })
              }
            />
            <span className="muted" style={{ fontSize: "0.65rem", textTransform: "none" }}>
              Lives played per batch. More arenas means a steadier gradient and a longer wait
              for each point on the curve.
            </span>
          </label>
        </div>

        <div className="row" style={{ marginTop: "0.75rem" }}>
          <button
            className="primary"
            disabled={disabled}
            onClick={() => {
              onApply(draft);
              onClose();
            }}
          >
            {changed ? "Apply" : "Done"}
          </button>
          <button
            disabled={disabled}
            onClick={() => setDraft(DEFAULT_SETTINGS)}
            title="Back to the values the trainer ships with"
          >
            Reset to defaults
          </button>
        </div>
      </div>
    </div>
  );
}
