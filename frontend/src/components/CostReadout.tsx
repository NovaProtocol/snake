/* Live cost readout for a graph being edited.

   Runs the shape pass on every change and reports what the model would need. Arithmetic on
   shapes, so it stays cheap enough to run while typing, and it is the same estimate the
   training start refuses on - the number shown here is the number enforced there, not a
   second approximation that can disagree.

   Only nodes connected to the output are counted. An orphan block is never executed, so
   counting it would make the readout disagree with the run it is describing. */

import { useMemo } from "react";
import type { GraphDef } from "../train/jaxGraph";
import {
  INFERENCE_FLOP_LIMIT,
  TRAINING_MEMORY_LIMIT_MB,
  estimateGraph,
} from "../train/graphCost";

export function CostReadout({
  definition,
  batch = 1024,
  width = 20,
  height = 20,
}: {
  definition: GraphDef;
  batch?: number;
  width?: number;
  height?: number;
}) {
  const cost = useMemo(() => {
    try {
      return { value: estimateGraph(definition, width, height, batch), error: null };
    } catch (caught) {
      // A graph mid-edit is often shape-invalid. That is not an error worth shouting about
      // here; the shape badges already say which node is wrong.
      return {
        value: null,
        error: caught instanceof Error ? caught.message : String(caught),
      };
    }
  }, [definition, batch, width, height]);

  /* Shape failures are now skipped node by node rather than failing the whole estimate, so
     reaching here means something genuinely unusual - a cycle, or a board size mismatch. The
     number stays absent rather than being wrong. */
  if (!cost.value) {
    return (
      <span className="muted" style={{ fontSize: "0.72rem" }} title={cost.error ?? undefined}>
        — cannot estimate
      </span>
    );
  }

  const { memoryMb, flops, params } = cost.value;
  const overMemory = memoryMb > TRAINING_MEMORY_LIMIT_MB;
  const overFlops = flops > INFERENCE_FLOP_LIMIT;

  return (
    <span
      className="muted"
      style={{ fontSize: "0.72rem", display: "inline-flex", gap: "0.6rem" }}
      title={
        `Training at batch ${batch} on a ${width}x${height} board.\n` +
        `Limit ${TRAINING_MEMORY_LIMIT_MB} MB for training, ` +
        `${(INFERENCE_FLOP_LIMIT / 1e6).toFixed(0)} MFLOP per forward for smooth inference.`
      }
    >
      <span style={{ color: overMemory ? "var(--danger)" : undefined }}>
        {memoryMb.toFixed(0)} / {TRAINING_MEMORY_LIMIT_MB} MB
      </span>
      <span style={{ color: overFlops ? "var(--warn)" : undefined }}>
        {flops >= 1e9 ? `${(flops / 1e9).toFixed(1)}G` : `${(flops / 1e6).toFixed(1)}M`} FLOP
      </span>
      <span>
        {params >= 1e6 ? `${(params / 1e6).toFixed(2)}M` : `${(params / 1e3).toFixed(0)}k`} params
      </span>
    </span>
  );
}
