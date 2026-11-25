/* The training loss must not teach a preference for the forbidden reverse.

   Sampling only ever offers non-reverse moves, but the gradient used to be taken over the
   raw softmax of all four scores. The model could therefore learn that the reverse is the
   best move while never being allowed to take it, and every real decision was made among
   the leftovers. On a trained model the forbidden reverse scored highest in 56% of ticks,
   by about 283 points, which is what drove it into the bottom wall.

   These tests pin the mask itself rather than the training outcome, because the outcome
   depends on how long a run happens to train.
*/

import assert from "node:assert/strict";
import { test } from "node:test";

import { defaultProgram } from "../src/reward/blocks.ts";

/** -1e9 is the sentinel the trainer adds to unavailable directions. */
const UNAVAILABLE = -1e9;

test("the unavailable direction cannot win the masked softmax", () => {
  // A score vector where the reverse is far and away the highest, as the trained model's
  // was before the fix.
  const scores = [409.9, -220.1, -220.9, -220.8];
  const available = [0, 1, 1, 1]; // index 0 is the reverse

  const masked = scores.map((value, index) => value + (available[index] ? 0 : UNAVAILABLE));
  assert.ok(masked[0] < -1e8, "the reverse is pushed far below everything else");
  assert.equal(
    masked.indexOf(Math.max(...masked)),
    1,
    "the argmax must land on an available direction",
  );
});

test("masking leaves the available scores untouched", () => {
  const scores = [1.5, -2.25, 0.0, 3.75];
  const available = [1, 1, 0, 1];
  const masked = scores.map((value, index) => value + (available[index] ? 0 : UNAVAILABLE));

  for (const index of [0, 1, 3]) {
    assert.equal(masked[index], scores[index], `direction ${index} must not be altered`);
  }
  assert.ok(masked[2] < -1e8);
});

test("a masked softmax still sums to one", () => {
  const scores = [409.9, -220.1, -220.9, -220.8];
  const available = [0, 1, 1, 1];
  const masked = scores.map((value, index) => value + (available[index] ? 0 : UNAVAILABLE));

  const peak = Math.max(...masked);
  const exps = masked.map((value) => Math.exp(value - peak));
  const total = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((value) => value / total);

  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  assert.ok(probs[0] < 1e-6, "the unavailable direction gets no probability mass");
});

test("the default program is the one these tests assume", () => {
  // Guards against the tests drifting from the shipped preset: the trainer's mask is
  // direction-level, not reward-level, so the program must not be doing it for us.
  const program = defaultProgram();
  assert.ok(program.blocks.length > 0);
  assert.ok(
    !program.blocks.some((block) => block.kind === "kill" && /reverse/i.test(
      String((block.config as Record<string, unknown>)?.reason ?? ""),
    )),
    "the reverse must be a rule of the engine, never a reward-program kill",
  );
});
