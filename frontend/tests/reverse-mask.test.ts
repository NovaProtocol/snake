/* The loss must keep pushing the forbidden reverse score down.

   Sampling only ever offers the three legal moves, because reversing is a rule of the game.
   The gradient, however, is taken over all four scores on purpose. An earlier version
   masked the reverse to -1e9 before the softmax, which gave it a probability of exactly
   zero; the gradient of -log p(chosen) with respect to that score is then (p - target) =
   0 - 0 = 0, so the score was frozen. A model carrying a large positive bias on "up" kept
   it forever, and every time it headed down the highest score was the move it could not
   take. That is the wall-hitting behaviour this file exists to prevent.

   These tests pin the arithmetic of the softmax and its gradient, not a training outcome,
   because an outcome depends on how long a run happens to train.
*/

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { defaultProgram } from "../src/reward/blocks.ts";

const TRAINER = readFileSync(
  new URL("../src/train/browserTrainer.ts", import.meta.url),
  "utf8",
);

/** Softmax over all four scores, as the trainer computes it. */
function softmax(scores: number[]): number[] {
  const peak = Math.max(...scores);
  const exps = scores.map((value) => Math.exp(value - peak));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((value) => value / total);
}

/** d(-log p(chosen)) / d(score_i) = p_i - target_i. */
function gradient(scores: number[], chosen: number): number[] {
  const p = softmax(scores);
  return p.map((value, index) => value - (index === chosen ? 1 : 0));
}

test("the forbidden reverse still receives a downward gradient", () => {
  // The reverse (index 0) is far ahead, as a model with a large "up" bias produces while
  // moving down. The chosen move is index 1.
  const scores = [409.9, -220.1, -220.9, -220.8];
  const g = gradient(scores, 1);

  assert.ok(
    g[0] > 0,
    "a positive gradient on the reverse score lowers it, because the update subtracts it",
  );
  assert.ok(
    Math.abs(g[0]) > 1e-6,
    "exactly zero would mean the score is frozen and can never be corrected",
  );
});

test("masking the reverse with a large bias would freeze it", () => {
  // This is the behaviour that was removed. Kept as a guard: if the mask ever comes back,
  // this test fails and points at why.
  const scores = [409.9, -220.1, -220.9, -220.8];
  const masked = scores.map((value, index) => (index === 0 ? value - 1e9 : value));
  const g = gradient(masked, 1);

  assert.equal(g[0], 0, "a -1e9 mask gives the reverse exactly zero gradient");
});

test("the chosen move always has a negative gradient", () => {
  const scores = [1.0, 2.0, -0.5, 0.25];
  const g = gradient(scores, 1);
  assert.ok(g[1] < 0, "the chosen move is pushed up");
  assert.ok(
    Math.abs(g.reduce((a, b) => a + b, 0)) < 1e-9,
    "the gradients sum to zero, so only the differences matter",
  );
});

test("the softmax still sums to one over all four", () => {
  const p = softmax([3.0, -1.0, 0.0, 7.5]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.equal(p.indexOf(Math.max(...p)), 3, "the largest score has the largest probability");
});

test("the reverse is a rule of the engine, never a reward-program kill", () => {
  // If the reverse were ever handled by the program instead of the engine, the mask debate
  // would be moot and the training signal would be a hardcoded rule.
  const program = defaultProgram();
  assert.ok(program.blocks.length > 0);
  assert.ok(
    !program.blocks.some(
      (block) =>
        block.kind === "kill" &&
        /reverse/i.test(String((block.config as Record<string, unknown>)?.reason ?? "")),
    ),
  );
});


test("the trainer's loss normalises over all four scores", () => {
  // The arithmetic tests above describe the correct loss; this one pins the code to it.
  // Without this, the mask could be reintroduced and every other test would still pass.
  assert.ok(
    TRAINER.includes("nn.logSoftmax(scores)"),
    "the loss must take the softmax of the raw scores",
  );
  assert.ok(
    !/logSoftmax\(\s*masked\s*\)/.test(TRAINER),
    "a masked softmax freezes the unavailable score and must not come back",
  );
  // The comment above the loss explains why the sentinel was removed, so ignore comments
  // and look only at code that would actually run.
  const code = TRAINER.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
  assert.ok(
    !/1e9/.test(code),
    "the -1e9 sentinel is the specific thing that zeroed the gradient",
  );
});
