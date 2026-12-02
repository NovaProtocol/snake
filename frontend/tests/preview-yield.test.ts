/* The preview must not block the page.

   Nine episodes of up to 2,000 ticks is ~18,000 synchronous forward passes. Run in one go the
   training page froze for over three minutes: the renderer sat at 0.6% CPU, which is a blocked
   thread rather than a busy one, and no click, scroll or selection was delivered.

   `preview.ts` cannot be imported here - it pulls in the ONNX runtime, whose WASM module has no
   node-friendly entry - so this checks the source and the scheduling primitive it depends on,
   rather than re-implementing a fake model.
*/
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const source = readFileSync(join(here, "../src/train/preview.ts"), "utf8");

test("the preview offers a variant that yields between boards", () => {
  assert.match(source, /export async function playEpisodesAsync/);
  // A macrotask; `await Promise.resolve()` would drain microtasks and never paint.
  assert.match(source, /setTimeout\(\s*resolve\s*,\s*0\s*\)/);
});

test("that variant yields after every board, not once at the end", () => {
  const body = source.slice(source.indexOf("playEpisodesAsync"));
  const loop = body.slice(0, body.indexOf("return { runs }"));
  assert.match(loop, /await yieldToBrowser\(\)/, "one yield per episode");
  assert.match(loop, /onProgress/, "boards must appear as they finish");
});

test("every decision comes from the compiled model, and a versus tick waits for both", () => {
  // There is one inference path now. A synchronous variant would have to hold its own copy of
  // the network, which is exactly the arrangement that let a graph and its weights disagree.
  assert.doesNotMatch(source, /export function playEpisodes\(/);
  assert.match(source, /decideOnnx/);
  // Both snakes answer from the same pre-tick snapshot.
  assert.match(source, /await Promise\.all\(\[decideOnnx/);
});
