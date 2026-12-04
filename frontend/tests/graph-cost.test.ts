/* The editor's cost estimate, on the same graph the server test reads.

   These two implementations exist on purpose - one runs in the browser while a graph is being
   dragged, the other refuses a save - and they drifted exactly where drift is invisible: the
   browser's shape pass ignored a Conv2D's stride, so a 64x10x10 plane was charged as 64x20x20
   and the owner's own model read 1465 MB / 8.28M parameters against the server's 776.9 MB /
   2.14M. The readout refused a graph the server would accept.

   So the numbers below are the server's numbers for this graph, not the browser's: params
   2,137,332, 776.9 MB at batch 1024, 9,950,720 multiply-adds. If the browser estimate moves,
   this fails, and the fix is decided by which side is right rather than by whichever ran. */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import test from "node:test";

import { estimateGraph } from "../src/train/graphCost.ts";
import type { GraphDef } from "../src/train/jaxGraph.ts";

const here = dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(
  readFileSync(join(here, "../../tests/fixtures/graphs/experimental-general-purpose.json"), "utf8"),
) as { definition: GraphDef };

test("the owner's graph costs what the server says it costs", () => {
  const cost = estimateGraph(fixture.definition, 20, 20, 1024);
  assert.equal(cost.params, 2_137_332, "parameters");
  assert.ok(
    Math.abs(cost.memoryMb - 776.9) < 0.5,
    `memory ${cost.memoryMb.toFixed(1)} MB against the server's 776.9`,
  );
  // The estimate counts multiply-adds twice, once per operand; the server reports MACs.
  assert.equal(cost.flops / 2, 9_950_720, "multiply-adds");
});

test("a stride-2 convolution halves the grid, so the fusion layer is 8128 wide", () => {
  const cost = estimateGraph(fixture.definition, 20, 20, 1024);
  // 6400 lethal + 1600 objective + 128 extras. Reading 32,128 here meant the conv kept its
  // 20x20 grid and the flatten carried 25,600 features instead of 6,400.
  const fusion = 8_128;
  const fuseParams = fusion * 256 + 256;
  const rest = 3_200 + 32_896 + 516 + 896 + 18_496 + 304;
  assert.equal(cost.params, fuseParams + rest);
});

test("memory grows with the batch, which is why 1024 is the number the form shows", () => {
  const small = estimateGraph(fixture.definition, 20, 20, 512);
  const large = estimateGraph(fixture.definition, 20, 20, 1024);
  const perSample = large.memoryMb - small.memoryMb;
  assert.ok(perSample > 100, `batch 512 -> 1024 added ${perSample.toFixed(1)} MB`);
  assert.ok(large.memoryMb > small.memoryMb);
});
