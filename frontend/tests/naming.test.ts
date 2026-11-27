/* A name the owner already uses must resolve to the same program.

   The bug: the save dialog slugified "Early game" to "Early-game" but the comparison used
   the raw stored string, so pressing Save on your own program created a second row. Both
   `Early game` and `Early-game` existed, indistinguishable in the listing.

   These assertions are the contract the editor relies on to decide between update and
   create. The server implements the same rule in `clean_name`. */
import assert from "node:assert/strict";
import test from "node:test";

import { NAME_RE, programSlug, qualifiedName, sameProgramName } from "../src/reward/naming.ts";

test("the canonical form matches what the server stores", () => {
  assert.equal(programSlug("Early game"), "Early-game");
  assert.equal(programSlug("  spaced  out  "), "spaced-out");
  assert.equal(programSlug("v1.2_beta"), "v1.2_beta");
  // Dropped, not rejected, so one stray symbol does not lose the whole name.
  assert.equal(programSlug("early game!"), "early-game");
});

test("the old seeded form and the new form are the same program", () => {
  // This is the exact comparison that used to return false and duplicate the row.
  assert.equal("early game" === "early-game", false);
  assert.equal(sameProgramName("Early game", "Early-game"), true);
  assert.equal(sameProgramName("Default", "default"), true);
});

test("different names stay different", () => {
  assert.equal(sameProgramName("early-game", "mid-game"), false);
  assert.equal(sameProgramName("early-game", ""), false);
  assert.equal(sameProgramName(null, "early-game"), false);
});

test("a canonical name is stable under re-slugging", () => {
  const once = programSlug("Early game");
  assert.equal(programSlug(once), once);
});

test("the accepted characters are the ones the server accepts", () => {
  assert.equal(NAME_RE.test("early-game"), true);
  assert.equal(NAME_RE.test("v1.2_beta"), true);
  assert.equal(NAME_RE.test("early game"), false, "spaces are canonicalised away, not accepted");
  assert.equal(NAME_RE.test(""), false);
});

test("a listing shows owner and canonical name", () => {
  assert.equal(qualifiedName("admin", "Early game"), "admin/Early-game");
  assert.equal(qualifiedName(null, "Default"), "Default");
});
