/* One definition of what a program name is.

   Stored names predate the rule that spaces are not allowed - the seeded library has
   "Early game" and "Default". If the dialog slugifies while the comparison does not, then
   saving over your own program looks like a name you have never used, and pressing save
   creates a duplicate instead of updating. That happened: one save produced both
   "Early game" and "Early-game".

   So the canonical form is defined once, here, and both the dialog and the comparison use
   it. A name that already exists in the old form is recognised as the same program and is
   rewritten into the canonical form the first time it is saved. */

/** Letters, digits, dot, dash, underscore. Matches the server's rule. */
export const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$/;

/** The canonical stored form: trimmed, with runs of whitespace collapsed to one dash. */
export function programSlug(raw: string): string {
  return raw
    .trim()
    .replace(/\s+/g, "-")
    // Anything else the user typed that the server will not take is dropped rather than
    // rejected, so "Early game!" becomes "Early-game" instead of an error.
    .replace(/[^A-Za-z0-9._-]/g, "");
}

/** Whether two names refer to the same program, old form or new. */
export function sameProgramName(a: string | null | undefined, b: string | null | undefined): boolean {
  if (!a || !b) return false;
  return programSlug(a).toLowerCase() === programSlug(b).toLowerCase();
}

/** What a listing shows: `owner/name` with the name canonicalised. */
export function qualifiedName(owner: string | null | undefined, name: string): string {
  return owner ? `${owner}/${programSlug(name)}` : programSlug(name);
}
