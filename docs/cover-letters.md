# Cover letters that can't make things up

A cover-letter generator's worst failure is a confident claim that isn't true: a skill
you don't have, an inflated number, or the previous company's name left in. Offerpath
treats that as the thing to engineer against.

1. **Evidence, not the whole CV.** The CV is split into citable items (`B1`, `B2`, …), one
   per project bullet. Each item keeps its project's tech-stack line for retrieval.
2. **Retrieval.** The items closest to the job post are picked with rarity-weighted token
   overlap. Tools expand to their field, so a YOLOv8 bullet matches a "computer vision"
   role. A cap of two items per project stops one project from filling the letter.
3. **Drafting.** With a Gemini key, the model writes from those items only and must cite
   `[B#]` after every claim. Without a key, a template stitches the evidence sentences
   together verbatim.
4. **Checking.** Every draft is audited, whoever wrote it, and an LLM draft that fails
   gets one repair round with the issues fed back. The checks are:
   - every technology named must appear in the CV (with aliases such as Go↔golang);
   - every number must appear in the CV or the job post;
   - no other company from the database may be named;
   - the target company must be named;
   - every citation must exist.

**Measuring the guardrail.** A checker is only useful if it catches real mistakes without
crying wolf. `offerpath letter-eval` measures this with mutation testing. It drafts
letters for the 60 top local jobs, injects one failure of each type into each letter, and
counts how many the checker catches:

| Injected failure | Caught |
|---|---|
| Skill not in the CV | 100% |
| Changed or invented number | 97% |
| Another company's name | 100% |
| Target company missing | 100% |
| **False alarms on the clean letters** | **0%** |

The first run found two problems, and both were fixed:
- A false alarm: "Rails" in the job title *Software Engineer, Payment Rails* was read as a
  skill claim. Job titles and company names are now treated as quoted text, not claims.
- A test-harness bug: the mutation edited digits inside an ID instead of a figure.

The remaining 3% miss is a real limitation. A made-up figure that happens to appear in the
job post ("cut costs by 37%" when the post mentions 37) passes, because numbers are
checked against the post as well as the CV. The check is lexical, so it catches fabricated
facts. It does not catch exaggerated framing of true facts; that still needs a human read
before sending.

