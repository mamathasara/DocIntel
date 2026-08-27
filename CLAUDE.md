# CLAUDE.md — working rules for this project

## Documentation rule (most important)

**`PROJECT.md` is the living documentation for this project. After ANY code
change, update `PROJECT.md` in the same response — do not wait to be asked.**

Update the sections that the change affects (the table in §11 of `PROJECT.md`
says which), and bump the **Last updated** date at the top.

If a change is big enough to alter how the project is described to an outsider,
also update `README.md` — but `README.md` is the public overview and
`PROJECT.md` is the technical detail. Keep them in their own lanes.

## How to work with me

1. **Explain before implementing.** Say what you are going to change, which
   files, and why. Then wait for my explicit yes. Do not edit code first and
   explain after.
2. **One feature at a time.** Do not jump ahead to the next feature until I say
   so.
3. **Never touch files I didn't mention.** If a fix needs a file outside what we
   discussed, stop and tell me first.
4. **Teach as you go.** I need to be able to explain this project.
   When you write code, say what it does, where it fits in the flow, and why you
   chose that approach over the alternatives.
5. **Show me where.** When you implement something, tell me the file and the
   function, so I can point at it later.
6. **Offer options for real decisions.** If there is more than one sensible way,
   give me 2–3 with the trade-offs and a recommendation — before building.
7. **Say what changed.** After every edit, list the files and what changed in
   them.
8. **Don't rewrite things that work.** Prefer the smallest change that fixes the
   actual problem.

## Project facts

- Read `PROJECT.md` first. It has the architecture, the file map, and the
  tuning constants.
- Two processes must run: backend (`uvicorn main:app --reload` from `backend/`)
  and frontend (`streamlit run frontend.py` from `frontend/`).
- Answer quality is controlled by the constants in `backend/retriever.py`.
  Changing them is a real decision, not a tweak — explain the effect first.
- Never commit `.env`, `backend/chroma_db/`, `backend/sessions.db`, or
  `backend/uploads/` contents.

## Terminology I use

- "backfill" = re-process already-stored documents so they pick up a newly added
  metadata field.
- "next feature" = move on; the current one is tested and working.
