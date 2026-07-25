# Agent Working Notes

## Token/Context Budget

- Do not print full logs or full large files unless explicitly requested.
- Prefer bounded output commands: `sed -n '1,120p' <file>`, `tail -n 120 <log>`, `head -n 120 <file>`.
- Filter first, then print: `rg -n "<pattern>" <file>`, `rg -n "error|warn|traceback" <log>`.
- Check size before reading big files: `wc -l <file>`.
- Read long outputs in chunks and summarize findings instead of dumping raw text.
- For git history/diffs, start with compact views: `git diff --stat`, `git show --stat`.
- Default to summaries for command output; include full raw output only when explicitly requested.

## Project Rigor

- For optimizer or math-path changes, add at least one targeted regression test or numeric sanity check.
- For benchmarks or experiments, report seed, config path, and exact run command.

## Env

- Always run `conda activate oplora` before running any command that uses dependencies. Don't use `conda run -n oplora ...`.
- Don't rely on complex workarounds if your current environment does not have access to something that is normally (assumed to be) available to the user.
