# merlin.agent.codex

Runs one Codex turn in a workspace and reports how it ended. It drives either of Codex's native interfaces:

| Runner | Interface | Process model |
| --- | --- | --- |
| `exec` (default) | `codex exec --json` / `codex exec resume` | one CLI process per turn |
| `sdk` | Codex Python SDK, `openai_codex.Codex` (`pip install openai-codex`) | one `codex app-server` for the whole run |

Both take a `TurnRequest` and return the same `TurnOutcome`. The outcome holds the status, thread id, normalized events, final message, token usage and error. Callers do not depend on which runner ran. This layer knows nothing about rounds, grading or experiments; the rest of [`merlin.agent`](../README.md) builds on it.

```python
from merlin.agent.codex import CodexSettings, TurnRequest, create_runner

runner = create_runner(CodexSettings(effort="low"), workspace, "Be brief.")
outcome = runner.run_turn(TurnRequest("Fix the failing test.", None, turn_dir, timeout_s=600))
print(outcome.status.value, outcome.usage, outcome.final_message)
runner.close()
```

## How a turn ends

`TurnStatus` is decided by `turn.classify`, in this order:

1. `timed_out`: the turn was cut off. The edits stay.
2. `quota_exhausted`: a usage or spend limit was hit.
3. `rate_limited`: rejected before doing any work.
4. `completed`: the turn ended normally.
5. `did_not_run`: never started (binary, login, arguments).
6. `failed`: ended with an error after doing work.

`TurnStatus.graded` says whether the workspace is worth grading: completed, timed out or failed.

Every turn leaves `prompt.md`, `argv.json` (CLI), `events.raw.jsonl` (every line as received, written before parsing), `events.jsonl` (normalized `AgentEvent`s) and `final.json` in its `turn_dir`.

Token usage follows Codex's own definitions:

- `cached_input_tokens` is part of `input_tokens`.
- `reasoning_output_tokens` is part of `output_tokens`.
- A turn that ends without reporting usage has `usage = None`, never zero. The architect then marks the run total as a lower bound (`usage_complete: false`).
- `codex exec resume` reports the thread's running total, so pass the previous total as `TurnRequest.thread_usage` to get this turn's own spend.

## Threads and prompt caching

With `codex.thread = "continue"` (the default), every round resumes the same Codex thread. Codex rebuilds each request as an exact extension of the previous one, so a continued thread keeps the prompt cache warm. The architect sends the task once per thread; later rounds send only the brief.

For that reason, fixed rules go into the **developer instructions** (the `instructions` passed to `create_runner`; each role builds them in `subagents.Subagent.instructions`), not into each prompt. For the same reason, the thread is dropped when any setting in `CodexSettings.fingerprint()` changes: model, effort, sandbox, network, hidden paths, toolset or config overrides.

With `"fresh"`, each round starts a new thread and gets the task plus the brief. A thread is also dropped after a turn fails with a full context window. Codex compacts long threads by itself before that point.

## Sandbox

Agent commands run under a Codex **permission profile** (`sandbox.permission_profile`). This replaces `--sandbox`, which would override profiles. The profile:

- extends the built-in `:workspace` profile, or `:read-only` when `sandbox` is `read-only`
- denies reads of every `codex.deny_read` path and of the login and session files in `CODEX_HOME`. It does not deny the whole directory, because Codex runs its sandbox helper from `CODEX_HOME/tmp`
- turns network on or off with `codex.network`
- is combined with `approval_policy = "never"`, so a blocked command fails instead of asking for approval

This was checked with `codex sandbox` on 0.167.1:

- reading a denied path returns "Permission denied"
- writes outside the workspace and `/tmp` hit a read-only file system
- network is off unless enabled

Keep graders outside the workspace, and list their directory in `deny_read`. `RunConfig.validate` refuses a grader whose working directory is inside the workspace.

## Tools

The agent starts with the smallest useful toolset: Codex's shell (`exec_command`) and `apply_patch`. Everything else is a `Toolset`, which both runners translate into the same Codex config (`overrides.config_entries`).

In a `merlin.agent` run the toolset is built from the experiment's grant (see [`../README.md`](../README.md)), never written by hand. The `tools` section below is how this layer is configured when it is used on its own (`CodexSettings.from_dict`).

```json
"tools": {
  "enable": ["web_search"],
  "skills": ["skills/public-check"],
  "mcp": {"calc": {"command": ["python3", "calc_server.py"], "tools": ["add"], "env": {}, "timeout_s": 120}}
}
```

| To | Do this |
| --- | --- |
| give the agent a script or CLI | add a **skill** directory: a `SKILL.md` with `name` and `description` front matter, plus its files |
| give the agent typed tools | add an **MCP server** under `mcp`, with `tools` as an allowlist |
| turn a Codex capability back on | add its name to `enable` |
| remove a tool | delete it from the config; anything not listed stays off |

- **Skills** are copied into `<workspace>/.agents/skills/<name>/` at every start and resume, where Codex lists them for the agent. The agent runs their scripts through the shell, so they run inside the sandbox and `deny_read` applies to them. Prefer a skill when a tool is a command.
- **MCP servers** are started by Codex *outside* the sandbox. In a check with 0.167.1, a server read a file the permission profile denies to the agent. Use them only for tools that need to run outside the sandbox. The audit checks every MCP call, including its arguments. Declared servers are pre-approved (`default_tools_approval_mode = "approve"`), because `approval_policy = "never"` refuses MCP calls that still need approval. A server that fails to start fails the turn (`required = true`).
- **Switches** (`python -m merlin.agent tools CONFIG` lists the granted ones with the Codex keys they set) are all off unless enabled:

  | Switch | What it adds |
  | --- | --- |
  | `web_search` | hosted web search; it runs on OpenAI's side, so `network: false` does not stop it |
  | `apps` | ChatGPT app connectors, including an internet search connector |
  | `plugins` | installed Codex plugins and their skills |
  | `bundled_skills` | skills shipped with Codex (imagegen, openai-docs, ...) |
  | `image_generation`, `view_image`, `goals`, `memories`, `sleep`, `user_input` | the Codex tools of those names |
  | `project_docs` | `AGENTS.md` files from the repository around the workspace; a run directory inside this repo would otherwise pick up Merlin's own `AGENTS.md` |

The toolset is part of the thread fingerprint. Changing it, including editing a skill's files, starts a new thread, because the tool list is part of the cached prompt prefix.

After a thread's first turn, `session.observe` reads the tool list Codex actually sent from the thread's session file (`$CODEX_HOME/sessions/.../rollout-*-<thread>.jsonl`). The architect's turn step writes that list to `toolsets/<thread>.json` and warns about any tool whose switch is off. `status` prints the record. This catches tools that a newer Codex version adds by default.

What real runs on 0.167.1 showed:

- Without these switches, the requantize agent had web search, image generation, goal tools, plugin installs and `request_user_input`. With them it has 16 tools, and the same task used about 50k tokens instead of 77k (one run each).
- Codex's sub-agent tools (`collaboration.*`) come from the model's defaults, and no config key removed them.
- The user's own `$CODEX_HOME/AGENTS.md` is always included.

## Modules

| Module | Responsibility |
| --- | --- |
| `settings.py` | `CodexSettings`: runner, model, sandbox, hidden paths, tools; reading and validating the `codex` and `tools` config sections |
| `turn.py` | `TurnRequest`, `TurnOutcome`, `TurnStatus`, the `Runner` protocol, `classify` |
| `events.py` | `AgentEvent`, `Item`, `Usage`; translation of `codex exec --json` lines |
| `runners/exec.py` | `CodexExecRunner`: argv for `exec` and `exec resume`, streaming, timeout kill of the process group |
| `runners/sdk.py` | `CodexSdkRunner`: `thread_start` / `thread_resume` / `turn().stream()`, interrupt on timeout, per-turn usage from thread totals |
| `sandbox.py` | the permission profile and the private files in `CODEX_HOME` |
| `tools.py` | switches, skills and MCP servers, and the Codex config entries for them |
| `overrides.py` | one list of Codex config entries, rendered as `-c` flags or as the SDK's `config=` dict |
| `session.py` | reads a thread's session file back: the tools and skills Codex actually exposed |
| `transcript.py` | raw and normalized JSONL recorders, atomic JSON writes |

Nothing here imports the rest of `merlin.agent`; `tests/unit/agent/test_agent_layering.py` checks that.
