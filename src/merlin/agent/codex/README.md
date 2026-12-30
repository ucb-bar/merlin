# Codex runner

The Codex adapter runs one author or reviewer turn in a workspace. The CLI runner starts a process for each turn. The SDK runner uses the Python SDK and an app server for the run. The Claude runner starts `claude -p` for each turn with the same hidden paths, network rule and broker tools. Each returns a `TurnOutcome` with status, thread identity, events, usage, tool calls and final message.

| Setting | Effect |
| --- | --- |
| `codex.runner` | Select `exec`, `sdk` or `claude` |
| `codex.cli_version` | Require a particular CLI version for reproducibility |
| `codex.thread` | Resume the conversation across rounds or start a fresh thread each round |
| `codex.helpers` | Set the number of helper agents: at the same time with Codex, in one turn with Claude Code |
| `codex.deny_read` and `codex.network` | Hide paths from the author's commands and set their network access |

A change to model, tools or other thread configuration starts a new thread. Each turn directory includes `prompt.md`, normalized events and `final.json`. Usage is a lower bound when a runner or helper cannot report all token counts.

A Codex author's commands can read the workspace, rendered prompts, declared inputs, permitted Merlin modules, Python environment and compiler toolchain. Claude Code hides only what it is told to. A run with a Claude author therefore needs `MERLIN_AGENT_ALLOW`, the folders that this author may read, and Merlin hides everything else outside the system folders. Temporary files go in the run's `scratch` folder. Graded compiles get their own inputs and scratch space. The launch directory, Python search path and evaluation settings grant no extra access. Use `codex.deny_read` or `MERLIN_AGENT_DENY` to hide sensitive files inside a directory a command can read: `MERLIN_AGENT_DENY` holds paths joined by the path separator, and it is read from the environment and from the checkout's `.env`.

Experiment grants select Merlin's broker tools and available skills. The broker validates arguments and injects declared tool inputs. Keep graders outside the candidate workspace. Use `merlin agent doctor CONFIG` to check the local CLI, tools and permission profile before starting a run. The [agent package](../README.md) links to the pages on configuration.
