# Codex runner

The Codex adapter runs one author or reviewer turn in a workspace. The CLI runner starts a process for each turn. The SDK runner uses the Python SDK and an app server for the run. Both return a `TurnOutcome` with status, thread identity, events, usage, tool calls and final message.

| Setting | Effect |
| --- | --- |
| `codex.runner` | Select `exec` or `sdk` |
| `codex.cli_version` | Require a particular CLI version for reproducibility |
| `codex.thread` | Resume the conversation across rounds or start a fresh thread each round |
| `codex.helpers` | Set the number of concurrent helper agents |
| `codex.deny_read` and `codex.network` | Hide paths from the author's commands and set their network access |

A change to model, tools or other thread configuration starts a new thread. Each turn directory includes `prompt.md`, normalized events and `final.json`. Usage is a lower bound when a runner or helper cannot report all token counts.

An author's commands read the system, this checkout, the tools that the machine's `MERLIN_*` settings name, the run folder and the inputs the task hands over. No other path on the machine exists for them, and their temporary files go to the run's `scratch` folder. `codex.deny_read`, the run's hidden paths and `MERLIN_AGENT_DENY` in `.env` hide what lies inside those folders: list there what a tool folder holds beside the tool, such as vendor kernels or RTL. A graded compile is confined by the same rule, with the files it is handed and a temporary folder of its own.

Experiment grants select Merlin's broker tools and available skills. The broker validates arguments and injects declared tool inputs. Keep graders outside the candidate workspace. Use `merlin agent doctor CONFIG` to check the local CLI, tools and permission profile before starting a run. [Experiment configuration](../README.md)
