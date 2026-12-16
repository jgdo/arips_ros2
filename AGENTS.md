# ARIPS ROS 2 agent instructions

- Target ROS 2 Lyrical. Run `colcon build` from the top-level colcon workspace, not this repository or an individual package. Leave `PYTHONPYCACHEPREFIX` unchanged.
- Use four spaces for Python indentation. For Python node entry points, spin the node and handle `KeyboardInterrupt`; do not manually call `destroy_node()` or `rclpy.shutdown()`.
- Set `ROS_DOMAIN_ID=42` before launching ROS nodes for isolated tests. When explicitly testing an already-running system, use that system's ROS domain instead.

## Keep project knowledge in the repository

- Before working on a subsystem, consult its package README and use the [engineering notes index](docs/engineering-notes.md) to open only the topic files relevant to the task. Check current code and configuration before relying on a note.
- Before finishing a task, record any new, verified finding likely to matter again: a non-obvious interface contract, design rationale, recurring failure and fix, or reproducible validation method. Update the package README or other canonical docs when appropriate; otherwise update the relevant file in `docs/engineering/`. If no topic fits, create a focused file there and link it from the index. Correct stale entries in place and link to source or tests rather than duplicating configuration. If there is no durable finding, do not add an entry.
- Treat tracked notes as shareable. Write from verified facts using repository-relative paths and generic placeholders. Never copy raw agent memory, transcripts, or logs. Omit credentials, personal information, private endpoints or network topology, machine-specific paths or identifiers, and private datasets or links. Review any documentation diff for accidental disclosure before staging or sharing it.
