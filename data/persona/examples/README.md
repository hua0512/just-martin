# Example personas

Three complete characters that run on the same binary with no code changes:

| Directory | Character | Language | Joins in unasked | Memory | Starts conversations |
| --- | --- | --- | --- | --- | --- |
| `june` | Warm companion | English | Often (`lively`) | Associative | Follow-ups and idle check-ins, once proactive messages are enabled |
| `azhe` | Terse tech geek | Chinese | Sometimes (`balanced`) | Associative | Never |
| `nora` | Quiet work-group colleague | Spanish | Rarely (`quiet`) | Only when the past comes up | Never |

Try one with `PERSONA_DIR=data/persona/examples/june just-martin sim`.

To make your own, copy a directory, then edit `soul.md`, `few_shots.md`, `styles/`, `reinforce.md` and `persona.json`. Leave `protocol.md` as it is: it describes the engine, not the character, and is the same file in every persona. Per-chat masks go in a `masks/` directory next to it. Set your timezone there (`"timezone": "Europe/Madrid"`) or with `JUST_MARTIN_TZ_OFFSET_HOURS`; follow-ups need it to know when a plan is over.
