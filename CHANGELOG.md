# Changelog

## 0.2.1

- Works with `opami-protect` 0.3: the range is now `>=0.2.0,<0.4`. 0.2 keeps working; no code change.
- README: what a run without a `thread_id` sends, and how `labels_in_state` carries the label table.

## 0.2.0

- One label per person across the model calls of a conversation, through the SDK conversation. The `_rN`
  renaming (`[PERSON_1_r2]`) is gone.
- A conversation is the `thread_id` of the run (`thread_id:<id>`); `conversation_key` names another key or a
  function. No id: a fresh table for that call only; `shared_conversation=True` opts in to one shared table.
- `labels(id)`, `load_labels(labels, id)`, `forget(id)`; `labels_in_state=True` keeps the table in the graph
  state (off by default; it writes real values into the checkpoint store).
- One lock per conversation, a bounded store (`max_conversations`, never evicting a conversation in use), bounded
  masked-text memory per conversation, label tables capped at the API's limits (a table over the cap fails the
  call before the model call), loaded tables validated.
- Messages already masked in a conversation are not sent again.
- Needs `opami-protect>=0.2.0,<0.3`: `client.conversation()` first shipped in the Python SDK 0.2.0. `labels` is now
  a refused option.
