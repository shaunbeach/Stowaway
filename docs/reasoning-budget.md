# Thinking budget

A cap on how many tokens a model may spend thinking before it answers, as
llama.cpp has it (`--reasoning-budget`). **Off by default.** When the budget
runs out, an optional message is written into the thought, the model's
end-of-thinking tag follows, and the model goes on to its answer or tool call.

## Turning it on

For every request the server handles:

```bash
stowaway --reasoning-budget 8192
stowaway --reasoning-budget 8192 --reasoning-budget-message "Okay, time to stop thinking and write the answer."
```

The same two flags work on `TinyTitanServer` directly.

| Value | Meaning |
|---|---|
| `-1` | no limit (the default) |
| `0` | no thinking: an open thought is closed at once, with no message |
| `N` | at most N thinking tokens |

## Per request

A request can override the server's budget and message, each on its own.

Chat Completions (llama.cpp's field names):

```bash
curl -s localhost:8081/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini_4-Bit",
  "reasoning_budget_tokens": 16384,
  "reasoning_budget_message": "Wrap up and write the code.",
  "messages": [{"role": "user", "content": "..."}]
}'
```

`thinking_budget_tokens` is accepted as another name for
`reasoning_budget_tokens`; when both are sent, `reasoning_budget_tokens` wins.
`"reasoning_budget_tokens": -1` lifts a server budget for one request.

Anthropic Messages: `"thinking": {"type": "enabled", "budget_tokens": 8192}` is
enforced as a cap (it also picks the effort level, as before). `adaptive`, which
Claude Code sends by default, leaves the server's budget in place.

## What happens when it runs out

- The message is put on its own line (a blank line is added before it unless it
  already starts with a space or newline), then the end-of-thinking tag:
  `</think>` for Qwen, Ornith, LFM, Flint and Maxwell, `<channel|>` for Gemma 4,
  `<|end_message|>` for Inkling 2.
- The message is part of the thinking text, so it shows in the reasoning a client
  displays.
- After a forced close the model cannot open another thought in the same answer
  (Inkling would otherwise keep reopening one).
- Thinking counts toward `max_tokens`, as always.

## Seeing how long a model thinks

Each request's line in the server output ends with:

```
new_tokens=1040 thinking_tokens=300 reasoning_budget=300 budget_hit=1
```

`thinking_tokens` is what the model wrote inside its thought (the forced message
is not counted); `reasoning_budget` is -1 when there was none. The server prints
to its terminal, so keep a log to look back on:

```bash
stowaway 2>&1 | tee -a ~/.tinytitan/server.log
python3 tools/thinking_report.py ~/.tinytitan/server.log
```

The report gives the median and 75/90/95/99th percentile thinking lengths, the
minutes they take at the log's decode speed, and how often a budget cut in.

## Choosing a budget

More thinking helps less and less: 2k to 4k tokens adds more than 16k to 32k,
and a thought that is still running after a long time is more often stuck than
about to succeed. At about 11 tokens a second:

| Budget | Roughly | Suits |
|---|---|---|
| 4,096 | 6 min | agent steps, routine edits |
| 8,192 | 12 min | most coding tasks; a good safety net |
| 16,384 | 25 min | tricky bugs, algorithms |
| 32,768 | 50 min | hard one-off problems |

The best number is your own: a little above the 90th percentile of requests that
went well, from the report above. A lower `reasoning_effort` (where the model has
levels, such as Inkling 2) shortens typical thinking without cutting anything;
the budget is the backstop for runaways.

## Limits

- A request with a budget does not use the MTP speculative draft path (greedy
  Qwen only), since a forced token cannot replace a draft already guessed ahead.
- A request with a JSON schema ignores the budget: the schema's grammar decides
  every token.
- The fused greedy head (CLI only, not the server) cannot bar a reopened thought;
  there a reopened thought is closed again instead.
