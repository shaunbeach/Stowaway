# Open Responses conformance

[Open Responses](https://www.openresponses.org/specification) is an open,
vendor-neutral description of the OpenAI Responses API, with an acceptance suite.
This page records how `/v1/responses` scores on that suite and where it differs
from the specification. [The server's APIs](server-api.md#responses) describes the
endpoint itself.

## Result

**Last run, 2026-09-15: 7 of 10 passed** on the HTTP and SSE tests. It has not
been run again since. The suite has 17 tests; the other seven need a WebSocket
transport, which this server does not have.

| Test | 2026-09-15 | Today |
|---|---|---|
| `basic-response` | pass | |
| `assistant-phase` | pass | |
| `response-output-phase-schema` | pass | |
| `streaming-response` | pass | |
| `system-prompt` | pass | |
| `tool-calling` | pass | |
| `multi-turn` | pass | |
| `compact-response` | fail (405) | the endpoint now exists; not re-run |
| `compact-missing-model` | fail (405) | a missing `model` is now refused by name; not re-run |
| `image-input` | fail (`unsupported_content`) | images now work on a model with a vision encoder; not re-run |

The run used the dense Qwen 3.5 2B at 4 bits on TinyTitan's M3 and the suite's
`master` branch. It checks the protocol, not speed.

Seven tests are left out of the score: `websocket-response`,
`websocket-sequential-responses`, `websocket-continuation`,
`websocket-reconnect-store-false-recovery`,
`websocket-previous-response-not-found`,
`websocket-failed-continuation-evicts-cache` and `websocket-compact-new-chain`.

## Where the server differs

| Specification | This server | Why |
|---|---|---|
| WebSocket transport (optional) | not implemented, not planned | One local model gains nothing from a persistent socket. Continuing a conversation without re-reading it is the prompt cache's job. |
| A stream **must** end with `[DONE]` | ends with `response.completed`, `response.incomplete` or `response.failed` | OpenAI's own Responses API sends no `[DONE]`. The suite skips the marker on HTTP and rejects it on WebSocket, so it contradicts its specification. |
| `allowed_tools`, which narrows the callable tools without changing `tools` | refused, like every named tool choice | The suite has no test for it. It would suit the prompt cache, because a changed tool list makes the server re-read the conversation. |
| `input_image` by `file_id` | refused | Images must be inline `data:` URLs. See [Images](../guides/images.md). |
| `input_file`, `input_audio` | refused | No model here takes them. |

`tool_choice: "required"`, hosted tools, logprobs and background responses are
covered in [What every protocol shares](server-api.md#what-every-protocol-shares).

## Two points for clients

- **Sampling values.** `temperature`, `top_p`, `presence_penalty` and
  `frequency_penalty` are always numbers in a `Response` object. They are the
  values the sampler used, including the model's own defaults when the request
  named none. `responseEchoesTheResolvedSampling` checks this.
- **Compaction.** `POST /v1/responses/compact` returns the caller's instructions
  unchanged, then one `compaction` item to send back as the start of the next
  `input`. See [Compaction](server-api.md#compaction-post-v1responsescompact).

## Running the suite

Run one test at a time. The suite starts all 17 in parallel, while this server
runs one generation and queues four, and answers the rest with 429.

```bash
# 1. the server: prints the exact command to run
tools/server_launcher.sh --client server --model qwen35-2b --bits 4 --dry-run

# 2. the suite; only zod is needed, the generated schemas are committed
git clone --depth 1 https://github.com/openresponses/openresponses.git
cd openresponses
node -e "const d=require('./package.json');require('fs').writeFileSync('package.json',JSON.stringify({name:'or',private:true,dependencies:{zod:d.dependencies.zod}},null,2))"
npm install

for id in basic-response assistant-phase response-output-phase-schema \
          streaming-response system-prompt tool-calling image-input \
          multi-turn compact-response compact-missing-model; do
  npx tsx bin/compliance-test.ts -u http://127.0.0.1:8080/v1 -k any \
    -m qwen3.5-2b_4-Bit --filter "$id" --json
done
```

Use `tsx` or Bun: Node alone cannot resolve the suite's imports. For
`image-input`, serve a model with a vision encoder and pass its ID.

The full dated notebook, with every intermediate measurement, is in git: `git show pre-cleanup-2026-12-21:docs/openresponses-conformance.md`.
