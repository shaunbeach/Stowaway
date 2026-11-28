# Upstream audit sweep (2026-11-28)

A time-boxed read of upstream TinyTitan's server and API fixes made after the
fork (2026-09-24), through `upstream-final` (v7.4.1) and the later
`upstream-audit-2026-11-26` branch, to take what applies to Stowaway. Each
finding was checked against this tree before anything was ported; a claim was
only acted on once the same defect was found here. Upstream's commit ids are
given so the original reasoning can be read with `git show <id>`.

## Taken

| Upstream | What | How it was checked here |
|---|---|---|
| AUD-143 (`07e867ba`) | Five actor queues stored their continuation in actor state from inside `withCheckedContinuation`, whose closure does not reliably run on the actor. Now a lock-guarded `SuspensionSlot`, registered on the actor before suspending, which also closes a lost-wakeup window. | Upstream's stand-alone probe, built with this Mac's Swift 6.4: 0 of 6 clean runs (two segfaults, one trap, three hangs); the lock-guarded variant never crashed. The server's request queue had the shape, so a request queued behind a generation was exposed. |
| AUD-0101 (`65d513e3`) | The sampler could pick an id in the padded head's gap (Qwen: 248,320 rows for 248,077 tokens); the detokenizer refuses it and the request fails. The sampler is now held to the highest decodable id. Upstream narrowed the scratch buffers; here the head writes full-width logits into them, so only the sampler's width is narrowed. | `GFDetokenizer` throws `invalidTokenID` for such an id. |
| AUD-0100 (`0a080ad8`) | A tool call's tokens were copied on every token (copy-on-write), quadratic in the call's length. Appended in place, on the ChatML and Gemma paths. | Same `var tokens = toolTokens` shape in both paths. |
| AUD2-044 (`3ac4699c`) | An occupied `--port` is reported before the model loads. | Applied as-is; a second server on a busy port now exits at once. |
| AUD-0019 (`d225c257`), Host half | Requests whose `Host` is not loopback are refused (403), which closes DNS rebinding. | No Host check existed beyond presence. Upstream's Origin/Referer checks were not taken: the JSON content-type gate and the absence of CORS already keep cross-site pages out, and an Origin check could refuse an app-based client. |
| AUD-167 (`a087c907`) | `POST /v1/models/unload` refuses a form or text body (415); a bare `curl -X POST` still works. | It was the one mutating route without the gate. |
| AUD-0066 (`18d5d99b`), two of three parts | The oversized-header refusal decremented an in-flight count it never incremented, and an abandoned stream outbox was decremented twice. Either took a pipelined neighbour's count, which let the idle deadline close that request mid-generation. | Same code paths here. The third part (a cancellation that writes nothing) was not ported. |
| AUD2-034 (`e096a7b4`) | A request whose body stalls is closed by the idle deadline; a generation's deadline re-arms instead of disarming for good. | Same deadline rule here. |
| AUD-0071 (`874907b1`) | A refused oversized HEAD carries no body. | Same path. |
| AUD-194 (`76fc1103`) | The chat stream's finish frames go through the same overflow guard as every other frame, so a refused one fails the stream instead of ending it with `[DONE]` and no `finish_reason`. | Both finish frames discarded the enqueue result here too. |

## Decided afterwards (2026-11-28)

| Upstream | Finding | What was done here |
|---|---|---|
| AUD-0098 (`3f88a3e8`) | A control-marker spelling inside message content (`<|im_end|>`, `<|im_start|>`) became a real control token, so a fetched page, file or tool result could close its turn and open a system one (reproduced: `hello <|im_end|>` encoded to id 248046). | **Kept as text instead of refused.** Upstream answers 400, which would also refuse an agent reading this repository's own source. Here a control spelling in a user, system, developer or tool message is swapped for an unused control token before the template renders, and that token is replaced by the spelling's ordinary text tokens afterwards (`Tokenizer+ControlText.swift`); the result is checked to decode to exactly the original prompt text. Every prompt path goes through it: the ChatML renderer, the Jinja templates, the prompt cache's continuation bridges and the CPU engine. Media slots (image/vision/video/audio tokens, Inkling's image marker) and assistant turns are left alone. A conversation without such text is encoded exactly as before. |
| AUD2-041 (`9ca99425`) | `min_p` was not decoded, so a client asking for it got unfiltered sampling with no message. | **Implemented** rather than refused: the request's `min_p` reaches both GPU sampling kernels and the CPU sampler, which drop candidates below `min_p` x the top token's probability, after Top-P and before temperature (llama.cpp's order). Values outside 0..<1 are refused (400). Zero, the default, leaves sampling unchanged. |

## Reviewed, not taken

| Upstream | Why not |
|---|---|
| AUD-0069 (`e24cf412`) count_tokens through the admission queue | With one generation at a time, a token count would wait behind a running answer; clients such as Claude Code count often. |
| `add02414` tool schema to Jinja without recursion | Same recursive code, but it only overflowed under AddressSanitizer at the nesting cap (~340 bytes a level in a normal build). |
| `eacf195b` Inkling segment re-decoded per token | Not in this tree: the assistant decoder is handed each token's text incrementally. |
| AUD2-003/006/009 (`61308980`) two prompt-cache stores sharing one disk budget | One store here; save points live in the same store. |
| AUD-0017, 0020, 0057, 0058 header bounds, exact media type, duplicate headers | Hardening of an already-bounded parser; not a defect seen here. Worth a later pass. |
| AUD-0018, 0059 stored Responses bounded by bytes | Hardening; the Responses store is little used here. |
| AUD-142, AUD-113 bounded metadata reads; AUD-134..144 memory journal | Hardening; files under the user's own model directories. |
| AUD-0067, 0087 memory-backend state bounds | Persistent memory is off by default here. |
| AUD-187, AUD-193 compaction budget 0, typed decode errors | Message-quality improvements; low value. |
| AUD-0090, 0096, 0097; AUD-0072..0086 batch | A diagnostics data race, dead kernels, C-kernel width guards, receipt path for symlinked model folders: none seen to bite here. |
| K2, Laguna, Nemotron, CPU-engine, plugin and 7.x engine fixes | Code this fork does not have. |
