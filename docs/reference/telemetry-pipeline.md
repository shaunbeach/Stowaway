# How the telemetry fits together

One set of counters in the engine, three ways out of the server, and two programs
that read them. Everything stays on the Mac, and none of it holds prompt or reply
text.

```mermaid
flowchart LR
    E["Engine<br/>counters for each layer,<br/>times for each stage"] --> SSE["GET /v1/telemetry<br/>live readings"]
    E --> M["GET /metrics<br/>totals and recent requests"]
    E --> R["server.jsonl<br/>run and request"]
    SSE --> APP["Stowaway.app<br/>Live, Layers"]
    M --> APP2["Stowaway.app<br/>every 5 s"]
    MAC["macOS and macmon<br/>memory, heat, power"] --> APP2
    APP2 --> S["samples.jsonl<br/>sample"]
    R --> DB["stowaway-stats<br/>read-only SQLite"]
    S --> DB
    DB --> H["Stowaway.app<br/>Requests, Trends, Compare, Explore"]
    DB --> Q["You, or the model"]
```

| Way out | What | Lasts | Described in |
| --- | --- | --- | --- |
| `GET /v1/telemetry` | a stream of readings, every 0.4 s while a reply is made | while someone is connected; with nobody connected nothing is sampled | [Live telemetry](server-api.md#live-telemetry) |
| `GET /metrics` | one JSON document: totals, memory, generations in progress, the last 32 requests | until the server stops | [Timings and metrics](server-api.md#timings-and-metrics) |
| `~/.tinytitan/telemetry` | a line for each run and request, and the app's samples | until the size cap | [Telemetry records](telemetry-records.md) |

The engine adds to its counters with relaxed atomics whether or not anyone is
watching. A reader never resets them: it keeps the totals it last saw and takes the
difference. (`/metrics` gives SSD reads for cache misses alone; the other two also
count what reading a long prompt stages.) A record is written after the reply, off the thread that answers, and a
write that fails is reported once and dropped.

## How the app connects

`Stowaway.app` starts no server and sends a model nothing. It reads from three places:

1. **The live stream.** The page in the window connects to
   `http://127.0.0.1:8081/v1/telemetry` itself, and keeps trying when the server is
   not there. The server's name at the bottom left points it at another address. The
   route is the only one that answers pages from another origin
   (`Access-Control-Allow-Origin: *`), which is what lets the window read it, and
   any page open in a browser on this Mac too: it holds speeds, sizes and the
   model's name.
2. **`/metrics`**, every five seconds, of port 8081, and of the followed one if that is
   another on this Mac. With it go the readings of the Mac itself: memory, swap and the
   thermal level from macOS, and temperatures and power from
   [`macmon`](https://github.com/vladkens/macmon) if it is installed in
   `/opt/homebrew/bin` or `/usr/local/bin`. That is one `sample` record for each
   server.
3. **The records.** Requests, Trends, Compare and Explore run
   `tools/stowaway_history.py`, a copy of which is inside the app, with `/usr/bin/python3`. It uses the same code and
   the same rules as `stowaway-stats`, and answers in JSON.

The window is WebKit around the page in `ui/`, at `stowaway://app/`. Only that window
has the address, and the app answers it without a network port:

| Address | Answer |
| --- | --- |
| `/` and the page's files | the built page, from inside the app |
| `/mac` | the last ten minutes of this Mac's readings |
| `/history/requests`, `request`, `setups`, `trends`, `compare` | the recorded history |

The page is built ahead of time and committed as `ui/dist`, so neither the app nor the
server needs Node.js. The server offers the same page at `/` for a browser, with Live
and Layers and a box to test a prompt with
([the page in a browser](server-api.md#web-dashboard)).

A server from before the live readings answers 404 for the stream. The app says so,
and still shows its memory, and the Mac's.

## Where the code is

| Part | Path |
| --- | --- |
| Counters | `sources/TinyTitan/Runtime/Inference/ModelTelemetry.swift` |
| Live stream | `sources/TinyTitanServer/Core/Telemetry/` |
| `run` and `request` records | `sources/TinyTitanServer/Core/Telemetry/Records/` |
| Window, `sample` records, `macmon` | `sources/StowawayApp/` |
| Page | `ui/src/` |
| `stowaway-stats`, and the app's questions | `tools/stowaway_stats.py`, `tools/stowaway_history.py` |

`tools/build_app.sh <folder>` puts the app together from a finished build;
`tools/install_optimized.sh` calls it.
