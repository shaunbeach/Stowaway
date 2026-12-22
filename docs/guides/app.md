# The Stowaway app

A window that shows what Stowaway is doing now and what it did before.

```bash
stowaway            # starts a model, as always
stowaway-app        # opens the window
```

`tools/install_optimized.sh` installs both. The app is `~/.tinytitan/bin/Stowaway.app`;
drag it to the Dock to keep it there. It needs nothing the installer did not.

| Tab | What it shows |
| --- | --- |
| **Live** (⌘1) | Writing speed, SSD reads and memory over the last 60 readings; context; where the experts came from; what the memory is used for; and **This Mac**: temperatures, heat, power, and the memory of all programs |
| **Layers** (⌘2) | Each layer's exact hits, SSD misses, HotRod stand-ins and slots, live and for the whole last reply |
| **Requests** (⌘3) | Every recorded request, newest first, by model and outcome. The chosen one in full: where its time went, how it compares with earlier replies like it, gaps between tokens, each layer, SSD reads, heat and temperature, and how the server was set up |

- **Requests** works with no model running. It reads the
  [telemetry records](../reference/telemetry-records.md) that every server writes,
  and changes none. What was not measured is left out: requests brought in from an
  old log have no token gaps and no figures for each layer.
- **Usual** speed is the middle of up to 200 earlier replies of the same model and
  HotRod budget whose prompt was between half and twice as long.
- **Temperatures and power** need [macmon](https://github.com/vladkens/macmon)
  (`brew install macmon`), which reads the sensors without a password. Without it
  they are left out; the heat level is macOS's own and is always there.
- While the app is open it records a sample every five seconds of each server on
  ports 8081 to 8083, and of the one it follows: memory, temperature, power and
  speed, no text. Turn that off with **Stowaway > Record Memory and Temperature**.
  While another program, such as Stowaway Monitor, records them, the app does not.
- **Live** and **Layers** follow the server on port 8081. Click the server's name at
  the bottom left to follow another, such as `127.0.0.1:8082`.
- The three small buttons above the server's name choose the appearance: like the Mac,
  light, or dark.
- **Record** keeps every live reading until you stop it, to save as CSV or JSON.
- Closing the window ends the app and leaves the model server running. The app
  sends a model nothing and starts no server.

The history is only in the app. In a browser, `http://127.0.0.1:8081/` has
**Live** and **Layers**, and a box to test a prompt with
([the dashboard](../reference/server-api.md#web-dashboard)).

## How it is put together

`sources/StowawayApp` is a WebKit window around the page in `ui/`. It answers the
page at `stowaway://app/`, an address only that window has: the page's files from
inside the app, `/mac` with its own readings, and `/history/…` from `tools/stowaway_history.py`, which reads the
records with the same code as `stowaway-stats`. Nothing listens on the network.
`tools/build_app.sh <folder>` puts the app together from a finished build.
