import Foundation
import TinyTitan

enum ServerLog {
    /// S32: requests log from concurrent tasks; serialize stderr writes so
    /// lines never interleave.
    private static let writeLock = NSLock()

    static func accepted(id: String, streaming: Bool) {
        write("request \(id) accepted streaming=\(streaming)")
    }

    static func queued(id: String) {
        write("request \(id) queued")
    }

    /// A request asked for a reasoning level the served model cannot render,
    /// and was answered with the nearest it can.
    ///
    /// Logged rather than returned: the whole point is that the agent keeps
    /// working, so this must not be an error, but an operator staring at a
    /// model that "ignores" `xhigh` deserves to see why. One line per
    /// request, and only when something actually changed.
    static func reasoningFallback(id: String, notes: [String]) {
        for note in notes {
            write("request \(id) reasoning: \(note)")
        }
    }

    static func generating(id: String) {
        write("request \(id) generating")
    }

    /// The timing fields go after `finish=`, so a script that splits the
    /// line on `completion=` or `finish=` reads what it always did.
    static func completed(id: String,
                          duration: Duration,
                          completion: ServerCompletion,
                          timings: RequestTimings? = nil) {
        let usage = completion.usage
        write("request \(id) completed in \(format(duration)) "
            + "prompt=\(usage.promptTokens) "
            + "cached=\(usage.promptTokensDetails.cachedTokens) "
            + "completion=\(usage.completionTokens) "
            + "finish=\(completion.finishReason)"
            + (timings.map { " " + $0.logFields } ?? ""))
        for trip in completion.watchdogTrips {
            watchdog(id: id, trip: trip)
        }
        // The model thought although the request rendered with thinking off.
        // Worth a line because the consequence is not obvious: those tokens are
        // billed, and a client that caps `max_tokens` sees an empty answer
        // rather than a short one. Counted, never quoted -- generated text does
        // not belong in a log line.
        if completion.unrequestedReasoning > 0 {
            write("request \(id) thinking off, but the model wrote "
                + "\(completion.unrequestedReasoning) characters of reasoning; "
                + "they are in reasoning_content, not content")
        }
    }

    static func failed(id: String,
                       phase: String,
                       status: UInt,
                       error: Error) {
        write("request \(id) failed phase=\(phase) status=\(status) "
            + "error=\(String(reflecting: error))")
    }

    /// Strip report for one request (TINYTITAN_STRIP_CLI_PROMPT on). The reminder
    /// and token counters are the early-warning signal: if a CLI changes its
    /// bloat template, "reminders=" drops to 0 or "prompt=" jumps back to the
    /// thousands, visible here without a model run.
    static func strip(stats: CLIStrip.Stats, promptTokens: Int) {
        write("strip v\(CLIStrip.version) "
            + "system=\(stats.systemDropped) "
            + "developer=\(stats.developerDropped) "
            + "toolRole=\(stats.toolRoleDropped) "
            + "tools=\(stats.toolsDropped) "
            + "toolCalls=\(stats.toolCallsDropped) "
            + "reminders=\(stats.reminderCharsRemoved)chars "
            + "messageFallback=\(stats.emptyMessageFallbacks) "
            + "requestFallback=\(stats.emptyRequestFallback) "
            + "prompt=\(promptTokens)")
    }

    /// Model residency transitions under --lazy-load / --idle-unload-seconds.
    /// Always logged rather than hidden behind a debug env var: a server that
    /// silently dropped several GB is exactly what an operator needs to see in
    /// the log when a later request is unexpectedly slow.
    static func residency(_ transition: String) {
        write("model \(transition)")
    }

    /// Thinking off was asked of a model that cannot turn it off (Inkling 2),
    /// so its lowest level was loaded instead. Logged once per load so a
    /// reader of the log knows why an "off" server still reasons.
    static func thinkingOffSubstituted(effort: ModelReasoningEffort?) {
        write("Stowaway reasoning off_unavailable used=\(effort?.rawValue ?? "on") "
            + "reason=\"this model cannot turn thinking off\"")
    }

    /// A `/v1/responses/compact` finished: which path produced the note and
    /// whether it fit.
    ///
    /// Worth a line because a compaction that quietly misses its budget, or one
    /// that fell back to trimming, is invisible in the caller's result — the
    /// window looks the same either way.
    static func compacted(id: String, mode: String, noteTokens: Int, budget: Int) {
        write("request \(id) compacted mode=\(mode) note_tokens=\(noteTokens) budget=\(budget)")
    }

    /// `" prompt_cache=<mode>"` for a backend that can describe its cache, and
    /// nothing at all for one that cannot.
    ///
    /// The residency lines run when a model loads, so the mode they name has to
    /// come from the backend that just loaded: the server's own flag would
    /// report the previous model's cache after a switch between a GPU install
    /// and a CPU one, which has no cache to report.
    static func promptCacheField(for backend: any ServerInferenceBackend) -> String {
        guard let described = backend as? any PromptCacheDescribing else { return "" }
        return " prompt_cache=\(described.promptCacheMode.rawValue)"
    }

    /// Memory subsystem events. Operational only: never a memory's contents,
    /// which can be anything the model chose to write.
    static func memory(_ detail: String) {
        write("memory \(detail)")
    }

    /// The watchdog configuration, once, at startup. On stderr beside the
    /// memory line rather than in the launcher's banner: the launcher prints
    /// its own box and an operator reading a server log needs to know what
    /// was watching without reconstructing the environment.
    static func watchdogStartup(_ summary: String) {
        write(summary)
    }

    /// A watchdog trip. Operational only: what was repeated, or what was
    /// too short, is in the reply the user already has, and generated text
    /// does not belong in a log line any more than a memory's contents do.
    static func watchdog(id: String, trip: WatchdogSet.Trip) {
        write("request \(id) watchdog \(trip.kind.rawValue) "
            + "\(trip.acted ? "stopped" : "observed") \(trip.message)")
    }

    private static func format(_ duration: Duration) -> String {
        let seconds = Double(duration.components.seconds)
            + Double(duration.components.attoseconds) / 1e18
        return String(format: "%.3fs", seconds)
    }

    private static func write(_ message: String) {
        let line = "[\(Date().formatted(.iso8601))] \(message)\n"
        writeLock.withLock {
            FileHandle.standardError.write(Data(line.utf8))
        }
    }
}