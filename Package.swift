// swift-tools-version:6.3
import PackageDescription

/// The language standard this package is written to.
///
/// Swift 6 language mode is set below (`swiftLanguageModes: [.v6]`); these are
/// the upcoming features that are not yet default in that mode and that the
/// tree is clean under. Enforced here rather than documented, so a target
/// added later cannot quietly opt out. The ones deliberately *not* adopted
/// (and why, with their measured diagnostic counts) are recorded in
/// `docs/contributing/swift-language-standard.md`.
let stowawayLanguageStandard: [SwiftSetting] = [
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("ImmutableWeakCaptures"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "Stowaway",
    platforms: [
        .macOS(.v26),
    ],
    products: [
        .library(name: "Stowaway", targets: ["Stowaway"]),
        .library(name: "StowawayFormat", targets: ["StowawayFormat"]),
        .library(name: "ContinuityCore", targets: ["ContinuityCore"]),
        .executable(name: "StowawayRepack", targets: ["StowawayRepack"]),
        .executable(name: "StowawayCLI", targets: ["StowawayCLI"]),
        .executable(name: "StowawayServer", targets: ["StowawayServer"]),
        .executable(name: "StowawayBench", targets: ["StowawayBench"]),
        .executable(name: "ContinuityDemo", targets: ["ContinuityDemo"]),
        .executable(name: "StowawayApp", targets: ["StowawayApp"]),
        .executable(name: "stowaway-memory", targets: ["StowawayMemoryTool"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
        .package(url: "https://github.com/apple/swift-nio.git", exact: "2.99.0"),
    ],
    targets: [
        .target(
            name: "StowawayFormat",
            path: "sources/StowawayFormat",
            swiftSettings: stowawayLanguageStandard
        ),
        // C99 + NEON for the inner loops where Swift's vector types do not
        // lower well. Kept deliberately small: one file, one entry point,
        // covered by the same tests as the Swift path it replaced.
        //
        // `-O2` for these kernels, which is *not* the build system's default:
        // SwiftPM's `swiftbuild` system compiles every C target at `-Os` in
        // release (the older native planner used `-O2`), and the difference on
        // the CPU int8 GEMV is 1.24x -- 2.06 against 1.66 ms per pass, min of
        // six interleaved rounds an arm, checksum identical
        // (390266.62). `.unsafeFlags` is the only way to set it, which is why
        // this package cannot be consumed as a dependency; Stowaway is an
        // application package and nothing depends on it. Raising Swift to
        // `-O3` was tried and rejected for the same constraint, having measured
        // the same as the release default (0.675 vs 0.680 ms).
        .target(
            name: "StowawayKernelsC",
            path: "sources/StowawayKernelsC",
            cSettings: [.unsafeFlags(["-O2"])],
            swiftSettings: stowawayLanguageStandard
        ),
        .target(
            name: "Stowaway",
            dependencies: [
                "StowawayFormat",
                "StowawayKernelsC",
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "sources/Stowaway",
            resources: [
                .copy("Metal"),
            ],
            swiftSettings: stowawayLanguageStandard
        ),
        .target(
            name: "StowawayRepackCore",
            dependencies: ["StowawayFormat"],
            path: "sources/StowawayRepack/Core",
            swiftSettings: stowawayLanguageStandard
        ),
        .executableTarget(
            name: "StowawayRepack",
            dependencies: ["StowawayRepackCore"],
            path: "sources/StowawayRepack/Command",
            swiftSettings: stowawayLanguageStandard
        ),
        .target(
            name: "StowawayCLICore",
            dependencies: ["Stowaway"],
            path: "sources/StowawayCLI",
            exclude: ["Command"],
            swiftSettings: stowawayLanguageStandard
        ),
        .executableTarget(
            name: "StowawayCLI",
            dependencies: ["StowawayCLICore"],
            path: "sources/StowawayCLI/Command",
            swiftSettings: stowawayLanguageStandard
        ),
        // Continuity: sessions, task memory and context assembly, in this
        // process. Depends on nothing at all, not even NIO, so it cannot
        // reach the network and cannot be reached from one.
        .target(
            name: "ContinuityCore",
            path: "sources/ContinuityCore",
            // Documentation that lives next to the code it describes. SwiftPM
            // treats any undeclared file under a target path as unhandled and
            // warns on every clean plan; excluding it says so explicitly and
            // leaves the file where it is. (`sources/StowawayCLI`'s
            // `exclude: ["Command"]` is the same mechanism.)
            exclude: ["README.md"],
            swiftSettings: stowawayLanguageStandard
        ),
        // Worked examples and a scale check for ContinuityCore. Not part of
        // the server; it exists so the package's claims can be run.
        .executableTarget(
            name: "ContinuityDemo",
            dependencies: ["ContinuityCore"],
            path: "sources/ContinuityDemo",
            swiftSettings: stowawayLanguageStandard
        ),
        // Agent memory: the model-facing surface (keys, tools, prompt
        // fragment, journal filter) over ContinuityCore. Depends on nothing
        // in the engine, so the serving path can use it without the memory
        // subsystem being able to reach back into inference, and on no
        // networking, so it cannot reach off the machine.
        .target(
            name: "StowawayMemory",
            dependencies: ["ContinuityCore"],
            path: "sources/StowawayMemory",
            swiftSettings: stowawayLanguageStandard
        ),
        // See and correct what the server remembers: list, show, delete.
        // Reads take no lock; writes need the workspace.
        .executableTarget(
            name: "StowawayMemoryTool",
            dependencies: ["StowawayMemory", "ContinuityCore"],
            path: "sources/StowawayMemoryTool",
            swiftSettings: stowawayLanguageStandard
        ),
        // The files of the built page, for the two that show it: the server
        // at `/`, and the app in its window.
        .target(
            name: "StowawayPage",
            path: "sources/StowawayPage",
            swiftSettings: stowawayLanguageStandard
        ),
        // The app: a window around the page, and the recorded history. It
        // talks to a server over loopback like any client, so it depends on
        // nothing of the engine.
        .target(
            name: "StowawayAppCore",
            dependencies: ["StowawayPage"],
            path: "sources/StowawayApp/Core",
            swiftSettings: stowawayLanguageStandard
        ),
        .executableTarget(
            name: "StowawayApp",
            dependencies: ["StowawayAppCore"],
            path: "sources/StowawayApp/Command",
            swiftSettings: stowawayLanguageStandard
        ),
        .target(
            name: "StowawayServerCore",
            dependencies: [
                "StowawayPage",
                "Stowaway",
                "StowawayMemory",
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOPosix", package: "swift-nio"),
                .product(name: "NIOHTTP1", package: "swift-nio"),
            ],
            path: "sources/StowawayServer/Core",
            swiftSettings: stowawayLanguageStandard,
            plugins: ["BuildStamp"]
        ),
        .plugin(
            name: "BuildStamp",
            capability: .buildTool(),
            path: "plugins/BuildStamp"
        ),
        .executableTarget(
            name: "StowawayServer",
            dependencies: ["StowawayPage", "StowawayServerCore"],
            path: "sources/StowawayServer/Command",
            swiftSettings: stowawayLanguageStandard
        ),
        .executableTarget(
            name: "StowawayBench",
            dependencies: ["Stowaway"],
            path: "sources/StowawayBench",
            swiftSettings: stowawayLanguageStandard
        ),
        .target(
            name: "StowawayValidationSupport",
            dependencies: ["Stowaway"],
            path: "sources/StowawayValidation/Support",
            swiftSettings: stowawayLanguageStandard
        ),
        .testTarget(
            name: "StowawayTests",
            dependencies: ["Stowaway", "StowawayFormat", "StowawayValidationSupport", "StowawayRepackCore", "StowawayCLICore"],
            path: "tests/Stowaway",
            resources: [.copy("Tokenization/Fixtures"),
                        .copy("Runtime/qwen38_tensor_names.txt"),
                        .copy("Runtime/ple_golden.json"),
                        .copy("Infrastructure/ModelIO/GGUF/GGUFDequantVectors.txt")],
            swiftSettings: stowawayLanguageStandard
        ),
        .testTarget(
            name: "StowawayRepackTests",
            // `StowawayFormat` directly: the manifest and resident-index validation
            // tests assert on those types rather than on JSON dictionaries.
            dependencies: ["StowawayRepackCore", "StowawayFormat"],
            path: "tests/StowawayRepack/Core",
            resources: [.copy("Support/qwen38_tensor_names.txt")],
            swiftSettings: stowawayLanguageStandard
        ),
        .testTarget(
            name: "ContinuityCoreTests",
            dependencies: ["ContinuityCore"],
            path: "tests/ContinuityCore",
            swiftSettings: stowawayLanguageStandard
        ),
        .testTarget(
            name: "StowawayMemoryTests",
            dependencies: ["StowawayMemory", "ContinuityCore"],
            path: "tests/StowawayMemory",
            swiftSettings: stowawayLanguageStandard
        ),
        .testTarget(
            name: "StowawayAppTests",
            dependencies: ["StowawayAppCore", "StowawayPage"],
            path: "tests/StowawayApp",
            swiftSettings: stowawayLanguageStandard
        ),
        .testTarget(
            name: "StowawayServerTests",
            dependencies: [
                "StowawayPage",
                "StowawayServerCore",
                "StowawayMemory",
                // `GenerationDefaults.Sampling`, so the mapper tests can pin
                // that an omitted field follows the served model's profile
                // rather than a hardcoded house default.
                "Stowaway",
                .product(name: "NIOEmbedded", package: "swift-nio"),
            ],
            path: "tests/StowawayServer",
            resources: [.copy("Fixtures")],
            swiftSettings: stowawayLanguageStandard
        ),
    ],
    swiftLanguageModes: [.v6]
)
