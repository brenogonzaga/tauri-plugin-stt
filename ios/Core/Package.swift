// swift-tools-version:5.5
import PackageDescription

/// Framework-free half of the iOS plugin.
///
/// Split out so it can be built and tested with plain `swift test` on
/// macOS: the plugin target itself pulls in Tauri and UIKit and only
/// compiles for an iOS destination.
let package = Package(
    name: "SttCore",
    platforms: [
        .macOS(.v10_13),
        .iOS(.v13),
    ],
    products: [
        .library(name: "SttCore", targets: ["SttCore"])
    ],
    targets: [
        .target(name: "SttCore"),
        .testTarget(name: "SttCoreTests", dependencies: ["SttCore"]),
    ]
)
