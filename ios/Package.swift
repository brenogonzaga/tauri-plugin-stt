// swift-tools-version:5.3
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "tauri-plugin-stt",
    platforms: [
        .macOS(.v10_13),
        .iOS(.v13),
    ],
    products: [
        // Products define the executables and libraries a package produces, and make them visible to other packages.
        .library(
            name: "tauri-plugin-stt",
            type: .static,
            targets: ["tauri-plugin-stt"]),
    ],
    dependencies: [
        .package(name: "Tauri", path: "../.tauri/tauri-api"),
        .package(name: "SttCore", path: "Core"),
    ],
    targets: [
        // Targets are the basic building blocks of a package. A target can define a module or a test suite.
        // Targets can depend on other targets in this package, and on products in packages this package depends on.
        .target(
            name: "tauri-plugin-stt",
            dependencies: [
                .byName(name: "Tauri"),
                .product(name: "SttCore", package: "SttCore"),
            ],
            path: "Sources",
            resources: [
                .process("PrivacyInfo.xcprivacy")
            ])
    ]
)
