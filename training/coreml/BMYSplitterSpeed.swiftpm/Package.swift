// swift-tools-version: 5.9
// BMY splitter speed test: an app playground. Open this folder in Xcode (or Swift Playgrounds on iPad) and run on a device.
import PackageDescription
import AppleProductTypes

let package = Package(
    name: "BMYSplitterSpeed",
    platforms: [.iOS("17.0")],
    products: [
        .iOSApplication(
            name: "BMY Splitter Speed",
            targets: ["AppModule"],
            bundleIdentifier: "com.taddm.bmysplitterspeed",
            displayVersion: "1.0",
            bundleVersion: "1",
            appIcon: .placeholder(icon: .bolt),
            accentColor: .presetColor(.orange),
            supportedDeviceFamilies: [.pad, .phone],
            supportedInterfaceOrientations: [.portrait, .landscapeRight, .landscapeLeft, .portraitUpsideDown(.when(deviceFamilies: [.pad]))]
        )
    ],
    targets: [
        .executableTarget(
            name: "AppModule",
            path: ".",
            exclude: ["README.md"],
            resources: [.copy("BMYSplitter.mlpackage")]
        )
    ]
)
