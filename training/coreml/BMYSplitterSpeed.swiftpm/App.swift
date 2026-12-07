// BMY splitter speed test (2026-12-07).
// Times the BMY 3-stem drum splitter (drums / perc / other, research prototype v4_c) on this device with Core ML:
// one analysis window = 7.8 s of audio = three bars of 4/4 at about 93 BPM or faster (slower songs need two windows).
// Measures: model compile, model load, first run, steady runs, and the app's memory footprint. Nothing leaves the device.
// The STFT / inverse STFT are not in the model (they would run in Swift with vDSP and cost a few ms); random audio is used,
// so the timing is real but the output is not meant to be listened to.
import SwiftUI
import CoreML
import os

@main
struct SpeedApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

enum Compute: Int, CaseIterable, Identifiable {
    case all, cpuGPU, cpuANE, cpu
    var id: Int { rawValue }
    var name: String {
        switch self {
        case .all: return "All (Neural Engine + GPU + CPU)"
        case .cpuGPU: return "CPU + GPU"
        case .cpuANE: return "CPU + Neural Engine"
        case .cpu: return "CPU only"
        }
    }
    var units: MLComputeUnits {
        switch self {
        case .all: return .all
        case .cpuGPU: return .cpuAndGPU
        case .cpuANE: return .cpuAndNeuralEngine
        case .cpu: return .cpuOnly
        }
    }
}

@MainActor
final class Runner: ObservableObject {
    @Published var log = ""
    @Published var busy = false

    func say(_ s: String) { log += s + "\n" }

    nonisolated static func footprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1e6 : -1
    }

    nonisolated static func randomArray(_ shape: [Int], scale: Float) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        let p = a.dataPointer.bindMemory(to: Float.self, capacity: a.count)
        var x: UInt32 = 12345
        for i in 0..<a.count {                       // cheap repeatable noise
            x = x &* 1664525 &+ 1013904223
            p[i] = (Float(x >> 8) / Float(1 << 24) - 0.5) * scale
        }
        return a
    }

    // The model ships as a plain folder ("BMYSplitterModel") so Xcode doesn't try to generate Swift code for it;
    // it is copied to a temporary ".mlpackage" before Core ML compiles it.
    func modelURL() -> URL? {
        guard let src = Bundle.module.url(forResource: "BMYSplitterModel", withExtension: nil)
                ?? Bundle.main.url(forResource: "BMYSplitterModel", withExtension: nil) else { return nil }
        let dst = FileManager.default.temporaryDirectory.appendingPathComponent("BMYSplitter.mlpackage")
        try? FileManager.default.removeItem(at: dst)
        do { try FileManager.default.copyItem(at: src, to: dst) } catch { return nil }
        return dst
    }

    func run(_ compute: Compute, runs: Int) async {
        busy = true
        defer { busy = false }
        say("── \(compute.name), \(UIDevice.current.model), iOS \(UIDevice.current.systemVersion)")
        say(String(format: "memory at start: %.0f MB (app footprint), %.0f MB still available", Self.footprintMB(),
                   Double(os_proc_available_memory()) / 1e6))
        guard let url = modelURL() else { say("model file not found in the app bundle"); return }
        do {
            var t = Date()
            let compiled = try await MLModel.compileModel(at: url)
            say(String(format: "compile: %.1f s (first launch only; the app would keep the compiled model)", Date().timeIntervalSince(t)))
            let cfg = MLModelConfiguration()
            cfg.computeUnits = compute.units
            t = Date()
            let model = try await MLModel.load(contentsOf: compiled, configuration: cfg)
            say(String(format: "load: %.1f s   memory now %.0f MB", Date().timeIntervalSince(t), Self.footprintMB()))
            let input = try await Task.detached(priority: .userInitiated) {
                try MLDictionaryFeatureProvider(dictionary: [
                    "mix": MLFeatureValue(multiArray: try Self.randomArray([1, 2, 343_980], scale: 0.2)),
                    "spec": MLFeatureValue(multiArray: try Self.randomArray([1, 4, 2048, 336], scale: 2.0)),
                ])
            }.value
            var times: [Double] = []
            var peak = Self.footprintMB()
            for i in 0...runs {
                t = Date()
                _ = try await model.prediction(from: input)
                let dt = Date().timeIntervalSince(t)
                peak = max(peak, Self.footprintMB())
                if i == 0 {
                    say(String(format: "first window: %.2f s (includes warm-up)", dt))
                } else {
                    times.append(dt)
                    say(String(format: "window %d: %.2f s", i, dt))
                }
            }
            let sorted = times.sorted()
            let median = sorted[sorted.count / 2]
            say(String(format: "RESULT  median %.2f s per 7.8 s window  (%.2f× realtime)   peak memory %.0f MB", median, median / 7.8, peak))
            say(String(format: "        per selected bar: ~%.1f s at 93+ BPM (one window), ~%.1f s below (two windows), plus transcription", median, 2 * median))
        } catch {
            say("ERROR: \(error.localizedDescription)")
        }
        say("")
    }
}

struct ContentView: View {
    @StateObject private var r = Runner()
    @State private var compute: Compute = .all
    @State private var runs = 5

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("BMY splitter speed test").font(.largeTitle.bold())
            Text("Times one three-bar window through the drums / percussion / other splitter on this device. Run each compute option once; the device may get warm.")
                .foregroundStyle(.secondary)
            Picker("Compute", selection: $compute) {
                ForEach(Compute.allCases) { Text($0.name).tag($0) }
            }
            .pickerStyle(.menu)
            Stepper("Timed runs: \(runs)", value: $runs, in: 2...20)
            HStack(spacing: 12) {
                Button(r.busy ? "Running…" : "Run test") { Task { await r.run(compute, runs: runs) } }
                    .buttonStyle(.borderedProminent).disabled(r.busy)
                Button("Copy results") { UIPasteboard.general.string = r.log }
                    .buttonStyle(.bordered).disabled(r.log.isEmpty)
            }
            ScrollView {
                Text(r.log.isEmpty ? "Results appear here." : r.log)
                    .font(.system(.footnote, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(24)
    }
}
