import ARKit
import CoreImage

/// One ARKit session for both sides of the phone at once.
///
/// The phone sits on the robot's head, screen forward, so its rear cameras look behind the robot. World tracking runs
/// on the rear wide camera with LiDAR scene depth: a rear view, depth behind the robot, and the phone's tracked pose.
/// User face tracking runs on the front TrueDepth camera at the same time, finding the people in front of the robot.
/// Not @Observable: no view reads it, and ARKit's delegate queue and the link's queues write it (Neon review 2026-12-02,
/// minor).
final class Sensors: NSObject, ARSessionDelegate, @unchecked Sendable {
    /// Seconds ARKit may spend relocalizing after an interruption before the app starts a new world.
    static let relocalizeLimit: TimeInterval = 10
    /// Grace window after an async session.run(.resetTracking) during which pre-reset .normal frames are discarded.
    private static let resetWindow: TimeInterval = 0.25
    private let session = ARSession()
    private let lock = NSLock()
    /// Serializes JPEG encoding so concurrent photo() calls hold at most one extra ARFrame from ARKit's pixel buffer pool.
    private let photoLock = NSLock()
    private let images = CIContext()
    private var latest: ARFrame?
    private var interrupted = false
    private var inForeground = true
    private var pendingRestart = false
    private var failureCount = 0
    private var retryWork: DispatchWorkItem?
    /// The name of the ARKit world the frames are in, new with every run: the robot does not mix poses from two
    /// worlds (skills/phone.py SESSION).
    private var world = UUID().uuidString
    /// When the current world's run began, on the frames' clock: a frame captured before it is the old world's, which
    /// ARKit can still deliver after run() has named the new one (Neon re-check 2026-12-02, tk1-skills-2 R2-2).
    private var runStarted: TimeInterval = 0
    /// True after session.run(.resetTracking) until ARKit enters post-reset initialization (or resetWindow elapses),
    /// blocking any pre-reset .normal frame still in ARKit's async pipeline from joining the new world.
    private var awaitingReset = false
    private var relocalizingSince: TimeInterval?

    /// True while ARKit has paused the session (app in the background, a call, a system sheet, the camera taken for
    /// heat). The robot is then told no frame is available, never the last one as if it were live (R3-SN-7).
    var isInterrupted: Bool {
        lock.lock()
        defer { lock.unlock() }
        return interrupted || !inForeground
    }

    /// Track app foreground/background phase so failed sessions never spin at 1 Hz in the background and a failure
    /// during interruption recovers cleanly on return to active foreground.
    func setForeground(_ active: Bool) {
        lock.lock()
        inForeground = active
        if !active {
            retryWork?.cancel()
            retryWork = nil
            latest = nil
            lock.unlock()
            return
        }
        let shouldRestart = pendingRestart
        if shouldRestart {
            pendingRestart = false
            interrupted = false
            failureCount = 0
        }
        lock.unlock()
        if shouldRestart {
            run()
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        lock.lock()
        retryWork?.cancel()
        retryWork = nil
        interrupted = true
        latest = nil
        lock.unlock()
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        lock.lock()
        interrupted = false
        let shouldRestart = pendingRestart && inForeground
        if shouldRestart {
            pendingRestart = false
            failureCount = 0
        }
        lock.unlock()
        if shouldRestart {
            run()
        }
    }

    /// Seconds since the frame was captured. ARFrame.timestamp is on the system uptime clock.
    private func age(_ frame: ARFrame) -> Double {
        ProcessInfo.processInfo.systemUptime - frame.timestamp
    }

    func start() {
        session.delegate = self
        run()
    }

    /// A new ARKit world under a new name.
    private func run() {
        lock.lock()
        guard inForeground && !interrupted else {
            pendingRestart = true
            lock.unlock()
            return
        }
        retryWork?.cancel()
        retryWork = nil
        world = UUID().uuidString
        runStarted = .infinity
        awaitingReset = true
        latest = nil
        relocalizingSince = nil
        lock.unlock()

        let configuration = ARWorldTrackingConfiguration()
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        if ARWorldTrackingConfiguration.supportsUserFaceTracking {
            configuration.userFaceTrackingEnabled = true
        }
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])

        lock.lock()
        runStarted = ProcessInfo.processInfo.systemUptime
        lock.unlock()
    }

    /// Relocalize after an interruption. Left to its default, ARKit tries for a few seconds and then restarts the
    /// session by itself: a new world under the old name, and a walk steered on the jump (Neon review 2026-12-02,
    /// M12). Relocalizing, tracking reads limited, which the robot does not steer on; past relocalizeLimit the app
    /// starts a new world under a new name.
    func sessionShouldAttemptRelocalization(_ session: ARSession) -> Bool {
        true
    }

    /// A failed session sends no frames again until it is run again: back off exponentially (1 s -> 2 s -> 4 s -> 8 s,
    /// capped at 10 s) while active, or defer until returning from background/interruption without clearing interrupted.
    func session(_ session: ARSession, didFailWithError error: Error) {
        lock.lock()
        latest = nil
        retryWork?.cancel()
        retryWork = nil
        if !inForeground || interrupted {
            pendingRestart = true
            lock.unlock()
            return
        }
        failureCount += 1
        let delay = min(10.0, pow(2.0, Double(failureCount - 1)))
        let work = DispatchWorkItem { [weak self] in
            self?.run()
        }
        retryWork = work
        lock.unlock()
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        lock.lock()
        guard inForeground && !interrupted else {
            lock.unlock()
            return
        }
        guard frame.timestamp >= runStarted else {  // the old world's, delivered late
            lock.unlock()
            return
        }
        if awaitingReset {
            switch frame.camera.trackingState {
            case .notAvailable, .limited(.initializing):
                awaitingReset = false
            default:
                if frame.timestamp - runStarted >= Self.resetWindow {
                    awaitingReset = false
                } else {
                    lock.unlock()
                    return
                }
            }
        }
        failureCount = 0
        latest = frame
        var restart = false
        if case .limited(.relocalizing) = frame.camera.trackingState {
            let since = relocalizingSince ?? frame.timestamp
            restart = frame.timestamp - since > Self.relocalizeLimit
            relocalizingSince = restart ? nil : since
        } else {
            relocalizingSince = nil
        }
        lock.unlock()
        if restart {
            DispatchQueue.main.async { [weak self] in self?.run() }
        }
    }

    private func frame() -> ARFrame? {
        current()?.frame
    }

    /// The newest frame and the world it is in, read together.
    private func current() -> (frame: ARFrame, world: String)? {
        lock.lock()
        defer { lock.unlock() }
        guard !interrupted, inForeground, let latest else { return nil }
        return (latest, world)
    }

    /// The newest camera frame as JPEG, with its pinhole intrinsics (fx, fy, cx, cy) in pixels.
    func photo() -> [String: Any]? {
        let encoded: (jpeg: Data, width: Int, height: Int, intrinsics: [Float], age: Double)? = {
            photoLock.lock()
            defer { photoLock.unlock() }
            guard let frame = frame() else { return nil }
            let buffer = frame.capturedImage
            let image = CIImage(cvPixelBuffer: buffer)
            guard
                let space = CGColorSpace(name: CGColorSpace.sRGB),
                let jpeg = images.jpegRepresentation(of: image, colorSpace: space, options: [:])
            else { return nil }
            let k = frame.camera.intrinsics
            return (
                jpeg,
                CVPixelBufferGetWidth(buffer),
                CVPixelBufferGetHeight(buffer),
                [k[0][0], k[1][1], k[2][0], k[2][1]],
                age(frame)
            )
        }()
        guard let encoded else { return nil }
        return [
            "camera": "rear",
            "width": encoded.width,
            "height": encoded.height,
            "intrinsics": encoded.intrinsics,
            "jpeg": encoded.jpeg.base64EncodedString(),
            "age": encoded.age,
        ]
    }

    /// Metres per pixel behind the robot, as little-endian float32, from the rear LiDAR.
    func depth() -> [String: Any]? {
        guard let frame = frame() else { return nil }
        // When tracking is .notAvailable, ARCamera.transform can be identity (y-up = +1), bypassing the robot's
        // upside-down mount check.
        if case .notAvailable = frame.camera.trackingState { return nil }
        guard let sceneDepth = frame.sceneDepth else { return nil }
        let map = sceneDepth.depthMap
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        let width = CVPixelBufferGetWidth(map), height = CVPixelBufferGetHeight(map)
        let stride = CVPixelBufferGetBytesPerRow(map)
        // The rows are read as float32 metres, as ARKit documents the depth map: anything else is no depth
        guard CVPixelBufferGetPixelFormatType(map) == kCVPixelFormatType_DepthFloat32,
              stride >= width * MemoryLayout<Float32>.size,
              let base = CVPixelBufferGetBaseAddress(map)
        else { return nil }

        let confidence = sceneDepth.confidenceMap
        var confBase: UnsafeMutableRawPointer?
        var confStride = 0
        var lockedConfidence = false
        if let confidence,
           CVPixelBufferGetWidth(confidence) == width,
           CVPixelBufferGetHeight(confidence) == height,
           CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8
        {
            CVPixelBufferLockBaseAddress(confidence, .readOnly)
            if CVPixelBufferGetBytesPerRow(confidence) >= width,
               let ptr = CVPixelBufferGetBaseAddress(confidence)
            {
                confBase = ptr
                confStride = CVPixelBufferGetBytesPerRow(confidence)
                lockedConfidence = true
            } else {
                CVPixelBufferUnlockBaseAddress(confidence, .readOnly)
            }
        }
        defer {
            if lockedConfidence, let confidence {
                CVPixelBufferUnlockBaseAddress(confidence, .readOnly)
            }
        }

        var data = Data(capacity: width * height * 4)
        var nanBits = Float32.nan.bitPattern.littleEndian
        let lowConfidence = UInt8(ARConfidenceLevel.low.rawValue)
        for row in 0..<height {
            let depthRow = base.advanced(by: row * stride)
            if let confBase {
                let confRow = confBase.advanced(by: row * confStride).assumingMemoryBound(to: UInt8.self)
                let floats = depthRow.assumingMemoryBound(to: UInt32.self)
                for col in 0..<width {
                    if confRow[col] == lowConfidence {
                        withUnsafeBytes(of: &nanBits) { data.append(contentsOf: $0) }
                    } else {
                        var bits = floats[col]
                        withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
                    }
                }
            } else {
                data.append(depthRow.assumingMemoryBound(to: UInt8.self), count: width * 4)
            }
        }
        let image = (width: CVPixelBufferGetWidth(frame.capturedImage), height: CVPixelBufferGetHeight(frame.capturedImage))
        return [
            "width": width,
            "height": height,
            "intrinsics": Pinhole.scaled(frame.camera.intrinsics, from: image, to: (width, height)),
            "depth": data.base64EncodedString(),
            "transform": Self.columns(frame.camera.transform),  // which way up the frame is: the robot checks the mount
            "age": age(frame),
        ]
    }

    /// The rear camera's pose in ARKit's gravity-aligned world (y up), column-major, and how well it is tracked.
    /// ARKit's visual-inertial tracking maps the room as the phone moves, so this is measured motion.
    func pose() -> [String: Any]? {
        guard let (frame, world) = current() else { return nil }
        let tracking: String
        switch frame.camera.trackingState {
        case .normal: tracking = "normal"
        case .limited: tracking = "limited"
        case .notAvailable: tracking = "not available"
        }
        return [
            "transform": Self.columns(frame.camera.transform),
            "tracking": tracking,
            "session": world,
            "age": age(frame),
        ]
    }

    /// A transform's 16 numbers, column by column.
    private static func columns(_ t: simd_float4x4) -> [Float] {
        [t.columns.0, t.columns.1, t.columns.2, t.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] }
    }

    /// The people the front camera sees, as face positions in metres in ARKit's world.
    func faces() -> [[Float]] {
        guard let frame = frame() else { return [] }
        return frame.anchors.compactMap { $0 as? ARFaceAnchor }.filter(\.isTracked).map {
            let p = $0.transform.columns.3
            return [p.x, p.y, p.z]
        }
    }

    var thermal: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}
