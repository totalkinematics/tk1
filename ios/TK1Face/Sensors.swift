import ARKit
import CoreImage
import Observation

/// One ARKit session for both sides of the phone at once.
///
/// The phone sits on the robot's head, screen forward, so its rear cameras look behind the robot. World tracking runs
/// on the rear wide camera with LiDAR scene depth: a rear view, depth behind the robot, and the phone's tracked pose.
/// User face tracking runs on the front TrueDepth camera at the same time, finding the people in front of the robot.
@Observable
final class Sensors: NSObject, ARSessionDelegate, @unchecked Sendable {
    private let session = ARSession()
    private let lock = NSLock()
    private let images = CIContext()
    private var latest: ARFrame?
    private var interrupted = false

    /// True while ARKit has paused the session (app in the background, a call, a system sheet, the camera taken for
    /// heat). The robot is then told no frame is available, never the last one as if it were live (R3-SN-7).
    var isInterrupted: Bool {
        lock.lock()
        defer { lock.unlock() }
        return interrupted
    }

    func sessionWasInterrupted(_ session: ARSession) {
        lock.lock()
        interrupted = true
        latest = nil
        lock.unlock()
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        lock.lock()
        interrupted = false
        lock.unlock()
    }

    /// Seconds since the frame was captured. ARFrame.timestamp is on the system uptime clock.
    private func age(_ frame: ARFrame) -> Double {
        ProcessInfo.processInfo.systemUptime - frame.timestamp
    }

    func start() {
        session.delegate = self
        let configuration = ARWorldTrackingConfiguration()
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        if ARWorldTrackingConfiguration.supportsUserFaceTracking {
            configuration.userFaceTrackingEnabled = true
        }
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        lock.lock()
        latest = frame
        lock.unlock()
    }

    private func frame() -> ARFrame? {
        lock.lock()
        defer { lock.unlock() }
        return interrupted ? nil : latest
    }

    /// The newest camera frame as JPEG, with its pinhole intrinsics (fx, fy, cx, cy) in pixels.
    func photo() -> [String: Any]? {
        guard let frame = frame() else { return nil }
        let image = CIImage(cvPixelBuffer: frame.capturedImage)
        guard
            let space = CGColorSpace(name: CGColorSpace.sRGB),
            let jpeg = images.jpegRepresentation(of: image, colorSpace: space, options: [:])
        else { return nil }
        let k = frame.camera.intrinsics
        return [
            "camera": "rear",
            "width": CVPixelBufferGetWidth(frame.capturedImage),
            "height": CVPixelBufferGetHeight(frame.capturedImage),
            "intrinsics": [k[0][0], k[1][1], k[2][0], k[2][1]],
            "jpeg": jpeg.base64EncodedString(),
            "age": age(frame),
        ]
    }

    /// Metres per pixel behind the robot, as little-endian float32, from the rear LiDAR.
    func depth() -> [String: Any]? {
        guard let frame = frame() else { return nil }
        guard let map = frame.sceneDepth?.depthMap else { return nil }
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        let width = CVPixelBufferGetWidth(map), height = CVPixelBufferGetHeight(map)
        let stride = CVPixelBufferGetBytesPerRow(map)
        guard let base = CVPixelBufferGetBaseAddress(map) else { return nil }
        var data = Data(capacity: width * height * 4)
        for row in 0..<height {
            data.append(base.advanced(by: row * stride).assumingMemoryBound(to: UInt8.self), count: width * 4)
        }
        let k = frame.camera.intrinsics
        let scale = Float(width) / Float(CVPixelBufferGetWidth(frame.capturedImage))
        return [
            "width": width,
            "height": height,
            "intrinsics": [k[0][0] * scale, k[1][1] * scale, k[2][0] * scale, k[2][1] * scale],
            "depth": data.base64EncodedString(),
            "transform": Self.columns(frame.camera.transform),  // which way up the frame is: the robot checks the mount
            "age": age(frame),
        ]
    }

    /// The rear camera's pose in ARKit's gravity-aligned world (y up), column-major, and how well it is tracked.
    /// ARKit's visual-inertial tracking maps the room as the phone moves, so this is measured motion.
    func pose() -> [String: Any]? {
        guard let frame = frame() else { return nil }
        let tracking: String
        switch frame.camera.trackingState {
        case .normal: tracking = "normal"
        case .limited: tracking = "limited"
        case .notAvailable: tracking = "not available"
        }
        return [
            "transform": Self.columns(frame.camera.transform),
            "tracking": tracking,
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
