import Foundation
import Network
import UIKit

/// The robot's way in: a TCP listener on port 8766, advertised over Bonjour as _tk1face._tcp.
///
/// Each request is one JSON line with an "op" and an "id"; each reply is one JSON line with the same "id".
///   face     {"expression": "happy", "text": "Hello"}   show an expression and a caption
///   photo    {}                                          the rear camera's newest frame, as JPEG
///   depth    {}                                          rear LiDAR depth, float32 metres, with the frame's pose
///   pose     {}                                          the camera's ARKit pose, tracking state and world ("session")
///   status   {}                                          battery, heat and the people in front
/// photo, depth and pose carry "age", seconds since their frame was captured, and refuse while ARKit is interrupted.
final class RobotLink: @unchecked Sendable {
    static let port: NWEndpoint.Port = 8766
    private let face: Face
    private let responder: RobotResponder
    private var server: LineServer?

    init(face: Face, sensors: Sensors) {
        self.face = face
        self.responder = RobotResponder(
            isInterrupted: { sensors.isInterrupted },
            setFace: { expression, caption in
                DispatchQueue.main.sync {
                    MainActor.assumeIsolated {
                        face.expression = expression
                        face.caption = caption
                    }
                }
            },
            photo: { sensors.photo() },
            depth: { sensors.depth() },
            pose: { sensors.pose() },
            battery: { DispatchQueue.main.sync { MainActor.assumeIsolated { UIDevice.current.batteryLevel } } },
            thermal: { sensors.thermal },
            faces: { sensors.faces() }
        )
    }

    /// Call once, on the main thread.
    @MainActor
    func start() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        let server = LineServer(
            port: Self.port,
            service: NWListener.Service(name: "TK1 face", type: "_tk1face._tcp"),
            answer: { [weak self] line in
                self?.answer(line) ?? Wire.line(["id": NSNull(), "ok": false, "reason": "no camera frame yet"], id: NSNull())
            },
            connected: { [weak self] count in
                // In order, on the main thread: one connection closing while another opened left the dot orange
                guard let link = self else { return }
                DispatchQueue.main.async { MainActor.assumeIsolated { link.face.connected = count > 0 } }
            }
        )
        server.start()
        self.server = server
    }

    /// The reply to one request, on its connection's own queue. The camera's work (JPEG, LiDAR, base64) ran on the main
    /// thread, which draws the face, and held a pose reply behind a photo's encoding (Neon review 2026-12-02, M12): only
    /// the face and the battery level are set or read there now.
    private func answer(_ line: Data) -> Data {
        responder.answer(line)
    }
}
