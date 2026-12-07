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
    private let sensors: Sensors
    private var server: LineServer?

    init(face: Face, sensors: Sensors) {
        self.face = face
        self.sensors = sensors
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
        guard let request = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else {
            return Wire.line(["id": NSNull(), "ok": false, "reason": "the request is not a JSON object"], id: NSNull())
        }
        let id = request["id"] ?? NSNull()
        let op = request["op"] as? String ?? ""
        func refuse(_ reason: String) -> Data {
            Wire.line(["id": id, "ok": false, "reason": reason], id: id)
        }
        if ["photo", "depth", "pose"].contains(op) && sensors.isInterrupted {
            return refuse("the camera session is interrupted")
        }
        var reply: [String: Any] = ["id": id, "ok": true]
        switch op {
        case "face":
            guard let name = request["expression"] as? String, let expression = Expression(rawValue: name) else {
                return refuse("the app has no such expression")
            }
            let caption = request["text"] as? String ?? ""
            DispatchQueue.main.sync {
                MainActor.assumeIsolated {
                    face.expression = expression
                    face.caption = caption
                }
            }
        case "photo":
            guard let photo = sensors.photo() else { return refuse("no camera frame yet") }
            reply.merge(photo) { $1 }
        case "depth":
            guard let depth = sensors.depth() else { return refuse("no LiDAR depth yet") }
            reply.merge(depth) { $1 }
        case "pose":
            guard let pose = sensors.pose() else { return refuse("no camera frame yet") }
            reply.merge(pose) { $1 }
        case "status":
            reply["mount"] = "head"
            reply["battery"] = DispatchQueue.main.sync { MainActor.assumeIsolated { UIDevice.current.batteryLevel } }
            reply["thermal"] = sensors.thermal
            reply["faces"] = sensors.faces()
        default:
            return refuse("unknown op \(op)")
        }
        return Wire.line(reply, id: id)
    }
}
