import Foundation
import Network
import UIKit

/// The robot's way in: a TCP listener on port 8766, advertised over Bonjour as _tk1face._tcp.
///
/// Each request is one JSON line with an "op" and an "id"; each reply is one JSON line with the same "id".
///   face     {"expression": "happy", "text": "Hello"}   show an expression and a caption
///   photo    {}                                          the rear camera's newest frame, as JPEG
///   depth    {}                                          rear LiDAR depth, float32 metres
///   pose     {}                                          the camera's ARKit pose and tracking state
///   status   {}                                          battery, heat and the people in front
/// photo, depth and pose carry "age", seconds since their frame was captured, and refuse while ARKit is interrupted.
final class RobotLink: @unchecked Sendable {
    static let port: NWEndpoint.Port = 8766
    private let face: Face
    private let sensors: Sensors
    private let queue = DispatchQueue(label: "robot-link")
    private var listener: NWListener?

    init(face: Face, sensors: Sensors) {
        self.face = face
        self.sensors = sensors
    }

    func start() {
        guard let listener = try? NWListener(using: .tcp, on: Self.port) else { return }
        listener.service = NWListener.Service(name: "TK1 face", type: "_tk1face._tcp")
        listener.newConnectionHandler = { [weak self] connection in self?.serve(connection) }
        listener.start(queue: queue)
        self.listener = listener
        UIDevice.current.isBatteryMonitoringEnabled = true
    }

    private func serve(_ connection: NWConnection) {
        connection.start(queue: queue)
        Task { @MainActor in self.face.connected = true }
        receive(connection, buffer: Data())
    }

    private func receive(_ connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, done, error in
            guard let self else { return }
            var buffer = buffer
            if let data { buffer.append(data) }
            while let newline = buffer.firstIndex(of: 0x0A) {
                let line = buffer[buffer.startIndex..<newline]
                buffer.removeSubrange(buffer.startIndex...newline)
                self.answer(Data(line), on: connection)
            }
            if done || error != nil {
                Task { @MainActor in self.face.connected = false }
                connection.cancel()
            } else {
                self.receive(connection, buffer: buffer)
            }
        }
    }

    private func answer(_ line: Data, on connection: NWConnection) {
        guard let request = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else {
            let reply: [String: Any] = ["id": NSNull(), "ok": false, "reason": "the request is not a JSON object"]
            connection.send(content: Wire.line(reply, id: NSNull()), completion: .contentProcessed { _ in })
            return
        }
        let id = request["id"] ?? NSNull()
        let op = request["op"] as? String ?? ""
        Task { @MainActor in
            var reply: [String: Any] = ["id": id, "ok": true]
            if ["photo", "depth", "pose"].contains(op) && self.sensors.isInterrupted {
                reply = ["id": id, "ok": false, "reason": "the camera session is interrupted"]
                connection.send(content: Wire.line(reply, id: id), completion: .contentProcessed { _ in })
                return
            }
            switch op {
            case "face":
                if let name = request["expression"] as? String, let expression = Expression(rawValue: name) {
                    self.face.expression = expression
                }
                self.face.caption = request["text"] as? String ?? ""
            case "photo":
                if let photo = self.sensors.photo() { reply.merge(photo) { $1 } } else { reply = ["id": id, "ok": false, "reason": "no camera frame yet"] }
            case "depth":
                if let depth = self.sensors.depth() { reply.merge(depth) { $1 } } else { reply = ["id": id, "ok": false, "reason": "no LiDAR depth yet"] }
            case "pose":
                if let pose = self.sensors.pose() { reply.merge(pose) { $1 } } else { reply = ["id": id, "ok": false, "reason": "no camera frame yet"] }
            case "status":
                reply["mount"] = "head"
                reply["battery"] = UIDevice.current.batteryLevel
                reply["thermal"] = self.sensors.thermal
                reply["faces"] = self.sensors.faces()
            default:
                reply = ["id": id, "ok": false, "reason": "unknown op \(op)"]
            }
            connection.send(content: Wire.line(reply, id: id), completion: .contentProcessed { _ in })
        }
    }
}
