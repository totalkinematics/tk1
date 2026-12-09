import Foundation

/// Pure request-answering protocol handler for TK1Face, kept free of UIKit/ARKit so macOS tests execute the exact
/// depth-guarded JSON request parser and interrupted-session refusal paths over LineServer.
struct RobotResponder: Sendable {
    let isInterrupted: @Sendable () -> Bool
    let setFace: @Sendable (Expression, String) -> Void
    let photo: @Sendable () -> [String: Any]?
    let depth: @Sendable () -> [String: Any]?
    let pose: @Sendable () -> [String: Any]?
    let battery: @Sendable () -> Float
    let thermal: @Sendable () -> String
    let faces: @Sendable () -> [[Float]]

    func answer(_ line: Data) -> Data {
        guard let request = Lines.parseRequest(line) else {
            return Wire.line(["id": NSNull(), "ok": false, "reason": "the request is not a JSON object"], id: NSNull())
        }
        let id = request["id"] ?? NSNull()
        let op = request["op"] as? String ?? ""
        func refuse(_ reason: String) -> Data {
            Wire.line(["id": id, "ok": false, "reason": reason], id: id)
        }
        if ["photo", "depth", "pose"].contains(op) && isInterrupted() {
            return refuse("the camera session is interrupted")
        }
        var reply: [String: Any] = ["id": id, "ok": true]
        switch op {
        case "face":
            guard let name = request["expression"] as? String, let expression = Expression(rawValue: name) else {
                return refuse("the app has no such expression")
            }
            let caption = request["text"] as? String ?? ""
            setFace(expression, caption)
        case "photo":
            guard let photo = photo() else { return refuse("no camera frame yet") }
            reply.merge(photo) { $1 }
        case "depth":
            guard let depth = depth() else { return refuse("no LiDAR depth yet") }
            reply.merge(depth) { $1 }
        case "pose":
            guard let pose = pose() else { return refuse("no camera frame yet") }
            reply.merge(pose) { $1 }
        case "status":
            reply["mount"] = "head"
            reply["battery"] = battery()
            reply["thermal"] = thermal()
            reply["faces"] = faces()
        default:
            return refuse("unknown op \(op)")
        }
        return Wire.line(reply, id: id)
    }
}
