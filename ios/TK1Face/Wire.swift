import Foundation

/// The reply lines the robot reads: one JSON object and a newline each.
///
/// JSONSerialization raises an Objective-C exception, which no Swift `try` catches, on a NaN or infinite number: one
/// in a pose, intrinsics or a face position ended the app mid-walk, taking the robot's odometry and rear view with it,
/// and a reply that failed any other way was dropped, leaving the robot to time out (Neon review 2026-12-02, C14).
/// A reply that is not valid JSON goes out as a refusal that says so, with the request's id.
enum Wire {
    static func line(_ reply: [String: Any], id: Any) -> Data {
        var data = encoded(reply)
            ?? encoded(["id": valid(id) ? id : NSNull(), "ok": false, "reason": "the phone's reply held a number that is not finite"])
            ?? Data(#"{"id":null,"ok":false,"reason":"the phone could not encode its reply"}"#.utf8)
        data.append(0x0A)
        return data
    }

    private static func encoded(_ object: [String: Any]) -> Data? {
        guard JSONSerialization.isValidJSONObject(object) else { return nil }
        return try? JSONSerialization.data(withJSONObject: object)
    }

    private static func valid(_ id: Any) -> Bool {
        JSONSerialization.isValidJSONObject(["id": id])
    }
}
