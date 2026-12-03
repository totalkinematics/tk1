import SwiftUI

/// When the eyes blink: shut for 0.12 s every 4 s.
///
/// The face is redrawn only when they shut and when they open again. TimelineView(.animation) redrew it at the
/// display's 60 to 120 Hz for a blink, beside ARKit, the LiDAR and both cameras heating the phone, and a hot phone has
/// its camera session interrupted (Neon review 2026-12-02, minor).
struct Blink: TimelineSchedule {
    static let period: TimeInterval = 4.0
    static let shut: TimeInterval = 0.12

    static func isShut(at date: Date) -> Bool {
        date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: period) < shut
    }

    func entries(from start: Date, mode: TimelineScheduleMode) -> AnySequence<Date> {
        let first = (start.timeIntervalSinceReferenceDate / Self.period).rounded(.down) * Self.period
        return AnySequence(
            sequence(state: 0) { (count: inout Int) -> Date? in
                defer { count += 1 }
                let edge = Double(count / 2) * Self.period + (count % 2 == 0 ? 0 : Self.shut)
                return Date(timeIntervalSinceReferenceDate: first + edge)
            }
        )
    }
}
