import SwiftUI

/// When the eyes blink: shut for 0.125 s every 4 s.
///
/// The face is redrawn only when they shut and when they open again. TimelineView(.animation) redrew it at the
/// display's 60 to 120 Hz for a blink, beside ARKit, the LiDAR and both cameras heating the phone, and a hot phone has
/// its camera session interrupted (Neon review 2026-12-02, minor).
struct Blink: TimelineSchedule {
    static let period: TimeInterval = 4.0
    /// Exact in binary floating-point (1/8 s): 0.12 rounded below 0.12 on half of binary time exponents (including all
    /// dates from 2035 onward), leaving the eyes permanently shut.
    static let shut: TimeInterval = 0.125
    /// Guard margin so a sub-millisecond early TimelineView wakeup at the open edge still reads as open.
    private static let openMargin: TimeInterval = 0.005

    static func isShut(at date: Date) -> Bool {
        let raw = date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: period)
        let phase = raw < 0 ? raw + period : raw
        return phase < shut - openMargin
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
