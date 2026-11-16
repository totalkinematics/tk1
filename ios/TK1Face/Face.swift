import Observation

enum Expression: String, CaseIterable, Sendable {
    case neutral, happy, thinking, surprised, sleepy, listening
}

@MainActor
@Observable
final class Face {
    var expression: Expression = .neutral
    var caption = ""
    var connected = false
}
