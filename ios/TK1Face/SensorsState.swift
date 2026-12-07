import Foundation

/// Pure ARKit session lifecycle and tracking-state gating logic, kept free of ARKit types so it compiles and runs in
/// macOS unit tests while Sensors delegates directly to it.
struct SensorsState: Sendable {
    enum Tracking: Equatable, Sendable {
        case notAvailable
        case initializing
        case limitedOther
        case relocalizing
        case normal
    }

    enum LifecycleAction: Equatable, Sendable {
        case none
        case cancelRetry
        case restart
    }

    enum FailureAction: Equatable, Sendable {
        case deferUntilActive
        case retryAfter(TimeInterval)
    }

    /// Seconds ARKit may spend relocalizing after an interruption before the app starts a new world.
    static let relocalizeLimit: TimeInterval = 10
    /// Grace window after an async session.run(.resetTracking) during which pre-reset .normal frames are discarded.
    static let resetWindow: TimeInterval = 0.25
    /// Upper bound on exponential failure-retry backoff, seconds.
    static let maxBackoff: TimeInterval = 10

    var interrupted = false
    var inForeground = true
    var pendingRestart = false
    var retryScheduled = false
    var failureCount = 0
    var runStarted: TimeInterval = 0
    var awaitingReset = false
    var relocalizingSince: TimeInterval?

    var isInterrupted: Bool {
        interrupted || !inForeground
    }

    /// True when ARCamera.transform is gravity-aligned enough for depth() mount checks.
    /// Both .notAvailable and .limited(.initializing) can report an identity transform (y-up = +1) before VIO finishes
    /// initializing, which would bypass the robot's upside-down mount check.
    static func allowsDepth(_ tracking: Tracking) -> Bool {
        switch tracking {
        case .notAvailable, .initializing:
            return false
        case .limitedOther, .relocalizing, .normal:
            return true
        }
    }

    mutating func setForeground(_ active: Bool) -> LifecycleAction {
        inForeground = active
        if !active {
            if retryScheduled {
                retryScheduled = false
                pendingRestart = true
                return .cancelRetry
            }
            return .none
        }
        if pendingRestart {
            pendingRestart = false
            interrupted = false
            failureCount = 0
            return .restart
        }
        return .none
    }

    mutating func sessionWasInterrupted() -> LifecycleAction {
        interrupted = true
        if retryScheduled {
            retryScheduled = false
            pendingRestart = true
            return .cancelRetry
        }
        return .none
    }

    mutating func sessionInterruptionEnded() -> LifecycleAction {
        interrupted = false
        if pendingRestart && inForeground {
            pendingRestart = false
            failureCount = 0
            return .restart
        }
        return .none
    }

    mutating func beginRun() -> Bool {
        guard inForeground && !interrupted else {
            pendingRestart = true
            return false
        }
        retryScheduled = false
        pendingRestart = false
        runStarted = .infinity
        awaitingReset = true
        relocalizingSince = nil
        return true
    }

    mutating func finishRun(uptime: TimeInterval) {
        runStarted = uptime
    }

    mutating func didFail() -> FailureAction {
        retryScheduled = false
        if !inForeground || interrupted {
            pendingRestart = true
            return .deferUntilActive
        }
        failureCount += 1
        let delay = min(Self.maxBackoff, pow(2.0, Double(failureCount - 1)))
        retryScheduled = true
        return .retryAfter(delay)
    }

    mutating func didUpdate(timestamp: TimeInterval, tracking: Tracking) -> (accepted: Bool, shouldRestart: Bool) {
        guard inForeground && !interrupted else {
            return (false, false)
        }
        guard timestamp >= runStarted else {
            return (false, false)
        }
        if awaitingReset {
            switch tracking {
            case .notAvailable, .initializing:
                awaitingReset = false
            case .limitedOther, .relocalizing, .normal:
                if timestamp - runStarted >= Self.resetWindow {
                    awaitingReset = false
                } else {
                    return (false, false)
                }
            }
        }
        failureCount = 0
        if tracking == .relocalizing {
            let since = relocalizingSince ?? timestamp
            let restart = timestamp - since > Self.relocalizeLimit
            relocalizingSince = restart ? nil : since
            return (true, restart)
        }
        relocalizingSince = nil
        return (true, false)
    }
}
