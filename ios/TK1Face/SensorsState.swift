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
    /// Seconds an ARKit frame may age before it is treated as stale (matches skills/phone.py FRAME_MAX_AGE).
    static let frameMaxAge: TimeInterval = 0.2
    /// Seconds a frame's age may read negative due to uptime clock rounding (matches skills/phone.py FRAME_SKEW).
    static let frameSkew: TimeInterval = 0.02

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

    enum FreshCapture<T> {
        case stale(TimeInterval)
        case ready(T, age: TimeInterval)
    }

    /// True when a frame's age is finite and within [-frameSkew, frameMaxAge] so stalled sessions fail closed.
    static func isFreshAge(_ age: TimeInterval) -> Bool {
        age.isFinite && (-frameSkew...frameMaxAge).contains(age)
    }

    /// Sample `age` before running `encode`, skipping `encode` when the frame is already stale.
    static func captureIfFresh<T>(age: TimeInterval, encode: () -> T?) -> FreshCapture<T>? {
        guard isFreshAge(age) else { return .stale(age) }
        guard let value = encode() else { return nil }
        return .ready(value, age: age)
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
            relocalizingSince = nil
            if retryScheduled {
                retryScheduled = false
                pendingRestart = true
                return .cancelRetry
            }
            return .none
        }
        if pendingRestart && !interrupted {
            pendingRestart = false
            failureCount = 0
            return .restart
        }
        return .none
    }

    mutating func sessionWasInterrupted() -> LifecycleAction {
        interrupted = true
        relocalizingSince = nil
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
            retryScheduled = false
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
        guard uptime.isFinite else {
            runStarted = .infinity
            awaitingReset = true
            return
        }
        runStarted = uptime
    }

    mutating func didFail() -> FailureAction {
        // ARSession pauses on error and will not deliver sessionInterruptionEnded(_:), so clear any prior interruption
        // instead of deadlocking recovery waiting for an interruption-end callback that cannot arrive.
        interrupted = false
        retryScheduled = false
        relocalizingSince = nil
        if !inForeground {
            pendingRestart = true
            return .deferUntilActive
        }
        pendingRestart = false
        failureCount += 1
        let delay = min(Self.maxBackoff, pow(2.0, Double(failureCount - 1)))
        retryScheduled = true
        return .retryAfter(delay)
    }

    mutating func didUpdate(timestamp: TimeInterval, tracking: Tracking) -> (accepted: Bool, shouldRestart: Bool) {
        guard inForeground && !interrupted else {
            return (false, false)
        }
        guard timestamp.isFinite, runStarted.isFinite, timestamp >= runStarted else {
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
            let since = (relocalizingSince?.isFinite == true) ? relocalizingSince! : timestamp
            let restart = timestamp - since > Self.relocalizeLimit
            relocalizingSince = restart ? nil : since
            return (true, restart)
        }
        relocalizingSince = nil
        return (true, false)
    }
}

/// Lock-guarded runtime controller executing `SensorsState` decisions (`restart`, `cancelRetry`, `retryAfter`,
/// and interrupted-session gating on `current()`). Kept generic over `Frame` and free of ARKit types so macOS
/// tests compile and execute the exact production restart wiring and interrupted-session guards.
final class SensorsController<Frame>: @unchecked Sendable {
    private let lock = NSLock()
    private var state = SensorsState()
    private var latest: Frame?
    private var retryWork: DispatchWorkItem?
    /// The name of the ARKit world the frames are in, new with every run: the robot does not mix poses from two
    /// worlds (skills/phone.py SESSION).
    private var world = UUID().uuidString
    private let startSession: @Sendable () -> Void
    private let uptime: @Sendable () -> TimeInterval
    private let scheduleRetry: @Sendable (TimeInterval, DispatchWorkItem) -> Void
    private let dispatchRestart: @Sendable (@escaping @Sendable () -> Void) -> Void

    init(
        startSession: @escaping @Sendable () -> Void,
        uptime: @escaping @Sendable () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
        scheduleRetry: @escaping @Sendable (TimeInterval, DispatchWorkItem) -> Void = { delay, work in
            DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
        },
        dispatchRestart: @escaping @Sendable (@escaping @Sendable () -> Void) -> Void = { block in
            DispatchQueue.main.async(execute: block)
        }
    ) {
        self.startSession = startSession
        self.uptime = uptime
        self.scheduleRetry = scheduleRetry
        self.dispatchRestart = dispatchRestart
    }

    var isInterrupted: Bool {
        lock.lock()
        defer { lock.unlock() }
        return state.isInterrupted
    }

    /// Track app foreground/background phase so failed sessions never spin at 1 Hz in the background and a failure
    /// during backoff or interruption recovers cleanly on return to active foreground.
    func setForeground(_ active: Bool) {
        lock.lock()
        let action = state.setForeground(active)
        if !active {
            retryWork?.cancel()
            retryWork = nil
            latest = nil
        }
        lock.unlock()
        if action == .restart {
            run()
        }
    }

    func sessionWasInterrupted() {
        lock.lock()
        let action = state.sessionWasInterrupted()
        if action == .cancelRetry {
            retryWork?.cancel()
            retryWork = nil
        }
        latest = nil
        lock.unlock()
    }

    func sessionInterruptionEnded() {
        lock.lock()
        let action = state.sessionInterruptionEnded()
        lock.unlock()
        if action == .restart {
            run()
        }
    }

    /// A new ARKit world under a new name.
    func run() {
        lock.lock()
        guard state.beginRun() else {
            lock.unlock()
            return
        }
        retryWork?.cancel()
        retryWork = nil
        world = UUID().uuidString
        latest = nil
        lock.unlock()

        startSession()

        lock.lock()
        state.finishRun(uptime: uptime())
        lock.unlock()
    }

    /// A failed session is paused by ARKit and sends no frames or interruption-end callbacks until run again: clear
    /// any prior interruption, back off exponentially (1 s -> 2 s -> 4 s -> 8 s, capped at 10 s) while in foreground,
    /// or defer until returning to foreground.
    func didFail() {
        lock.lock()
        latest = nil
        retryWork?.cancel()
        retryWork = nil
        let action = state.didFail()
        guard case let .retryAfter(delay) = action else {
            lock.unlock()
            return
        }
        let work = DispatchWorkItem { [weak self] in
            self?.run()
        }
        retryWork = work
        lock.unlock()
        scheduleRetry(delay, work)
    }

    func didUpdate(_ frame: Frame, timestamp: TimeInterval, tracking: SensorsState.Tracking) {
        lock.lock()
        let update = state.didUpdate(timestamp: timestamp, tracking: tracking)
        if update.accepted {
            latest = frame
        }
        lock.unlock()
        if update.shouldRestart {
            dispatchRestart { [weak self] in self?.run() }
        }
    }

    /// Pure interrupted-session guard applied to the locked frame snapshot.
    static func activeFrame(state: SensorsState, latest: Frame?, world: String) -> (frame: Frame, world: String)? {
        guard !state.isInterrupted, let latest else { return nil }
        return (latest, world)
    }

    /// The newest frame and the world it is in, read together.
    func current() -> (frame: Frame, world: String)? {
        lock.lock()
        defer { lock.unlock() }
        return Self.activeFrame(state: state, latest: latest, world: world)
    }
}
