import Foundation
import Network

/// A TCP listener that answers each line with one reply, in order, on each connection, and listens again when it fails.
///
/// The NWListener had no state handler, so one that failed (the port taken, the network gone) stopped answering until
/// the app was started again. Each request was answered on a task of its own, so two in one read could be answered out
/// of order, and the robot counts a reply to another request as a phone that has gone; a request that never ended grew
/// without bound (Neon review 2026-12-02, M12).
final class LineServer: @unchecked Sendable {
    private struct Client {
        let connection: NWConnection
        var lastLineAt: TimeInterval
        var isSending: Bool = false
        var sendTimer: DispatchWorkItem?
        var sendGeneration: UInt64 = 0
    }

    private let port: NWEndpoint.Port
    let parameters: NWParameters
    private let service: NWListener.Service?
    private let retry: TimeInterval
    private let idleTimeout: TimeInterval
    private let sendTimeout: TimeInterval
    private let answer: @Sendable (Data) -> Data
    private let connected: @Sendable (Int) -> Void
    private let queue = DispatchQueue(label: "line-server", autoreleaseFrequency: .workItem)
    private var listener: NWListener?
    private var clients: [ObjectIdentifier: Client] = [:]
    /// Connections served at once; more are closed unless an existing connection has been idle past `idleTimeout`.
    /// The robot keeps one, and a check run beside it a second (Neon re-check 2026-12-02, tk1-skills-2 R2-6).
    static let maxConnections = 4

    /// Default TCP parameters with keepalive enabled so half-open Wi-Fi/reboot drops free their slot instead of
    /// permanently locking out port 8766.
    static func tcpParameters() -> NWParameters {
        let tcp = NWProtocolTCP.Options()
        tcp.enableKeepalive = true
        tcp.keepaliveIdle = 10
        tcp.keepaliveInterval = 5
        tcp.keepaliveCount = 3
        return NWParameters(tls: nil, tcp: tcp)
    }

    /// `answer` runs on the connection's own serial queue, off the main thread; `connected` is told how many
    /// connections are open whenever that changes.
    ///
    /// Healthy quiet connections are never dropped unilaterally while slots remain: `idleTimeout` sets how long a
    /// connection must sit without completing a `\n`-delimited request line before it becomes eligible for
    /// stalest-first eviction when all `maxConnections` slots are full (partial byte trickles do not refresh it;
    /// half-open drops are reaped by TCP keepalive). `sendTimeout` bounds how long a single TCP send may stall waiting
    /// for `.contentProcessed` so peers that stop reading replies cannot lock out port 8766.
    init(
        port: NWEndpoint.Port, parameters: NWParameters = LineServer.tcpParameters(),
        service: NWListener.Service? = nil, retry: TimeInterval = 2,
        idleTimeout: TimeInterval = 60, sendTimeout: TimeInterval? = nil,
        answer: @escaping @Sendable (Data) -> Data, connected: @escaping @Sendable (Int) -> Void
    ) {
        self.port = port
        self.parameters = parameters
        self.service = service
        self.retry = retry
        self.idleTimeout = idleTimeout
        self.sendTimeout = sendTimeout ?? (idleTimeout > 0 ? min(idleTimeout, 10) : 10)
        self.answer = answer
        self.connected = connected
    }

    func start() {
        queue.async { self.listen() }
    }

    private func listen() {
        guard let listener = try? NWListener(using: parameters, on: port) else { return again() }
        listener.service = service
        listener.newConnectionHandler = { [weak self] connection in self?.serve(connection) }
        listener.stateUpdateHandler = { [weak self, weak listener] state in
            guard case .failed = state else { return }
            listener?.cancel()
            self?.again()
        }
        listener.start(queue: queue)
        self.listener = listener
    }

    private func again() {
        listener = nil
        queue.asyncAfter(deadline: .now() + retry) { [weak self] in self?.listen() }
    }

    private func now() -> TimeInterval {
        ProcessInfo.processInfo.systemUptime
    }

    private func touch(_ connection: NWConnection) {
        let key = ObjectIdentifier(connection)
        guard var client = clients[key] else { return }
        client.lastLineAt = now()
        clients[key] = client
    }

    private func disarmSend(_ connection: NWConnection) {
        let key = ObjectIdentifier(connection)
        guard var client = clients[key] else { return }
        client.sendTimer?.cancel()
        client.sendTimer = nil
        client.sendGeneration &+= 1
        clients[key] = client
    }

    private func armSend(_ connection: NWConnection) {
        disarmSend(connection)
        guard sendTimeout > 0 else { return }
        let key = ObjectIdentifier(connection)
        guard var client = clients[key] else { return }
        client.sendGeneration &+= 1
        let generation = client.sendGeneration
        let work = DispatchWorkItem { [weak self, weak connection] in
            guard let self, let connection, self.clients[key]?.sendGeneration == generation else { return }
            self.drop(connection)
        }
        client.sendTimer = work
        clients[key] = client
        queue.asyncAfter(deadline: .now() + sendTimeout, execute: work)
    }

    private func drop(_ connection: NWConnection, cancel: Bool = true) {
        let key = ObjectIdentifier(connection)
        if let client = clients.removeValue(forKey: key) {
            client.sendTimer?.cancel()
            connected(clients.count)
        }
        if cancel {
            connection.cancel()
        }
    }

    private func evictStaleIdle() -> Bool {
        guard idleTimeout > 0 else { return false }
        let current = now()
        var stalest: Client?
        for client in clients.values where !client.isSending && (current - client.lastLineAt) >= idleTimeout {
            if let existing = stalest {
                if client.lastLineAt < existing.lastLineAt {
                    stalest = client
                }
            } else {
                stalest = client
            }
        }
        guard let victim = stalest else { return false }
        drop(victim.connection)
        return true
    }

    private func serve(_ connection: NWConnection) {
        if clients.count >= Self.maxConnections && !evictStaleIdle() {
            connection.cancel()
            return
        }
        let key = ObjectIdentifier(connection)
        clients[key] = Client(connection: connection, lastLineAt: now())
        connected(clients.count)
        connection.stateUpdateHandler = { [weak self, weak connection] state in
            guard let self, let connection else { return }
            switch state {
            case .failed:
                self.drop(connection)
            case .cancelled:
                self.drop(connection, cancel: false)
            default:
                break
            }
        }
        connection.start(queue: queue)
        receive(
            connection,
            lines: Lines(),
            work: DispatchQueue(label: "line-server.connection", qos: .userInitiated, autoreleaseFrequency: .workItem)
        )
    }

    private func receive(_ connection: NWConnection, lines: Lines, work: DispatchQueue) {
        guard clients[ObjectIdentifier(connection)] != nil else { return }
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, done, error in
            guard let self, self.clients[ObjectIdentifier(connection)] != nil else { return }
            var nextLines = lines
            guard let complete = nextLines.add(data ?? Data()) else {
                self.drop(connection)  // a request past Lines.requestMax
                return
            }
            if !complete.isEmpty {
                self.touch(connection)
            }
            let remaining = nextLines
            // Encode and send pipelined replies one at a time, waiting for .contentProcessed before encoding the next
            // so a pipelined burst cannot queue gigabytes of JPEGs and a dead or stalled peer aborts promptly.
            self.sendLines(complete[...], on: connection, lines: remaining, done: done, readError: error, work: work)
        }
    }

    private func transmit(
        _ content: Data?,
        context: NWConnection.ContentContext = .defaultMessage,
        isComplete: Bool = true,
        on connection: NWConnection,
        completion: @escaping @Sendable (NWError?) -> Void
    ) {
        let key = ObjectIdentifier(connection)
        guard clients[key] != nil else { return }
        armSend(connection)
        connection.send(
            content: content, contentContext: context, isComplete: isComplete,
            completion: .contentProcessed { [weak self] sendError in
                guard let self else { return }
                self.disarmSend(connection)
                completion(sendError)
            }
        )
    }

    private func sendLines(
        _ pending: ArraySlice<Data>, on connection: NWConnection, lines: Lines, done: Bool,
        readError: NWError?, work: DispatchQueue
    ) {
        let key = ObjectIdentifier(connection)
        guard clients[key] != nil else { return }
        guard let line = pending.first else {
            if readError != nil {
                drop(connection)
            } else if done {
                // The peer has finished sending. A send returns before its bytes go out, and a cancel straight
                // after dropped them: close behind the replies instead (re-check tk1-skills-2 R2-4).
                clients[key]?.isSending = true
                transmit(nil, context: .finalMessage, isComplete: true, on: connection) { [weak self] _ in
                    self?.drop(connection)
                }
            } else {
                clients[key]?.isSending = false
                receive(connection, lines: lines, work: work)
            }
            return
        }
        clients[key]?.isSending = true
        let rest = pending.dropFirst()
        work.async { [weak self] in
            guard let self else { return }
            let reply = self.answer(line)
            self.queue.async { [weak self] in
                guard let self, self.clients[key] != nil else { return }
                self.transmit(reply, on: connection) { [weak self] sendError in
                    guard let self else { return }
                    if sendError != nil {
                        self.drop(connection)
                        return
                    }
                    self.touch(connection)
                    self.sendLines(rest, on: connection, lines: lines, done: done, readError: readError, work: work)
                }
            }
        }
    }
}
