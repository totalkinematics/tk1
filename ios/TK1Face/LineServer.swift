import Foundation
import Network

/// A TCP listener that answers each line with one reply, in order, on each connection, and listens again when it fails.
///
/// The NWListener had no state handler, so one that failed (the port taken, the network gone) stopped answering until
/// the app was started again. Each request was answered on a task of its own, so two in one read could be answered out
/// of order, and the robot counts a reply to another request as a phone that has gone; a request that never ended grew
/// without bound (Neon review 2026-12-02, M12).
final class LineServer: @unchecked Sendable {
    private let port: NWEndpoint.Port
    private let parameters: NWParameters
    private let service: NWListener.Service?
    private let retry: TimeInterval
    private let idleTimeout: TimeInterval
    private let answer: @Sendable (Data) -> Data
    private let connected: @Sendable (Int) -> Void
    private let queue = DispatchQueue(label: "line-server")
    private var listener: NWListener?
    private var connections = 0
    private var idleTimers: [ObjectIdentifier: DispatchWorkItem] = [:]
    /// Connections served at once; more are closed. The robot keeps one, and a check run beside it a second (Neon
    /// re-check 2026-12-02, tk1-skills-2 R2-6).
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
    init(
        port: NWEndpoint.Port, parameters: NWParameters = LineServer.tcpParameters(),
        service: NWListener.Service? = nil, retry: TimeInterval = 2, idleTimeout: TimeInterval = 60,
        answer: @escaping @Sendable (Data) -> Data, connected: @escaping @Sendable (Int) -> Void
    ) {
        self.port = port
        self.parameters = parameters
        self.service = service
        self.retry = retry
        self.idleTimeout = idleTimeout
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

    private func disarmIdle(_ connection: NWConnection) {
        idleTimers.removeValue(forKey: ObjectIdentifier(connection))?.cancel()
    }

    private func armIdle(_ connection: NWConnection) {
        disarmIdle(connection)
        guard idleTimeout > 0 else { return }
        let key = ObjectIdentifier(connection)
        let work = DispatchWorkItem { [weak self, weak connection] in
            self?.idleTimers.removeValue(forKey: key)
            connection?.cancel()
        }
        idleTimers[key] = work
        queue.asyncAfter(deadline: .now() + idleTimeout, execute: work)
    }

    private func serve(_ connection: NWConnection) {
        guard connections < Self.maxConnections else {
            connection.cancel()
            return
        }
        connections += 1
        connected(connections)
        connection.stateUpdateHandler = { [weak self, weak connection] state in
            switch state {
            case .failed:
                connection?.cancel()
            case .cancelled:
                guard let self else { return }
                if let connection {
                    self.disarmIdle(connection)
                }
                self.connections -= 1
                self.connected(self.connections)
            default:
                break
            }
        }
        connection.start(queue: queue)
        receive(connection, lines: Lines(), work: DispatchQueue(label: "line-server.connection", qos: .userInitiated))
    }

    private func receive(_ connection: NWConnection, lines: Lines, work: DispatchQueue) {
        armIdle(connection)
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, done, error in
            guard let self else { return }
            self.disarmIdle(connection)
            var nextLines = lines
            guard let complete = nextLines.add(data ?? Data()) else {
                connection.cancel()  // a request past Lines.requestMax
                return
            }
            let remaining = nextLines
            // Encode and send pipelined replies one at a time, waiting for .contentProcessed before encoding the next
            // so a pipelined burst cannot queue gigabytes of JPEGs and a dead peer aborts immediately.
            self.sendLines(complete[...], on: connection, lines: remaining, done: done, readError: error, work: work)
        }
    }

    private func sendLines(
        _ pending: ArraySlice<Data>, on connection: NWConnection, lines: Lines, done: Bool,
        readError: NWError?, work: DispatchQueue
    ) {
        guard let line = pending.first else {
            if readError != nil {
                connection.cancel()
            } else if done {
                // The peer has finished sending. A send returns before its bytes go out, and a cancel straight
                // after dropped them: close behind the replies instead (re-check tk1-skills-2 R2-4).
                connection.send(
                    content: nil, contentContext: .finalMessage, isComplete: true,
                    completion: .contentProcessed { _ in connection.cancel() })
            } else {
                queue.async { self.receive(connection, lines: lines, work: work) }
            }
            return
        }
        let rest = pending.dropFirst()
        work.async { [weak self] in
            guard let self else { return }
            let reply = self.answer(line)
            connection.send(
                content: reply,
                completion: .contentProcessed { [weak self] sendError in
                    guard let self else { return }
                    if sendError != nil {
                        connection.cancel()
                        return
                    }
                    self.sendLines(rest, on: connection, lines: lines, done: done, readError: readError, work: work)
                }
            )
        }
    }
}
