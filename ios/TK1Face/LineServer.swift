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
    private let answer: @Sendable (Data) -> Data
    private let connected: @Sendable (Int) -> Void
    private let queue = DispatchQueue(label: "line-server")
    private var listener: NWListener?
    private var connections = 0

    /// `answer` runs on the connection's own serial queue, off the main thread; `connected` is told how many
    /// connections are open whenever that changes.
    init(
        port: NWEndpoint.Port, parameters: NWParameters = .tcp, service: NWListener.Service? = nil,
        retry: TimeInterval = 2, answer: @escaping @Sendable (Data) -> Data,
        connected: @escaping @Sendable (Int) -> Void
    ) {
        self.port = port
        self.parameters = parameters
        self.service = service
        self.retry = retry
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

    private func serve(_ connection: NWConnection) {
        connections += 1
        connected(connections)
        connection.stateUpdateHandler = { [weak self, weak connection] state in
            switch state {
            case .failed:
                connection?.cancel()
            case .cancelled:
                guard let self else { return }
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
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, done, error in
            guard let self else { return }
            var lines = lines
            guard let complete = lines.add(data ?? Data()) else {
                connection.cancel()  // a request past Lines.requestMax
                return
            }
            for line in complete {
                work.async {
                    connection.send(content: self.answer(line), completion: .contentProcessed { _ in })
                }
            }
            if done || error != nil {
                work.async { connection.cancel() }  // after the replies already asked for
            } else {
                self.receive(connection, lines: lines, work: work)
            }
        }
    }
}
