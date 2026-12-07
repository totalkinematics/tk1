import Foundation

/// The request lines arriving on one connection: one JSON object and a newline each.
struct Lines: Sendable {
    /// Bytes a request may run to. The robot's longest, a face with its 120-character caption, is under 1 kB: a stream
    /// that runs on without a newline is not the robot, and it grew the buffer until the app ran out of memory
    /// (Neon review 2026-12-02, M12).
    static let requestMax = 64 * 1024
    private var buffer = Data()

    /// The lines completed by what arrived, in order, or nil once a request runs past requestMax.
    mutating func add(_ data: Data) -> [Data]? {
        buffer.append(data)
        var lines: [Data] = []
        while let newline = buffer.firstIndex(of: 0x0A) {
            let line = Data(buffer[buffer.startIndex..<newline])
            buffer.removeSubrange(buffer.startIndex...newline)
            guard line.count <= Self.requestMax else { return nil }
            lines.append(line)
        }
        return buffer.count > Self.requestMax ? nil : lines
    }
}
