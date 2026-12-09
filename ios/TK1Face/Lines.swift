import Foundation

/// The request lines arriving on one connection: one JSON object and a newline each.
struct Lines: Sendable {
    /// Bytes a request may run to. The robot's longest, a face with its 120-character caption, is under 1 kB: a stream
    /// that runs on without a newline is not the robot, and it grew the buffer until the app ran out of memory
    /// (Neon review 2026-12-02, M12).
    static let requestMax = 64 * 1024
    /// Maximum JSON container (`{`/`[`) nesting depth accepted before invoking Foundation's JSONSerialization.
    /// Foundation's recursive parser overflows a 512 KiB GCD worker stack around depth ~470 on nested objects
    /// (well under `requestMax`); robot requests are flat depth-1 objects (OPUS-R20-1).
    static let jsonMaxDepth = 8
    private var buffer = Data()

    /// Zero-allocation iterative byte-level pre-check that `data` is UTF-8 safe (no NUL/UTF-16/UTF-32 BOM bytes)
    /// and never nests `{` or `[` past `maxDepth` outside JSON string literals.
    static func withinJSONDepth(_ data: Data, maxDepth: Int = jsonMaxDepth) -> Bool {
        guard maxDepth >= 0 else { return false }
        return data.withUnsafeBytes { bytes in
            var depth = 0
            var inString = false
            var escaped = false
            for byte in bytes {
                // Reject NUL and illegal UTF-8 bytes (0xFE/0xFF) so JSONSerialization cannot auto-switch to UTF-16/32.
                if byte == 0x00 || byte == 0xFE || byte == 0xFF {
                    return false
                }
                if inString {
                    if escaped {
                        escaped = false
                    } else if byte == 0x5C {  // '\'
                        escaped = true
                    } else if byte == 0x22 {  // '"'
                        inString = false
                    }
                    continue
                }
                switch byte {
                case 0x22:  // '"'
                    inString = true
                case 0x7B, 0x5B:  // '{', '['
                    depth += 1
                    if depth > maxDepth {
                        return false
                    }
                case 0x7D, 0x5D:  // '}', ']'
                    if depth == 0 {
                        return false
                    }
                    depth -= 1
                default:
                    break
                }
            }
            return !inString && depth == 0
        }
    }

    /// Parse one JSON object request line after enforcing `jsonMaxDepth` without allocating.
    static func parseRequest(_ line: Data, maxDepth: Int = jsonMaxDepth) -> [String: Any]? {
        guard withinJSONDepth(line, maxDepth: maxDepth) else { return nil }
        return (try? JSONSerialization.jsonObject(with: line)) as? [String: Any]
    }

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
