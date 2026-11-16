import SwiftUI

/// Two eyes on black, shaped by the expression, blinking every few seconds, with a caption underneath.
struct FaceView: View {
    let face: Face
    let sensors: Sensors

    var body: some View {
        TimelineView(.animation) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            let blinking = t.truncatingRemainder(dividingBy: 4.0) < 0.12
            GeometryReader { geometry in
                let size = geometry.size
                ZStack {
                    Color.black.ignoresSafeArea()
                    HStack(spacing: size.width * 0.22) {
                        Eye(expression: face.expression, blinking: blinking, left: true)
                        Eye(expression: face.expression, blinking: blinking, left: false)
                    }
                    .frame(height: size.height * 0.42)
                    .offset(y: -size.height * 0.06)
                    VStack {
                        Spacer()
                        Text(face.caption)
                            .font(.system(size: size.height * 0.07, weight: .medium, design: .rounded))
                            .foregroundStyle(.white.opacity(0.9))
                            .multilineTextAlignment(.center)
                            .padding(.bottom, size.height * 0.06)
                    }
                    Circle()
                        .fill(face.connected ? Color.green : Color.orange)
                        .frame(width: 8, height: 8)
                        .position(x: size.width - 14, y: 14)
                }
            }
        }
        .animation(.easeInOut(duration: 0.25), value: face.expression)
    }
}

private struct Eye: View {
    let expression: Expression
    let blinking: Bool
    let left: Bool

    private var openness: CGFloat {
        switch expression {
        case .happy: 0.45
        case .surprised: 1.15
        case .sleepy: 0.25
        case .thinking: left ? 0.55 : 0.8
        case .neutral, .listening: 0.85
        }
    }

    var body: some View {
        let open: CGFloat = blinking ? 0.08 : openness
        RoundedRectangle(cornerRadius: 40, style: .continuous)
            .fill(expression == .listening ? Color.cyan : Color.white)
            .aspectRatio(0.62, contentMode: .fit)
            .scaleEffect(x: 1.0, y: open, anchor: expression == .happy ? .bottom : .center)
    }
}
