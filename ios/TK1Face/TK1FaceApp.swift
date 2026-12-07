import SwiftUI

/// The tk1's face and extra senses. The robot's computer connects over the local network and asks for a face,
/// a photo, a depth map or the phone's status, one JSON line at a time (see RobotLink).
@main
struct TK1FaceApp: App {
    @Environment(\.scenePhase) private var scenePhase
    @State private var face = Face()
    @State private var sensors = Sensors()
    @State private var link: RobotLink?

    var body: some Scene {
        WindowGroup {
            FaceView(face: face)
                .statusBarHidden()
                .persistentSystemOverlays(.hidden)
                .onAppear {
                    UIApplication.shared.isIdleTimerDisabled = true
                    // onAppear can run again (the scene coming back): a second start reset ARKit's world mid-walk,
                    // and a second listener could not have the port (Neon review 2026-12-02, M12)
                    guard link == nil else { return }
                    sensors.start()
                    let link = RobotLink(face: face, sensors: sensors)
                    link.start()
                    self.link = link
                }
                .onChange(of: scenePhase) { _, phase in
                    sensors.setForeground(phase == .active)
                }
        }
    }
}
