import SwiftUI

/// The TK1's face and extra senses. The robot's computer connects over the local network and asks for a face,
/// a photo, a depth map or the phone's status, one JSON line at a time (see RobotLink).
@main
struct TK1FaceApp: App {
    @State private var face = Face()
    @State private var sensors = Sensors()
    @State private var link: RobotLink?

    var body: some Scene {
        WindowGroup {
            FaceView(face: face, sensors: sensors)
                .statusBarHidden()
                .persistentSystemOverlays(.hidden)
                .onAppear {
                    UIApplication.shared.isIdleTimerDisabled = true
                    sensors.start()
                    let link = RobotLink(face: face, sensors: sensors)
                    link.start()
                    self.link = link
                }
        }
    }
}
