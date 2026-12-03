import simd

/// A pinhole camera's fx, fy, cx, cy in pixels.
enum Pinhole {
    /// ARKit's intrinsics, which are for the captured image, carried to another image of the same field, such as the
    /// LiDAR depth map: x by the ratio of the widths and y by the ratio of the heights. One ratio, the widths', for both
    /// was right only while the two images had the same shape (Neon review 2026-12-02, M12).
    static func scaled(_ k: simd_float3x3, from image: (width: Int, height: Int), to map: (width: Int, height: Int)) -> [Float] {
        let x = Float(map.width) / Float(image.width), y = Float(map.height) / Float(image.height)
        return [k[0][0] * x, k[1][1] * y, k[2][0] * x, k[2][1] * y]
    }
}
