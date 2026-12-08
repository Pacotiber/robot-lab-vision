import Foundation

/// Rounded so a frame with two hands stays around 2 kB.
func rounded(_ value: Float, _ step: Double) -> Double { (Double(value) / step).rounded() * step }

/// One camera frame as sent to the PC (UDP, JSON). Must stay in step with `parse_phone` in so101/phone_hand.py.
struct FrameMessage: Encodable {
    let v = 1
    let seq: Int
    let t: Double             // phone time, seconds
    let w: Int                // size of the image the pixel landmarks refer to
    let h: Int
    let K: [Double]           // fx, fy, cx, cy for that size
    let camera: String        // "back-dual-wide", "back-wide", "front-truedepth"
    let accuracy: String?     // depth "absolute" / "relative"; absent without depth
    let hands: [HandMessage]
}

struct HandMessage: Encodable {
    let label: String         // MediaPipe handedness ("Left" / "Right"), as for a selfie
    let score: Double
    let uv: [[Double]]        // 21 x [x, y] in pixels, 0.1 px
    let world: [[Double]]     // 21 x [x, y, z] metres, camera axes, around the hand centre, 0.1 mm
    let depth: [Double?]      // 21 depths in metres from the depth map (1 mm), null where unknown
}
