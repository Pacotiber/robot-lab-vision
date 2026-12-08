import AVFoundation
import CoreImage
import ImageIO
import MediaPipeTasksCommon
import MediaPipeTasksVision
import simd
import UIKit

/// Which camera films the hand. The phone lies flat, the chosen camera looking at the ceiling.
enum CameraChoice: String, CaseIterable, Identifiable {
    case backDual = "back-dual-wide"    // the two rear cameras: Apple's stereo depth measures the hand size
    case backWide = "back-wide"         // rear wide camera only, no depth
    case front = "front-truedepth"      // front TrueDepth: absolute depth, phone screen up

    var id: String { rawValue }
    var title: String {
        switch self {
        case .backDual: return "Arrière ×2 (profondeur stéréo)"
        case .backWide: return "Arrière grand-angle"
        case .front: return "Avant TrueDepth"
        }
    }
}

struct PipelineStatus: Equatable {
    var camera = "—"
    var size = "—"
    var depth = "aucune"
    var fps = 0.0
    var hands = 0
    var error: String?
}

/// Camera -> MediaPipe HandLandmarker -> JSON (UDP) + JPEG (TCP). Everything runs on one serial queue;
/// late frames are dropped by AVFoundation so the latency stays at one frame.
final class CameraPipeline: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate,
    AVCaptureDataOutputSynchronizerDelegate {

    let session = AVCaptureSession()
    var onStatus: ((PipelineStatus) -> Void)?

    private let link: Link
    private let queue = DispatchQueue(label: "handcam.camera", qos: .userInteractive)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let depthOutput = AVCaptureDepthDataOutput()
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private var landmarker: HandLandmarker?
    private let ciContext = CIContext()
    private let encoder = JSONEncoder()

    private var cameraName = ""
    private var fieldOfView: Float = 0          // horizontal, degrees, fallback for the intrinsics
    private var seq = 0
    private var lastTimestamp = -1
    private var status = PipelineStatus()
    private var frameTimes: [Double] = []
    private var lastReport = 0.0

    /// One JPEG every `videoEvery` frames for the dashboard (the landmarks go out on every frame).
    let videoEvery = 2
    let videoWidth: CGFloat = 640

    init(link: Link) {
        self.link = link
        super.init()
    }

    func start(_ choice: CameraChoice) {
        queue.async {
            do {
                if self.landmarker == nil { self.landmarker = try Self.makeLandmarker() }
                self.session.stopRunning()
                try self.configure(choice)
                self.session.startRunning()
            } catch {
                self.status.error = error.localizedDescription
                self.report(force: true)
            }
        }
    }

    func stop() {
        queue.async { self.session.stopRunning() }
    }

    // MARK: - Setup

    private static func makeLandmarker() throws -> HandLandmarker {
        guard let path = Bundle.main.path(forResource: "hand_landmarker", ofType: "task") else {
            throw PipelineError("hand_landmarker.task absent de l'app (voir iPhoneApp/README)")
        }
        let options = HandLandmarkerOptions(
            baseOptions: BaseOptions(modelAssetPath: path),
            runningMode: .video,
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5)
        return try HandLandmarker(options: options)
    }

    private func pickDevice(_ choice: CameraChoice) -> (AVCaptureDevice, String)? {
        let back = AVCaptureDevice.Position.back
        switch choice {
        case .backDual:
            if let d = AVCaptureDevice.default(.builtInDualWideCamera, for: .video, position: back) {
                return (d, CameraChoice.backDual.rawValue)
            }
            return pickDevice(.backWide)
        case .backWide:
            return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: back)
                .map { ($0, CameraChoice.backWide.rawValue) }
        case .front:
            if let d = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front) {
                return (d, CameraChoice.front.rawValue)
            }
            return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
                .map { ($0, "front-wide") }
        }
    }

    private func configure(_ choice: CameraChoice) throws {
        guard let picked = pickDevice(choice) else { throw PipelineError("caméra introuvable") }
        let (device, name) = picked
        cameraName = name
        let wantDepth = choice != .backWide

        session.beginConfiguration()
        for input in session.inputs { session.removeInput(input) }
        for output in session.outputs { session.removeOutput(output) }
        session.sessionPreset = .inputPriority

        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else {
            session.commitConfiguration()
            throw PipelineError("caméra inutilisable")
        }
        session.addInput(input)

        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        guard session.canAddOutput(videoOutput) else {
            session.commitConfiguration()
            throw PipelineError("sortie vidéo impossible")
        }
        session.addOutput(videoOutput)

        let (format, depthFormat) = Self.chooseFormat(device, wantDepth: wantDepth)
        var hasDepth = false
        if depthFormat != nil, session.canAddOutput(depthOutput) {
            session.addOutput(depthOutput)
            depthOutput.isFilteringEnabled = true
            depthOutput.alwaysDiscardsLateDepthData = true
            hasDepth = true
        }

        try device.lockForConfiguration()
        if let format {
            device.activeFormat = format
            if hasDepth, let depthFormat { device.activeDepthDataFormat = depthFormat }
            if let range = format.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) {
                let rate = max(range.minFrameRate, min(30, range.maxFrameRate))
                let duration = CMTime(seconds: 1 / rate, preferredTimescale: 1_000_000)
                device.activeVideoMinFrameDuration = duration
                device.activeVideoMaxFrameDuration = duration
            }
        }
        device.unlockForConfiguration()
        fieldOfView = device.activeFormat.videoFieldOfView

        if let connection = videoOutput.connection(with: .video) {
            // Native sensor orientation, never rotated nor mirrored: the PC's geometry relies on it.
            if connection.isCameraIntrinsicMatrixDeliverySupported {
                connection.isCameraIntrinsicMatrixDeliveryEnabled = true
            }
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = false
            }
        }
        if hasDepth, let connection = depthOutput.connection(with: .depthData) {
            connection.isEnabled = true
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = false
            }
        }
        session.commitConfiguration()

        if hasDepth {
            videoOutput.setSampleBufferDelegate(nil, queue: nil)
            let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOutput, depthOutput])
            sync.setDelegate(self, queue: queue)
            synchronizer = sync
        } else {
            synchronizer = nil
            videoOutput.setSampleBufferDelegate(self, queue: queue)
        }
        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        status = PipelineStatus(camera: name, size: "\(dims.width)×\(dims.height)",
                                depth: hasDepth ? "en attente" : "aucune")
        report(force: true)
    }

    /// The smallest 4:3 format at least 640 wide that streams 30 fps (with depth when asked and available),
    /// plus its largest depth format.
    private static func chooseFormat(_ device: AVCaptureDevice, wantDepth: Bool)
        -> (AVCaptureDevice.Format?, AVCaptureDevice.Format?) {
        let depthTypes: Set<OSType> = [kCVPixelFormatType_DepthFloat32, kCVPixelFormatType_DepthFloat16,
                                       kCVPixelFormatType_DisparityFloat32, kCVPixelFormatType_DisparityFloat16]
        func depthFormats(_ f: AVCaptureDevice.Format) -> [AVCaptureDevice.Format] {
            f.supportedDepthDataFormats.filter {
                depthTypes.contains(CMFormatDescriptionGetMediaSubType($0.formatDescription))
            }
        }
        func width(_ f: AVCaptureDevice.Format) -> Int32 {
            CMVideoFormatDescriptionGetDimensions(f.formatDescription).width
        }
        let usable = device.formats.filter { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width >= 640 && d.width <= 1920 && d.width * 3 == d.height * 4
                && f.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 30 }
        }
        let fullRange = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        let sorted = usable.sorted { a, b in
            if width(a) != width(b) { return width(a) < width(b) }
            return CMFormatDescriptionGetMediaSubType(a.formatDescription) == fullRange
                && CMFormatDescriptionGetMediaSubType(b.formatDescription) != fullRange
        }
        if wantDepth, let f = sorted.first(where: { !depthFormats($0).isEmpty }) {
            return (f, depthFormats(f).max { width($0) < width($1) })
        }
        return (sorted.first, nil)
    }

    // MARK: - Frames

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        process(sampleBuffer, depth: nil)
    }

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        guard let video = collection.synchronizedData(for: videoOutput) as? AVCaptureSynchronizedSampleBufferData,
              !video.sampleBufferWasDropped else { return }
        var depth: AVDepthData?
        if let d = collection.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData,
           !d.depthDataWasDropped {
            depth = d.depthData
        }
        process(video.sampleBuffer, depth: depth)
    }

    private func process(_ sampleBuffer: CMSampleBuffer, depth: AVDepthData?) {
        guard let landmarker, let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let w = CVPixelBufferGetWidth(pixels), h = CVPixelBufferGetHeight(pixels)
        let now = CACurrentMediaTime()

        var timestamp = Int(CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds * 1000)
        if timestamp <= lastTimestamp { timestamp = lastTimestamp + 1 }
        lastTimestamp = timestamp

        let result: HandLandmarkerResult
        do {
            let image = try MPImage(sampleBuffer: sampleBuffer, orientation: .up)
            result = try landmarker.detect(videoFrame: image, timestampInMilliseconds: timestamp)
        } catch {
            status.error = "MediaPipe : \(error.localizedDescription)"
            report(force: false)
            return
        }

        let depthMap = depth.map { DepthMap($0) } ?? nil
        var hands: [HandMessage] = []
        for (i, points) in result.landmarks.enumerated() where points.count == 21 && i < result.worldLandmarks.count {
            let world = result.worldLandmarks[i]
            guard world.count == 21 else { continue }
            let category = i < result.handedness.count ? result.handedness[i].first : nil
            let uv = points.map { [$0.x * Float(w), $0.y * Float(h)] }
            let depths: [Float?] = uv.map { p in depthMap?.sample(u: p[0] / Float(w), v: p[1] / Float(h)) }
            hands.append(HandMessage(
                label: category?.categoryName ?? "", score: rounded(category?.score ?? 0, 0.001),
                uv: uv.map { [rounded($0[0], 0.1), rounded($0[1], 0.1)] },
                world: world.map { [rounded($0.x, 0.0001), rounded($0.y, 0.0001), rounded($0.z, 0.0001)] },
                depth: depths.map { $0.map { rounded($0, 0.001) } }))
        }

        seq += 1
        let message = FrameMessage(seq: seq, t: (now * 1000).rounded() / 1000, w: w, h: h,
                                   K: intrinsics(sampleBuffer, depth, w, h).map { rounded($0, 0.01) },
                                   camera: cameraName, accuracy: depthMap?.accuracy, hands: hands)
        if let data = try? encoder.encode(message) { link.send(frame: data) }
        if seq % videoEvery == 0, let jpeg = jpeg(pixels) { link.send(jpeg: jpeg, seq: UInt32(truncatingIfNeeded: seq)) }

        frameTimes.append(now)
        frameTimes.removeAll { now - $0 > 1 }
        status.fps = Double(frameTimes.count)
        status.hands = hands.count
        status.error = nil
        if depth != nil { status.depth = depthMap?.accuracy ?? "illisible" }
        report(force: false)
    }

    /// fx, fy, cx, cy for a w x h image: the camera's own matrix, else the depth calibration, else the field of view.
    private func intrinsics(_ sampleBuffer: CMSampleBuffer, _ depth: AVDepthData?, _ w: Int, _ h: Int) -> [Float] {
        if let data = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,
                                      attachmentModeOut: nil) as? Data,
           data.count >= MemoryLayout<matrix_float3x3>.size {
            let m = data.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
            let k = [m.columns.0.x, m.columns.1.y, m.columns.2.x, m.columns.2.y]
            if plausible(k, w, h) { return k }
        }
        if let calibration = depth?.cameraCalibrationData {
            let m = calibration.intrinsicMatrix
            let ref = calibration.intrinsicMatrixReferenceDimensions
            let s = Float(w) / Float(ref.width)
            let k = [m.columns.0.x * s, m.columns.1.y * s, m.columns.2.x * s, m.columns.2.y * s]
            if plausible(k, w, h) { return k }
        }
        let fov = fieldOfView > 1 ? fieldOfView : 70
        let f = Float(w) / 2 / tan(fov * .pi / 360)
        return [f, f, Float(w) / 2, Float(h) / 2]
    }

    private func plausible(_ k: [Float], _ w: Int, _ h: Int) -> Bool {
        k[0] > 0 && k[1] > 0 && abs(k[2] - Float(w) / 2) < 0.2 * Float(w) && abs(k[3] - Float(h) / 2) < 0.2 * Float(h)
    }

    private func jpeg(_ pixels: CVPixelBuffer) -> Data? {
        var image = CIImage(cvPixelBuffer: pixels)
        let scale = videoWidth / image.extent.width
        if scale < 1 { image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) }
        let quality = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        return ciContext.jpegRepresentation(of: image, colorSpace: CGColorSpaceCreateDeviceRGB(),
                                            options: [quality: 0.5])
    }

    private func report(force: Bool) {
        let now = CACurrentMediaTime()
        guard force || now - lastReport > 0.5 else { return }
        lastReport = now
        let snapshot = status
        let callback = onStatus
        DispatchQueue.main.async { callback?(snapshot) }
    }
}

/// A depth map in metres, read under each landmark (median of a 5 x 5 patch, so a fingertip on an edge survives).
private struct DepthMap {
    let values: [Float]
    let width: Int
    let height: Int
    let accuracy: String

    init?(_ data: AVDepthData) {
        let depth = data.depthDataType == kCVPixelFormatType_DepthFloat32
            ? data : data.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        let map = depth.depthDataMap
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return nil }
        width = CVPixelBufferGetWidth(map)
        height = CVPixelBufferGetHeight(map)
        let rowBytes = CVPixelBufferGetBytesPerRow(map)
        var values = [Float](repeating: .nan, count: width * height)
        for y in 0..<height {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float32.self)
            for x in 0..<width { values[y * width + x] = row[x] }
        }
        self.values = values
        accuracy = data.depthDataAccuracy == .absolute ? "absolute" : "relative"
    }

    /// (u, v) in 0...1 of the video image, which the depth map covers in the same orientation.
    func sample(u: Float, v: Float) -> Float? {
        guard u.isFinite, v.isFinite, u >= 0, u < 1, v >= 0, v < 1 else { return nil }  // landmark off the image
        let cx = Int(u * Float(width)), cy = Int(v * Float(height))
        var found: [Float] = []
        for y in max(0, cy - 2)...min(height - 1, cy + 2) {
            for x in max(0, cx - 2)...min(width - 1, cx + 2) {
                let d = values[y * width + x]
                if d.isFinite && d > 0.05 && d < 5 { found.append(d) }
            }
        }
        guard found.count >= 3 else { return nil }
        found.sort()
        return found[found.count / 2]
    }
}

struct PipelineError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
