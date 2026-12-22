import AppKit
import CoreGraphics
import Foundation

struct OverlayBox: Codable {
    let x: Double
    let y: Double
    let w: Double
    let h: Double
    let color: String
    let label: String
}

struct OverlayPayload: Codable {
    let visible: Bool
    let window_id: Int?
    let boxes: [OverlayBox]
    let lines: [String]?
}

final class OverlayCanvasView: NSView {
    var boxes: [OverlayBox] = [] {
        didSet { needsDisplay = true }
    }
    var lines: [String] = [] {
        didSet { needsDisplay = true }
    }

    override var isFlipped: Bool { true }

    private func nsColor(for name: String) -> NSColor {
        switch name.lowercased() {
        case "green":
            return NSColor(calibratedRed: 0.133, green: 0.773, blue: 0.369, alpha: 1.0) // #22c55e
        case "blue":
            return NSColor(calibratedRed: 0.220, green: 0.741, blue: 0.973, alpha: 1.0) // #38bdf8
        case "yellow":
            return NSColor(calibratedRed: 0.980, green: 0.800, blue: 0.082, alpha: 1.0) // #facc15
        case "amber":
            return NSColor(calibratedRed: 0.961, green: 0.620, blue: 0.043, alpha: 1.0) // #f59e0b
        default:
            return NSColor(calibratedRed: 0.612, green: 0.639, blue: 0.686, alpha: 1.0) // #9ca3af
        }
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        let W = bounds.width
        let H = bounds.height
        guard W > 0, H > 0 else { return }

        let font = NSFont.boldSystemFont(ofSize: 12)
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: NSColor.white,
        ]

        for box in boxes {
            let rx = CGFloat(box.x) * W
            let ry = CGFloat(box.y) * H
            let rw = CGFloat(box.w) * W
            let rh = CGFloat(box.h) * H
            let rect = NSRect(x: rx, y: ry, width: rw, height: rh)
            let baseColor = nsColor(for: box.color)

            let path = NSBezierPath(roundedRect: rect, xRadius: 6, yRadius: 6)
            baseColor.setStroke()
            path.lineWidth = 3.0
            path.stroke()

            if !box.label.isEmpty {
                let text = box.label as NSString
                let textSize = text.size(withAttributes: attrs)
                let padX: CGFloat = 6
                let padY: CGFloat = 2
                let badgeW = textSize.width + padX * 2
                let badgeH = textSize.height + padY * 2
                var badgeY = ry - badgeH - 2
                if badgeY < 2 {
                    badgeY = ry + 3
                }
                let badgeX = min(max(2, rx), max(2, W - badgeW - 2))
                let badgeRect = NSRect(x: badgeX, y: badgeY, width: badgeW, height: badgeH)

                let bgPath = NSBezierPath(roundedRect: badgeRect, xRadius: 4, yRadius: 4)
                baseColor.withAlphaComponent(0.85).setFill()
                bgPath.fill()

                text.draw(at: NSPoint(x: badgeX + padX, y: badgeY + padY), withAttributes: attrs)
            }
        }
        drawTextPanel()
    }

    private func drawTextPanel() {
        guard !lines.isEmpty else { return }
        let W = bounds.width
        let maxW = min(max(200, W * 0.32), W - 16)
        let para = NSMutableParagraphStyle()
        para.lineBreakMode = .byWordWrapping
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 13, weight: .semibold),
            .foregroundColor: NSColor.white,
            .paragraphStyle: para,
        ]
        let body = lines.joined(separator: "\n") as NSString
        let bound = body.boundingRect(
            with: NSSize(width: maxW - 20, height: 10000),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: attrs
        )
        let panelH = ceil(bound.height) + 16
        let rect = NSRect(x: 8, y: 8, width: maxW, height: panelH)
        NSColor(calibratedRed: 0.05, green: 0.06, blue: 0.09, alpha: 0.84).setFill()
        NSBezierPath(roundedRect: rect, xRadius: 8, yRadius: 8).fill()
        let border = NSBezierPath(roundedRect: rect, xRadius: 8, yRadius: 8)
        NSColor(calibratedRed: 0.22, green: 0.74, blue: 0.97, alpha: 0.9).setStroke()
        border.lineWidth = 1.5
        border.stroke()
        body.draw(
            with: NSRect(x: rect.minX + 10, y: rect.minY + 8, width: rect.width - 20, height: panelH - 16),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: attrs
        )
    }
}

@MainActor
final class OverlayController: NSObject, NSApplicationDelegate {
    private var window: NSWindow!
    private var canvas: OverlayCanvasView!
    private var pollTimer: Timer?
    private let overlayURL: URL
    private var isFetching = false

    init(baseURL: URL) {
        self.overlayURL = baseURL.appendingPathComponent("api/overlay")
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let initialRect = NSRect(x: 0, y: 0, width: 400, height: 300)
        window = NSWindow(
            contentRect: initialRect,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        window.ignoresMouseEvents = true
        window.level = .floating
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        window.isReleasedWhenClosed = false

        canvas = OverlayCanvasView(frame: NSRect(x: 0, y: 0, width: initialRect.width, height: initialRect.height))
        canvas.autoresizingMask = [.width, .height]
        window.contentView = canvas
        window.orderOut(nil)

        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.pollOverlay()
            }
        }
    }

    private func pollOverlay() {
        guard !isFetching else { return }
        isFetching = true

        var req = URLRequest(url: overlayURL)
        req.timeoutInterval = 0.35

        URLSession.shared.dataTask(with: req) { [weak self] data, _, error in
            let payload: OverlayPayload?
            if error == nil, let data = data {
                payload = try? JSONDecoder().decode(OverlayPayload.self, from: data)
            } else {
                payload = nil
            }
            Task { @MainActor in
                guard let self = self else { return }
                self.isFetching = false
                self.applyPayload(payload)
            }
        }.resume()
    }

    private func findWindowFrameAndPID(windowID: Int) -> (NSRect, pid_t)? {
        guard let infoList = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]] else {
            return nil
        }
        guard let mainScreenHeight = NSScreen.screens.first?.frame.height else {
            return nil
        }
        for info in infoList {
            guard let wid = info[kCGWindowNumber as String] as? Int, wid == windowID,
                  let bounds = info[kCGWindowBounds as String] as? [String: Any],
                  let pid = info[kCGWindowOwnerPID as String] as? pid_t else {
                continue
            }
            let x = (bounds["X"] as? NSNumber)?.doubleValue ?? 0
            let y = (bounds["Y"] as? NSNumber)?.doubleValue ?? 0
            let w = (bounds["Width"] as? NSNumber)?.doubleValue ?? 0
            let h = (bounds["Height"] as? NSNumber)?.doubleValue ?? 0
            if w < 100 || h < 100 { return nil }
            let cocoaY = mainScreenHeight - CGFloat(y + h)
            return (NSRect(x: CGFloat(x), y: cocoaY, width: CGFloat(w), height: CGFloat(h)), pid)
        }
        return nil
    }

    private func applyPayload(_ payload: OverlayPayload?) {
        guard let payload = payload, payload.visible, let wid = payload.window_id else {
            window.orderOut(nil)
            return
        }
        guard let (targetFrame, ownerPID) = findWindowFrameAndPID(windowID: wid) else {
            window.orderOut(nil)
            return
        }
        guard let frontPID = NSWorkspace.shared.frontmostApplication?.processIdentifier,
              frontPID == ownerPID else {
            window.orderOut(nil)
            return
        }

        if window.frame != targetFrame {
            window.setFrame(targetFrame, display: true)
        }
        canvas.boxes = payload.boxes
        canvas.lines = payload.lines ?? []
        window.orderFrontRegardless()
    }
}

let args = CommandLine.arguments
var urlString = "http://127.0.0.1:8765"
if let idx = args.firstIndex(of: "--url"), idx + 1 < args.count {
    urlString = args[idx + 1]
}
let baseURL = URL(string: urlString) ?? URL(string: "http://127.0.0.1:8765")!

MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let controller = OverlayController(baseURL: baseURL)
    app.delegate = controller
    app.run()
}
