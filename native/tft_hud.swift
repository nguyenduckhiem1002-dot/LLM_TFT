import AppKit
import WebKit

@MainActor
final class HudController: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var panel: NSPanel!
    private var webView: WKWebView!
    private var pinButton: NSButton!
    private var alphaButton: NSButton!
    private var sizeButton: NSButton!
    private var throughButton: NSButton!
    private var clickThroughTimer: Timer?
    private var isAlwaysOnTop = true
    private var isCompact = false
    private var isClickThrough = false
    private let alphaSteps: [CGFloat] = [0.90, 0.74, 1.0]
    private var alphaIndex = 0
    private let targetURL: URL

    init(url: URL) {
        self.targetURL = url
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let width: CGFloat = 390
        let height: CGFloat = min(820, screenFrame.height - 40)
        let originX = screenFrame.maxX - width - 16
        let originY = screenFrame.maxY - height - 16

        let rect = NSRect(x: originX, y: originY, width: width, height: height)
        panel = NSPanel(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .utilityWindow, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.title = "TFT Overlay · 19.2b"
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.hidesOnDeactivate = false
        panel.isFloatingPanel = true
        panel.isReleasedWhenClosed = false
        panel.alphaValue = alphaSteps[alphaIndex]
        panel.delegate = self
        panel.backgroundColor = NSColor(calibratedRed: 0.06, green: 0.07, blue: 0.10, alpha: 0.96)

        let container = NSView(frame: NSRect(x: 0, y: 0, width: width, height: height))
        container.autoresizingMask = [.width, .height]

        let toolbarHeight: CGFloat = 32
        let toolbar = NSView(frame: NSRect(x: 0, y: height - toolbarHeight, width: width, height: toolbarHeight))
        toolbar.autoresizingMask = [.width, .minYMargin]
        toolbar.wantsLayer = true
        toolbar.layer?.backgroundColor = NSColor(calibratedRed: 0.10, green: 0.11, blue: 0.15, alpha: 0.98).cgColor

        pinButton = NSButton(title: "Pin: ON", target: self, action: #selector(toggleAlwaysOnTop))
        pinButton.bezelStyle = .rounded
        pinButton.frame = NSRect(x: 6, y: 3, width: 70, height: 25)
        toolbar.addSubview(pinButton)

        alphaButton = NSButton(title: "Alpha: 90%", target: self, action: #selector(cycleAlpha))
        alphaButton.bezelStyle = .rounded
        alphaButton.frame = NSRect(x: 80, y: 3, width: 86, height: 25)
        toolbar.addSubview(alphaButton)

        sizeButton = NSButton(title: "Mini", target: self, action: #selector(toggleCompactSize))
        sizeButton.bezelStyle = .rounded
        sizeButton.frame = NSRect(x: 170, y: 3, width: 54, height: 25)
        toolbar.addSubview(sizeButton)

        throughButton = NSButton(title: "Xuyên: OFF", target: self, action: #selector(toggleClickThrough))
        throughButton.bezelStyle = .rounded
        throughButton.frame = NSRect(x: 228, y: 3, width: 88, height: 25)
        toolbar.addSubview(throughButton)

        let reloadButton = NSButton(title: "↻", target: self, action: #selector(reloadWebView))
        reloadButton.bezelStyle = .rounded
        reloadButton.frame = NSRect(x: 320, y: 3, width: 34, height: 25)
        toolbar.addSubview(reloadButton)

        let webConfig = WKWebViewConfiguration()
        webView = WKWebView(frame: NSRect(x: 0, y: 0, width: width, height: height - toolbarHeight), configuration: webConfig)
        webView.autoresizingMask = [.width, .height]
        webView.setValue(false, forKey: "drawsBackground")

        container.addSubview(webView)
        container.addSubview(toolbar)
        panel.contentView = container
        panel.makeKeyAndOrderFront(nil)

        webView.load(URLRequest(url: targetURL))
    }

    @objc func toggleAlwaysOnTop() {
        isAlwaysOnTop.toggle()
        panel.level = isAlwaysOnTop ? .floating : .normal
        panel.isFloatingPanel = isAlwaysOnTop
        pinButton.title = isAlwaysOnTop ? "Pin: ON" : "Pin: OFF"
    }

    @objc func cycleAlpha() {
        alphaIndex = (alphaIndex + 1) % alphaSteps.count
        let val = alphaSteps[alphaIndex]
        panel.alphaValue = val
        alphaButton.title = "Alpha: \(Int(val * 100))%"
    }

    @objc func toggleCompactSize() {
        isCompact.toggle()
        var frame = panel.frame
        let newW: CGFloat = isCompact ? 360 : 390
        let newH: CGFloat = isCompact ? 410 : 820
        let topY = frame.maxY
        frame.origin.x = frame.maxX - newW
        frame.origin.y = topY - newH
        frame.size = NSSize(width: newW, height: newH)
        panel.setFrame(frame, display: true, animate: true)
        sizeButton.title = isCompact ? "Full" : "Mini"
        let jsFlag = isCompact ? "true" : "false"
        webView.evaluateJavaScript("window.setCompactMode && window.setCompactMode(\(jsFlag))")
    }

    @objc func toggleClickThrough() {
        isClickThrough.toggle()
        throughButton.title = isClickThrough ? "Xuyên: ON" : "Xuyên: OFF"
        if isClickThrough {
            startClickThroughMonitor()
        } else {
            clickThroughTimer?.invalidate()
            clickThroughTimer = nil
            panel.ignoresMouseEvents = false
        }
    }

    private func startClickThroughMonitor() {
        clickThroughTimer?.invalidate()
        clickThroughTimer = Timer.scheduledTimer(withTimeInterval: 0.12, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self = self, self.isClickThrough else { return }
                let mouse = NSEvent.mouseLocation
                let frame = self.panel.frame
                let inHeaderX = mouse.x >= frame.minX && mouse.x <= frame.maxX
                let inHeaderY = mouse.y >= (frame.maxY - 62) && mouse.y <= frame.maxY
                self.panel.ignoresMouseEvents = !(inHeaderX && inHeaderY)
            }
        }
    }

    @objc func reloadWebView() {
        webView.reload()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }
}

let args = CommandLine.arguments
var urlString = "http://127.0.0.1:8765"
if let idx = args.firstIndex(of: "--url"), idx + 1 < args.count {
    urlString = args[idx + 1]
}
let url = URL(string: urlString) ?? URL(string: "http://127.0.0.1:8765")!

MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    let controller = HudController(url: url)
    app.delegate = controller
    app.activate(ignoringOtherApps: true)
    app.run()
}
