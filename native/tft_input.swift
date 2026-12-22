import AppKit
import CoreGraphics
import Foundation

func printJSON(_ obj: Any) {
    if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
       let str = String(data: data, encoding: .utf8) {
        print(str)
    }
}

func fail(_ msg: String, code: Int32 = 1) -> Never {
    printJSON(["ok": false, "error": msg])
    exit(code)
}

struct WinInfo {
    let id: Int
    let pid: pid_t
    let x: Double
    let y: Double
    let w: Double
    let h: Double
}

func findWindow(_ id: Int) -> WinInfo? {
    guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]] else {
        return nil
    }
    for info in list {
        guard let wid = info[kCGWindowNumber as String] as? Int, wid == id,
              let bounds = info[kCGWindowBounds as String] as? [String: Any],
              let pid = info[kCGWindowOwnerPID as String] as? pid_t else { continue }
        return WinInfo(
            id: wid,
            pid: pid,
            x: (bounds["X"] as? NSNumber)?.doubleValue ?? 0,
            y: (bounds["Y"] as? NSNumber)?.doubleValue ?? 0,
            w: (bounds["Width"] as? NSNumber)?.doubleValue ?? 0,
            h: (bounds["Height"] as? NSNumber)?.doubleValue ?? 0
        )
    }
    return nil
}

func arg(_ flag: String, _ args: [String]) -> String? {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
    return args[i + 1]
}

func argDouble(_ flag: String, _ args: [String]) -> Double? {
    guard let s = arg(flag, args) else { return nil }
    return Double(s)
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    fail("Usage: tft-input <status|click|drag|key> --window-id <id> ...")
}

let cmd = args[1]
if cmd == "status" {
    printJSON(["ok": true, "accessibility": AXIsProcessTrusted()])
    exit(0)
}
if cmd == "prompt" {
    let trusted = AXIsProcessTrustedWithOptions(
        [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
    )
    printJSON(["ok": true, "accessibility": trusted])
    exit(0)
}

guard let widStr = arg("--window-id", args), let wid = Int(widStr) else {
    fail("Missing --window-id")
}
guard let win = findWindow(wid), win.w > 50, win.h > 50 else {
    fail("Window \(wid) not found on screen")
}
if !AXIsProcessTrusted() {
    fail("macOS Accessibility permission not granted for the process running tft-input (System Settings -> Privacy & Security -> Accessibility)", code: 3)
}
// Never activate another app on behalf of autoplay.
func requireFocus() {
    guard NSWorkspace.shared.frontmostApplication?.processIdentifier == win.pid else {
        fail("Game window is not frontmost; skipping input", code: 2)
    }
}
requireFocus()
if cmd == "focus" {
    printJSON(["ok": true])
    exit(0)
}

let src = CGEventSource(stateID: .hidSystemState)

func postMouse(_ type: CGEventType, _ p: CGPoint, button: CGMouseButton = .left) {
    if let e = CGEvent(mouseEventSource: src, mouseType: type, mouseCursorPosition: p, mouseButton: button) {
        e.post(tap: .cghidEventTap)
    }
}

func sleepMs(_ ms: Double) {
    usleep(useconds_t(ms * 1000.0))
}

func globalPoint(_ nx: Double, _ ny: Double) -> CGPoint {
    CGPoint(x: win.x + nx * win.w, y: win.y + ny * win.h)
}

switch cmd {
case "click":
    guard let nx = argDouble("--nx", args), let ny = argDouble("--ny", args) else {
        fail("Missing --nx/--ny")
    }
    let p = globalPoint(nx, ny)
    let right = arg("--button", args) == "right"
    let btn: CGMouseButton = right ? .right : .left
    let down: CGEventType = right ? .rightMouseDown : .leftMouseDown
    let up: CGEventType = right ? .rightMouseUp : .leftMouseUp
    postMouse(.mouseMoved, p)
    sleepMs(30)
    requireFocus()
    postMouse(down, p, button: btn)
    sleepMs(60)
    postMouse(up, p, button: btn)
    printJSON(["ok": true, "action": "click", "x": Double(p.x), "y": Double(p.y)])

case "move":
    guard let nx = argDouble("--nx", args), let ny = argDouble("--ny", args) else {
        fail("Missing --nx/--ny")
    }
    let p = globalPoint(nx, ny)
    postMouse(.mouseMoved, p)
    printJSON(["ok": true, "action": "move", "x": Double(p.x), "y": Double(p.y)])

case "drag":
    guard let x1 = argDouble("--x1", args), let y1 = argDouble("--y1", args),
          let x2 = argDouble("--x2", args), let y2 = argDouble("--y2", args) else {
        fail("Missing --x1/--y1/--x2/--y2")
    }
    let duration = argDouble("--duration", args) ?? 0.35
    let p1 = globalPoint(x1, y1)
    let p2 = globalPoint(x2, y2)
    postMouse(.mouseMoved, p1)
    sleepMs(60)
    requireFocus()
    postMouse(.leftMouseDown, p1)
    sleepMs(60)
    let steps = 18
    var last = p1
    for i in 1...steps {
        if NSWorkspace.shared.frontmostApplication?.processIdentifier != win.pid {
            postMouse(.leftMouseUp, last)
            fail("Game window is not frontmost; drag interrupted", code: 2)
        }
        let t = Double(i) / Double(steps)
        let p = CGPoint(x: p1.x + (p2.x - p1.x) * t, y: p1.y + (p2.y - p1.y) * t)
        last = p
        postMouse(.leftMouseDragged, p)
        sleepMs(duration * 1000.0 / Double(steps))
    }
    sleepMs(40)
    postMouse(.leftMouseUp, p2)
    printJSON(["ok": true, "action": "drag"])

case "key":
    guard let keyStr = arg("--key", args)?.lowercased() else { fail("Missing --key") }
    let keyMap: [String: CGKeyCode] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
        "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
        "3": 20, "4": 21, "5": 23, "6": 22, "space": 49, "esc": 53,
    ]
    guard let code = keyMap[keyStr] else { fail("Unsupported key: \(keyStr)") }
    if let down = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: true) {
        down.post(tap: .cghidEventTap)
    }
    sleepMs(50)
    if let up = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: false) {
        up.post(tap: .cghidEventTap)
    }
    printJSON(["ok": true, "action": "key", "key": keyStr])

default:
    fail("Unknown command: \(cmd)")
}
