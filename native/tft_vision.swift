import Foundation
import AppKit
import CoreGraphics
import ImageIO
import Vision

struct WindowInfo: Codable {
    let id: Int
    let owner: String
    let title: String
    let bounds: [String: Double]
    let is_tft_candidate: Bool
}

struct ROIDef: Codable {
    let x: Double
    let y: Double
    let w: Double
    let h: Double
}

struct OCRLine: Codable {
    let text: String
    let confidence: Float
    let box: [Double]
}

struct OCRROIResult: Codable {
    let text: String
    let lines: [OCRLine]
}

struct OCROutput: Codable {
    let image_width: Int
    let image_height: Int
    let languages: [String]
    let rois: [String: OCRROIResult]
}

func printJSON<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? encoder.encode(value), let str = String(data: data, encoding: .utf8) {
        print(str)
    }
}

func printError(_ msg: String) -> Never {
    let payload: [String: Any] = ["ok": false, "error": msg]
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted]),
       let str = String(data: data, encoding: .utf8) {
        print(str)
    } else {
        fputs("{\"ok\": false, \"error\": \"\(msg)\"}\n", stderr)
    }
    exit(1)
}

func listWindows() {
    let options: CGWindowListOption = [.optionOnScreenOnly, .excludeDesktopElements]
    guard let infoList = CGWindowListCopyWindowInfo(options, kCGNullWindowID) as? [[String: Any]] else {
        printError("Unable to query CGWindowListCopyWindowInfo")
    }

    var results: [WindowInfo] = []
    for info in infoList {
        let layer = info[kCGWindowLayer as String] as? Int ?? -1
        if layer != 0 { continue }

        guard let winID = info[kCGWindowNumber as String] as? Int,
              let boundsDict = info[kCGWindowBounds as String] as? [String: Any] else {
            continue
        }

        let x = (boundsDict["X"] as? NSNumber)?.doubleValue ?? 0
        let y = (boundsDict["Y"] as? NSNumber)?.doubleValue ?? 0
        let w = (boundsDict["Width"] as? NSNumber)?.doubleValue ?? 0
        let h = (boundsDict["Height"] as? NSNumber)?.doubleValue ?? 0
        if w < 200 || h < 150 { continue }

        let owner = info[kCGWindowOwnerName as String] as? String ?? ""
        let title = info[kCGWindowName as String] as? String ?? ""
        let ownerLower = owner.lowercased()
        let isCandidate = (ownerLower.contains("tftclient")
            || ownerLower.contains("league of legends")
            || ownerLower.contains("teamfight tactics"))
            && !ownerLower.contains("riot client")

        results.append(WindowInfo(
            id: winID,
            owner: owner,
            title: title,
            bounds: ["x": x, "y": y, "width": w, "height": h],
            is_tft_candidate: isCandidate
        ))
    }

    // Sort TFT candidates first
    results.sort { a, b in
        if a.is_tft_candidate != b.is_tft_candidate {
            return a.is_tft_candidate
        }
        return a.id < b.id
    }

    printJSON(["windows": results])
}

func captureWindow(windowID: Int, outPath: String) {
    let outURL = URL(fileURLWithPath: outPath)
    let dirURL = outURL.deletingLastPathComponent()
    try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)

    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    proc.arguments = ["-l", String(windowID), "-x", "-o", outPath]
    let errPipe = Pipe()
    proc.standardError = errPipe

    do {
        try proc.run()
        proc.waitUntilExit()
    } catch {
        printError("Failed to launch screencapture: \(error.localizedDescription)")
    }

    if proc.terminationStatus != 0 || !FileManager.default.fileExists(atPath: outPath) {
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        let errMsg = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        printError("screencapture failed (status \(proc.terminationStatus)). Please grant Screen Recording permission in System Settings -> Privacy & Security -> Screen Recording. \(errMsg)")
    }

    guard let src = CGImageSourceCreateWithURL(outURL as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        printError("Captured file is not a valid image: \(outPath)")
    }

    struct CaptureResult: Codable {
        let ok: Bool
        let path: String
        let width: Int
        let height: Int
    }
    printJSON(CaptureResult(ok: true, path: outPath, width: cgImg.width, height: cgImg.height))
}

func resolveLanguages() -> [String] {
    let probe = VNRecognizeTextRequest()
    let supported = (try? probe.supportedRecognitionLanguages()) ?? ["en-US"]
    var langs: [String] = []
    if let vi = supported.first(where: { $0.lowercased().hasPrefix("vi") }) {
        langs.append(vi)
    }
    if supported.contains("en-US") {
        langs.append("en-US")
    } else if langs.isEmpty, let first = supported.first {
        langs.append(first)
    }
    return langs
}

func runOCR(imagePath: String, roisPath: String?, onlyKeys: Set<String>?) {
    let imgURL = URL(fileURLWithPath: imagePath)
    guard let src = CGImageSourceCreateWithURL(imgURL as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        printError("Cannot load image: \(imagePath)")
    }

    let imgW = cgImg.width
    let imgH = cgImg.height

    var rois: [String: ROIDef] = ["full": ROIDef(x: 0.0, y: 0.0, w: 1.0, h: 1.0)]
    if let roisPath = roisPath {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: roisPath)),
              let parsed = try? JSONDecoder().decode([String: ROIDef].self, from: data) else {
            printError("Cannot parse ROIs JSON: \(roisPath)")
        }
        if let onlyKeys = onlyKeys, !onlyKeys.isEmpty {
            rois = parsed.filter { onlyKeys.contains($0.key) }
        } else {
            rois = parsed
        }
    }

    let langs = resolveLanguages()
    let numericROIs: Set<String> = ["stage", "gold", "level_xp", "hp_panel"]
    let entries = Array(rois)
    let lock = NSLock()
    var roiResults: [String: OCRROIResult] = [:]

    DispatchQueue.concurrentPerform(iterations: entries.count) { idx in
        let (name, roi) = entries[idx]
        let px = max(0, min(imgW - 1, Int((roi.x * Double(imgW)).rounded())))
        let py = max(0, min(imgH - 1, Int((roi.y * Double(imgH)).rounded())))
        let pw = max(1, min(imgW - px, Int((roi.w * Double(imgW)).rounded())))
        let ph = max(1, min(imgH - py, Int((roi.h * Double(imgH)).rounded())))

        let cropRect = CGRect(x: px, y: py, width: pw, height: ph)
        guard let cropped = cgImg.cropping(to: cropRect) else {
            lock.lock()
            roiResults[name] = OCRROIResult(text: "", lines: [])
            lock.unlock()
            return
        }

        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        if numericROIs.contains(name) {
            request.usesLanguageCorrection = false
            request.recognitionLanguages = ["en-US"]
        } else {
            request.usesLanguageCorrection = true
            request.recognitionLanguages = langs
        }

        let handler = VNImageRequestHandler(cgImage: cropped, options: [:])
        do {
            try handler.perform([request])
        } catch {
            fputs("OCR error on ROI \(name): \(error.localizedDescription)\n", stderr)
            lock.lock()
            roiResults[name] = OCRROIResult(text: "", lines: [])
            lock.unlock()
            return
        }

        let observations = request.results ?? []
        var lines: [OCRLine] = []
        for obs in observations {
            guard let top = obs.topCandidates(1).first else { continue }
            let bb = obs.boundingBox
            let bx = Double(bb.origin.x)
            let by = Double(1.0 - bb.origin.y - bb.size.height)
            let bw = Double(bb.size.width)
            let bh = Double(bb.size.height)
            lines.append(OCRLine(text: top.string, confidence: top.confidence, box: [bx, by, bw, bh]))
        }

        lines.sort { a, b in
            if abs(a.box[1] - b.box[1]) > 0.03 {
                return a.box[1] < b.box[1]
            }
            return a.box[0] < b.box[0]
        }

        let joined = lines.map { $0.text }.joined(separator: "\n")
        lock.lock()
        roiResults[name] = OCRROIResult(text: joined, lines: lines)
        lock.unlock()
    }

    printJSON(OCROutput(image_width: imgW, image_height: imgH, languages: langs, rois: roiResults))
}

func argValue(_ flag: String, in args: [String]) -> String? {
    guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
    return args[idx + 1]
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    printError("Usage: tft-vision <list-windows|capture|ocr> [options]")
}

switch args[1] {
case "list-windows":
    listWindows()
case "capture":
    guard let idStr = argValue("--window-id", in: args), let winID = Int(idStr),
          let outPath = argValue("--out", in: args) else {
        printError("Usage: tft-vision capture --window-id <id> --out <path>")
    }
    captureWindow(windowID: winID, outPath: outPath)
case "ocr":
    guard let imgPath = argValue("--image", in: args) else {
        printError("Usage: tft-vision ocr --image <path> [--rois <json_path>] [--only <k1,k2>]")
    }
    let roisPath = argValue("--rois", in: args)
    var onlyKeys: Set<String>? = nil
    if let onlyStr = argValue("--only", in: args) {
        onlyKeys = Set(onlyStr.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) })
    }
    runOCR(imagePath: imgPath, roisPath: roisPath, onlyKeys: onlyKeys)
default:
    printError("Unknown subcommand: \(args[1])")
}
