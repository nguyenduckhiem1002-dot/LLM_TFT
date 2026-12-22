"""Optional in-process OCR for hosts where Vision times out."""
from functools import lru_cache
from pathlib import Path
import sys
from threading import Lock

from PIL import Image
from coach.config import load_rois

_lock = Lock()
_previous = {}


def recognize_crops(recognize, crops, cache):
    # Detection still runs on every frame. Only reuse identical text pixels.
    keys = [(crop.shape,crop.dtype.str,crop.tobytes()) for crop in crops]
    missing = [crop for crop,key in zip(crops,keys) if key not in cache]
    fresh = iter(recognize(missing)[0]) if missing else iter(())
    results = [cache[key] if key in cache else next(fresh) for key in keys]
    cache.clear()
    cache.update(zip(keys,results))
    return results


def frame_lines(ocr, path, size):
    if size != (1280,752):
        return ocr(str(path))[0]
    image = ocr.load_img(str(path))
    boxes,_ = ocr.auto_text_det(image)
    if boxes is None:
        _previous.clear()
        return []
    crops = ocr.get_crop_img_list(image,boxes)
    rec = recognize_crops(ocr.text_rec,crops,_previous)
    return ocr.get_final_res(boxes,None,rec,0,0,0)[0]


@lru_cache(maxsize=1)
def engine():
    sys.path.append(str(Path(__file__).resolve().parents[1]/".runtime"/"ocr-lib"))
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1, use_cls=False)


def project(boxes, w, h, regions):
    out = {k:{"lines":[]} for k in regions}
    for points,text,score in boxes or []:
        xs,ys = zip(*points)
        x,y = min(xs)/w,min(ys)/h
        bw,bh = max(xs)/w-x,max(ys)/h-y
        for k,r in regions.items():
            a,b = (x-r["x"])/r["w"],(y-r["y"])/r["h"]
            c,d = bw/r["w"],bh/r["h"]
            if 0 <= a+c/2 < 1 and 0 <= b+d/2 < 1:
                out[k]["lines"].append(dict(text=text,confidence=float(score),box=[a,b,c,d]))
    for region in out.values():
        region["text"] = "\n".join(line["text"] for line in region["lines"])
    return dict(image_width=w,image_height=h,rois=out,languages=["vi","en"])


def read(path, only):
    rois = load_rois()
    with _lock:
        with Image.open(path) as im:
            w,h = im.size
        # RapidOCR pads short words to a minimum width. Keep the original
        # padding for the separate digit reads, especially single-digit HP.
        ocr = engine()
        original = ocr.text_rec.rec_image_shape
        try:
            ocr.text_rec.rec_image_shape = [3,48,128]
            boxes = frame_lines(ocr,path,(w,h))
        finally:
            ocr.text_rec.rec_image_shape = original
        result = project(boxes,w,h,{k:rois[k] for k in only.split(",") if k in rois})
        regions = result["rois"]
        if (w,h)==(1280,752) and "hp_panel" in regions:
            import numpy as np
            from coach.parser import _parse_hp
            with Image.open(path) as im:
                rgb=im.convert("RGB")
            hp=regions["hp_panel"]
            targets = {}
            if _parse_hp(hp["text"],hp["lines"]) is None:
                rect=hp_box(np.asarray(rgb))
                if rect:
                    targets["hp_panel"]=rect
            if "gold" in regions and not regions["gold"]["text"].isdigit() and regions.get("level_xp",{}).get("text"):
                targets["gold"]=(635,620,666,645)
            for name,rect in targets.items():
                crop=rgb.crop(rect)
                rec,_=engine()(crop.resize((crop.width*3,crop.height*3)),use_det=False)
                if rec and rec[0][0].isdigit() and rec[0][1]>.88:
                    regions[name]=dict(text=rec[0][0],lines=[],source="digits")
        return result


def hp_box(rgb):
    import numpy as np
    if rgb.shape[:2] != (752,1280):
        return None
    stripe=rgb[:,1198:1217,:3].astype(int)
    gold=(np.abs(stripe-[141,110,52]).max(axis=2)<24).sum(axis=1)>=14
    ys=[y for y in range(135,573) if gold[y] and gold[y+23]
        and (stripe[y+3:y+21,:,0]<55).mean()>.55]
    if len(ys)==1:
        return 1193,ys[0]+4,1217,ys[0]+20
