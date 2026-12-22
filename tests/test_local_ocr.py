import unittest
from coach.local_ocr import project

class TestLocalOCR(unittest.TestCase):
    def test_roi_coordinates(self):
        patch={"hp_panel":dict(x=.89,y=.18,w=.1,h=.58)}
        boxes=[([[930,290],[950,290],[950,310],[930,310]],"63",.98),
               ([[20,290],[50,290],[50,310],[20,310]],"75",.98)]
        r=project(boxes,1000,1000,patch)["rois"]["hp_panel"]
        self.assertEqual(r["text"],"63")
        b=r["lines"][0]["box"]
        self.assertAlmostEqual(b[0]+b[2]/2,.5)
        self.assertEqual(project([],1000,1000,patch)["rois"]["hp_panel"]["text"],"")

    def test_hp_frame(self):
        from coach.local_ocr import hp_box
        from PIL import Image
        import numpy as np
        from pathlib import Path
        root=Path(".runtime/watch1797920088")
        if not (root/"1797921640.png").exists():
            self.skipTest("no replay")
        with Image.open(root/"1797921640.png") as im:
            self.assertAlmostEqual(hp_box(np.asarray(im))[1]+10,328,delta=2)
        with Image.open(root/"1797921540.png") as im:
            self.assertIsNone(hp_box(np.asarray(im)))

    def test_rapid_replay(self):
        from pathlib import Path
        from coach.local_ocr import read
        from coach.parser import parse_ocr_to_state
        from coach.server import ALL_ROIS_ONLY
        for frame,expected in [("1797924752/1797924920",("1-3",100,2)),
                               ("1797920088/1797921640",("5-2",7,20))]:
            path=Path(".runtime/watch"+frame+".png")
            if not path.exists() or not Path(".runtime/ocr-lib").exists():
                self.skipTest("Local replay and optional OCR required")
            s=parse_ocr_to_state(read(path,ALL_ROIS_ONLY+",full"))
            self.assertTrue(s.hp_fresh and s.gold_fresh)
            self.assertEqual((s.stage,s.hp,s.gold),expected)

    def test_cached_ocr_reuses_only_pixel_identical_crops(self):
        import numpy as np
        from coach.local_ocr import recognize_crops
        calls=[]
        def recognize(images):
            calls.append(len(images))
            return [(str(im[0,0]),.98) for im in images],.1
        cache={}
        a=np.array([[1,2]],dtype=np.uint8)
        b=np.array([[5,6]],dtype=np.uint8)
        first=recognize_crops(recognize,[a,b],cache)
        self.assertEqual(recognize_crops(recognize,[b,a],cache),first[::-1])
        b[0,0]=7
        self.assertEqual(recognize_crops(recognize,[a,b],cache)[1][0],"7")
        self.assertEqual(calls,[2,1])
        self.assertEqual(len(cache),2)
