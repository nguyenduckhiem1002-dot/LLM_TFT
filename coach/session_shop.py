from pathlib import Path
import os,time,requests,json
from PIL import Image
base='http://127.0.0.1:8765/api/'
client=requests.Session()
root=Path('.runtime')
import sys
start=int(sys.argv[1])
out=root/f'shop-watch-{start}'
out.mkdir(exist_ok=True)
last=None
log=None
end=int(sys.argv[2])
stop=root/f'session-{int(sys.argv[3])}'/'STOP' if len(sys.argv)>3 else None
next_check=0
while time.time()<end and not (stop and stop.exists()):
 time.sleep(.32)
 try:
  a=client.get(base+'autoplay',timeout=4).json()
  if not a['enabled']:break
  if time.monotonic()>=next_check:
   if json.loads((root/'rounds.json').read_text())[-1]['start']!=start:break
   next_check=time.monotonic()+5
  if a['log']==log:continue
  # The scanner replaces the PNG atomically. Keep the same file open for
  # the timestamp and crop, and decode only images referenced by actions.
  with (root/'latest_capture.png').open('rb') as source:
   stamp=os.fstat(source.fileno()).st_mtime_ns
   if stamp!=last:
    with Image.open(source) as pic:
     w,h=pic.size
     pic.crop((int(w*.245),int(h*.813),int(w*.78),h)).convert("RGB").save(out/f'{stamp}.jpg',quality=87)
    last=stamp
  d=client.get(base+'state',timeout=4).json()
  s=d['state']
  log=a['log']
  top=(d['top_comps'] or [{}])[0]
  record=dict(t=time.time(),frame=stamp,log=log[:3],state={k:s.get(k) for k in ('stage','level','gold','hp','gold_fresh','hp_fresh')},team=top.get('name'),carry=top.get('carry'),units=top.get('units'),owned=d['tracker']['owned'],shop=d['shop_marks'])
  with (out/'actions.jsonl').open('a') as f:print(json.dumps(record,ensure_ascii=False),file=f)
 except Exception as e:
  print(type(e).__name__,str(e)[:80],flush=True)
  time.sleep(1)
