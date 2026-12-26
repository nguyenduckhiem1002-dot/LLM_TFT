import json,time,subprocess,tempfile,re,sys
from pathlib import Path
from coach.field_sample import evidence
from coach.round_learning import atomic
root=Path('.runtime')
start=int(sys.argv[1])
directory=root/f'shop-watch-{start}'
directory.mkdir(exist_ok=True)
(directory/'actions.jsonl').touch(exist_ok=True)
teams={c['name']:c for c in json.load(open('data/meta_comps.json'))}
names=set(json.load(open('data/champion_costs.json')))|{n for c in teams.values() for n in c['units']}
def game():
 archive=root/f'session-{int(sys.argv[3])}'/f'{start}.json'
 if archive.exists():return json.load(open(archive))
 return next(g for g in json.load(open(root/'rounds.json')) if g['start']==start)
def rolls():
 for line in (directory/'actions.jsonl').read_text().splitlines():
  try:x=json.loads(line)
  except ValueError:continue
  if not x['log'] or not x['log'][0].startswith('Roll (') or x['t']<start:continue
  st=x['state']
  if not re.fullmatch('[1-8]-[1-7]',st['stage']):continue
  shops=[]
  for m in x['shop']:
   n=m['name']
   if n in names:
    shops.append([n,m['cost'],x['owned'].get(n,0),m['mark'] if m['mark'] in ('buy','flex','skip','pair') else '?'])
  yield st['stage'],dict(gold=st['gold'],fresh=st['gold_fresh'],shop=shops),x['frame']
def pack(r):
 f=r.get('confirmed_field') or r.get('field')
 m=evidence(f) if f else {}
 team=teams.get(m.get('team'),{})
 return dict(stage=r['stage'],hp=r['hp'],team=team.get('name'),carry=team.get('carry'),locked=m.get('locked'),observed=m.get('observed'),unknown=m.get('unidentified'),bench=m.get('bench'),loose=m.get('loose'),inferred=m.get('inferred_gear'),rolls=[v for s,v,_ in rolls() if s==r['stage']],roll_count=sum(a.startswith('Roll (') for a in r['actions']),equip_attempts=sum(a.startswith('Thử lắp') for a in r['actions']))
prompt='''Bạn giám sát TFT. Kiểm tra 3 lỗi theo vòng. roll bỏ qua tướng đủ tiền, nhất là lên sao hoặc carry, đồ thừa khả dụng, carry ở dự bị. shop mỗi ô gồm tên, giá, số bản theo tracker có thể sai, khuyến nghị. Ảnh cửa hàng và log roll có thể lệch, gold chỉ tin khi fresh. observed chỉ là tên ổn định, unknown là số ô chưa rõ. bench là dự bị, loose đồ kho, inferred đồ suy luận. locked=false chỉ là đội hình tham khảo. Không coi thiếu dữ liệu là hết đồ hay thiếu tướng. Trả JSON duy nhất {"roll":"...","items":"...","carry":"..."} mỗi mục tối đa 40 từ tiếng Việt, nêu vòng, bằng chứng và điểm chưa chắc. Không có bằng chứng thì nói rõ.\n'''
def review(rows):
 with tempfile.TemporaryDirectory() as tmp:
  result=subprocess.run([str(Path.home()/'.local/bin/claude-ds'),'-p','--bare','--tools','','--strict-mcp-config','--no-session-persistence','--permission-mode','dontAsk'],cwd=tmp,input=prompt+json.dumps(rows,separators=(',',':')),text=True,capture_output=True,check=True,timeout=360)
 data=json.loads(re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',result.stdout.strip()))
 assert all(isinstance(data[k],str) for k in ('roll','items','carry'))
 return data
if __name__=='__main__':
 if 'status' in sys.argv:
  g=game()
  for r in g['rounds']:
   v=pack(r)
   if v['roll_count'] or v['equip_attempts'] or v['carry'] in (v['bench'] or {}).values():print(v['stage'],v['roll_count'],len(v['rolls']),v['equip_attempts'],v['carry'],v['observed'],v['bench'],v['loose'])
  sys.exit()
 for _ in range(500):
  if time.time()>=int(sys.argv[2]):break
  g=game()
  stages=g['rounds'] if g.get('placement') else g['rounds'][:-1]
  rows=[pack(r) for r in stages if not (directory/(r['stage']+'.checked')).exists()]
  if rows and (len(rows)>=5 or g.get('placement')):
   rows=rows[:5]
   try:
    response=review(rows)
    atomic(directory/(rows[-1]['stage']+'.review.json'),dict(rows=rows,review=response))
    for r in rows:(directory/(r['stage']+'.checked')).touch()
    print(rows[-1]['stage'],response,flush=True)
   except Exception as err:
    print(type(err).__name__,flush=True)
    time.sleep(60)
  elif g.get('placement'):break
  time.sleep(6)
