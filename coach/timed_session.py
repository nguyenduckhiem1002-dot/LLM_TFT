"""Bound a run of TFT games in a selected queue. The Coach must use TFT_SINGLE_GAME=1."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import requests

from coach.refocus import Refocus
from coach.memory_guard import memory_sample
from coach.round_learning import atomic
from coach.vi_en_map import strip_accents

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'.runtime'
API='http://127.0.0.1:8765/api/'


def phase(now,end):
    return 'stop' if now>=end else 'drain' if now>=end-2400 else 'play'


def button(lines, *, ranked=False):
    tokens=[]
    for line in lines:
        box=line.get('box',[])
        if len(box)!=4:
            continue
        word=re.sub('[^a-z0-9]','',strip_accents(str(line.get('text',''))))
        tokens.append((word,box[0]+box[2]/2,box[1]+box[3]/2))
    normal=any(t in ('dauthuong','kdauthuong') and x<.23 and y<.12 for t,x,y in tokens)
    ranked_title=any(t in ('xephang','kxephang') and x<.23 and y<.12 for t,x,y in tokens)
    rank_notice=ranked and not normal and any(
        t in ('bandaduocthanghang','hoanthanhphanhang') and .35<x<.65 and .06<y<.13
        for t,x,y in tokens)
    result=any(re.fullmatch('hang[1-8]|bandabiha|chienthang',t) and .3<x<.7 and .15<y<.45 for t,x,y in tokens)
    for t,x,y in tokens:
        if rank_notice and t=='tieptuc' and .44<x<.56 and .91<y<.98:
            return 'continue',x,y
        if result and t=='thoatngay' and .4<x<.6 and .4<y<.52:
            return 'exit',x,y
    if normal == ranked_title or ranked_title != ranked:
        return None
    for t,x,y in tokens:
        if t=='chapnhan' and .44<x<.56 and .63<y<.74:
            return 'accept',x,y
        if t in ('choilai','batdau') and .78<x<.97 and .85<y<.965:
            return ('again' if t=='choilai' else 'start'),x,y
    return None


def api(endpoint,body=None):
    r=requests.get(API+endpoint,timeout=6) if body is None else requests.post(API+endpoint,json=body,timeout=6)
    r.raise_for_status()
    return r.json()


def native(binary,*args):
    return json.loads(subprocess.check_output([str(ROOT/'bin'/binary),*map(str,args)],timeout=6))


def screen(folder, *, ranked=False):
    from coach.local_ocr import read
    candidates=[w['id'] for w in native('tft-vision','list-windows')['windows']
                if w.get('owner')=='TFTClient-Mac-Shipping' and w.get('is_tft_candidate')]
    if len(candidates)!=1:
        raise RuntimeError('TFT window unavailable')
    wid=candidates[0]
    path=folder/'lobby.png'
    result=native('tft-vision','capture','--window-id',wid,'--out',path)
    if (result.get('width'),result.get('height'))!=(1280,752):
        raise RuntimeError('Unexpected TFT size')
    lines=read(str(path),'full')['rois']['full']['lines']
    still_lobby=any(re.search('dauthuong|xephang',re.sub('[^a-z]','',strip_accents(l['text']))) for l in lines)
    return wid,button(lines,ranked=ranked),still_lobby


def run(end,first,*,ranked=False,games_limit=None):
    folder=RUNTIME/f'session-{first}'
    folder.mkdir(exist_ok=True)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _loop(end,first,folder,ranked,games_limit)


def _loop(end,first,folder,ranked,games_limit):
    queue='ranked' if ranked else 'normal'
    def observe():
        return screen(folder,ranked=True) if ranked else screen(folder)
    status=folder/'status.json'
    prev=json.loads(status.read_text()) if status.exists() else {}
    if prev.get('mode') in ('stopped','manual') or time.time()>=end:
        return
    if prev.get('queue','normal')!=queue and prev:
        raise ValueError("Use a separate session per queue")
    accepted=prev.get('accepted',0)
    # Optional fresh client per match for runs showing persistent memory growth.
    fresh_client=os.getenv("TFT_FRESH_CLIENT_PER_GAME")=="1"
    client_pid=None
    finished_client=None
    last_click={}
    focus=Refocus()
    children={}
    existing={}
    if prev.get('mode')=='playing':
        for cmd in subprocess.check_output(['ps','-axo','pid=,command='],text=True).splitlines():
            for kind in ('shop','checks'):
                if cmd.endswith(f" -m coach.session_{kind} {prev['game']} {end} {first}"):
                    existing[f"{kind}-{prev['game']}"]=int(cmd.split()[0])
    def save(mode,**extra):
        atomic(status,dict(queue=queue,games_limit=games_limit,pid=os.getpid(),mode=mode,updated=int(time.time()),end=end,
                           queue_until=end-2400,accepted=accepted,**extra))
    def spawn(script,key,*args):
        if key in existing:
            try:
                os.kill(existing[key],0)
                return
            except ProcessLookupError:
                del existing[key]
        if key in children and children[key].poll() is None:
            return
        with (folder/(key+'.log')).open('a') as output:
            children[key]=subprocess.Popen([sys.executable,'-u','-m',script,*map(str,args),str(first)],
                  cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONPATH=str(ROOT)))
    wake=subprocess.Popen(['/usr/bin/caffeinate','-di','-t',str(max(1,int(end-time.time()))),'-w',str(os.getpid())])
    print('Start',first,end,flush=True)
    while time.time()<end:
        try:
            if (folder/'STOP').exists():
                break
            now=time.time()
            state=api('autoplay')
            games=json.loads((RUNTIME/'rounds.json').read_text())
            game=games[-1]
            start=game['start']
            stage=game['rounds'][-1]['stage']
            done=game.get('placement')
            if start>=first and done and not (folder/f'{start}.json').exists():
                atomic(folder/f'{start}.json',dict(game,queue=queue))
                if fresh_client:
                    finished_client=client_pid
                print('Archived',start,done,flush=True)
            if state['enabled']:
                if start>first and not done:
                    spawn('coach.session_shop',f'shop-{start}',start,end)
                    spawn('coach.session_checks',f'checks-{start}',start,end)
                save('playing',game=start,stage=stage)
                time.sleep(3)
                continue
            if state['last_action'].startswith('TẮT'):
                save('manual')
                return
            # A verified fresh lobby may follow an interrupted previous session.
            if not done and not (start < first and os.getenv("TFT_FRESH_LOBBY") == "1"):
                save('paused',game=start,stage=stage)
                time.sleep(4)
                continue
            if games_limit and len(list(folder.glob('[0-9]*.json'))) >= games_limit:
                save('complete',game=start)
                return
            if phase(now,end)!='play' and not accepted:
                save('draining',game=start)
                time.sleep(5)
                continue
            wid,btn,still_lobby=observe()
            now=time.time()
            action=btn[0] if btn else None
            save('lobby',game=start,button=action)
            if accepted and not btn and not still_lobby and now-accepted>5 and time.time()<end:
                api('new-game',{})
                api('autoplay',{'enabled':True})
                accepted=0
                save('loading')
                time.sleep(3)
                continue
            if accepted and now-accepted>60 and still_lobby:
                accepted=0
            # TFT can flash the Start button for a frame after a successful ready check.
            if accepted and action in ('start','again') and now-accepted<20:
                time.sleep(.7)
                continue
            if btn and phase(now,end)=='play':
                if action in ('again','start'):
                    sample=memory_sample()
                    client_pid=sample.get('pid')
                    if finished_client and client_pid==finished_client:
                        sample=dict(sample,blocked=True,reason='fresh_client_per_game')
                    atomic(folder/'memory.json',dict(sample,updated=int(time.time())))
                    if sample['blocked']:
                        save('memory_pause',game=start,memory=sample)
                        time.sleep(15)
                        continue
                    if (folder/'STOP').exists() or time.time()-now>1:
                        continue
                if action=='accept':
                    time.sleep(.85)
                    wid2,btn,_=observe()
                    if wid!=wid2 or not btn or btn[0]!=action:
                        continue
                if now-last_click.get(action,0)>(2 if action=='accept' else 5) and time.time()<end-2400:
                    last_click[action]=now
                    ok=native('tft-input','click','--window-id',wid,'--nx',btn[1],'--ny',btn[2]).get('ok')
                    print(int(now),action,ok,flush=True)
                    if ok:
                        accepted=now if action=='accept' else 0
                    else:
                        focus.attempt(wid)
            time.sleep(.7)
        except Exception as exc:
            save('retry',error=type(exc).__name__)
            print(int(time.time()),type(exc).__name__,flush=True)
            time.sleep(4)
    save('stopping')
    for _ in range(5):
        try:
            if api('autoplay')['enabled']:
                api('autoplay',{'enabled':False})
            save('stopped')
            return
        except requests.RequestException:
            time.sleep(2)
    save('stop_error')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('end',type=int)
    parser.add_argument('first',type=int)
    parser.add_argument('--ranked',action='store_true')
    parser.add_argument('--games',type=int)
    opt=parser.parse_args()
    if opt.games is not None and opt.games<1:
        parser.error('--games must be positive')
    run(opt.end,opt.first,ranked=opt.ranked,games_limit=opt.games)
