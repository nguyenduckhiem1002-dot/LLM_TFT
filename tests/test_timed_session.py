import unittest
from coach.timed_session import button, phase

def line(text,x,y):
    return dict(text=text,box=[x-.02,y-.01,.04,.02])

class SessionTests(unittest.TestCase):
    def test_ranked_result_continue(self):
        for label in ('Bạn đã được thăng hạng!', 'Hoàn thành phân hạng!'):
            title = line(label,.5,.095)
            next_button = line('Tiếp tục',.5,.946)
            self.assertEqual(button([title,next_button],ranked=True)[0],'continue')
            self.assertIsNone(button([title,next_button]))
            self.assertIsNone(button([next_button],ranked=True))
            self.assertIsNone(button([title,line('Tiếp tục',.8,.94)],ranked=True))

    def test_timing(self):
        self.assertEqual(phase(0,3000),'play')
        self.assertEqual(phase(600,3000),'drain')
        self.assertEqual(phase(3000,3000),'stop')

    def test_regular_only(self):
        for title in ('<DAUTHUONG','ĐẤU THƯỜNG'):
            for label,action in [('BẮT ĐẦU','start'),('BATDAU','start'),('Chơi lại','again')]:
                self.assertEqual(button([line(title,.1,.07),line(label,.88,.91)])[0],action)
        for title in ('XẾP HẠNG','','TFT'):
            self.assertIsNone(button([line(title,.1,.07),line('BAT DAU',.88,.91)]))

    def test_only_ready_dialog_and_exact_exit(self):
        title=line('Đấu thường',.12,.07)
        self.assertEqual(button([title,line('CHẤP NHẬN!',.5,.68)])[0],'accept')
        self.assertIsNone(button([title,line('CHẤP NHẬN!',.3,.9)]))
        self.assertIsNone(button([line('THOÁT NGAY',.5,.46)]))
        self.assertEqual(button([line('HẠNG 8',.5,.32),line('THOÁT NGAY',.5,.46)])[0],'exit')
        self.assertIsNone(button([title,line('Đồng ý',.5,.68)]))

    def test_single_match_restart_and_deadline(self):
        from coach import timed_session as session
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        clock=[100]
        calls=[]
        enabled=[False]
        def api(endpoint,body=None):
            if body is not None:
                calls.append((endpoint,body))
                if 'enabled' in body:
                    enabled[0]=body['enabled']
            return dict(enabled=enabled[0],last_action='Kết thúc ván thử, hạng 8')
        def sleep(seconds):
            clock[0]+=seconds
            if enabled[0] or clock[0]>130:
                clock[0]=5000
        def screen(folder):
            action=next(buttons,None)
            if action=="accept" and clock[0]<105: clock[0]+=8
            return 73,(action,.5,.68) if action else None,bool(action)
        buttons=iter(['exit','again','start','accept','accept','start'])
        with TemporaryDirectory() as directory:
            root=Path(directory)
            data=[dict(start=99,rounds=[dict(stage='4-2')],placement=8)]
            (root/'rounds.json').write_text(json.dumps(data))
            with patch.object(session,'RUNTIME',root),patch.object(session,'screen',screen),patch.object(session,'api',api),patch.object(session,'native',return_value={'ok':True}) as native,patch.object(session.subprocess,'Popen'),patch.object(session.time,'time',side_effect=lambda:clock[0]),patch.object(session.time,'sleep',side_effect=sleep):
                with patch.object(session,'memory_sample',return_value={'blocked':False}):
                    session.run(5000,99)
            self.assertEqual(native.call_count,4)
            self.assertEqual(calls,[('new-game',{}),('autoplay',{'enabled':True}),('autoplay',{'enabled':False})])
            self.assertEqual(json.loads((root/'session-99/99.json').read_text()),dict(data[0],queue='normal'))
            self.assertEqual(json.loads((root/'session-99/status.json').read_text())['mode'],'stopped')

    def test_ranked_requires_explicit_queue_and_heading(self):
        start=line('BẮT ĐẦU',.88,.91)
        title=line('XẾP HẠNG',.10,.07)
        ready=line('CHẤP NHẬN!',.5,.68)
        self.assertEqual(button([title,start],ranked=True)[0],'start')
        self.assertEqual(button([title,ready],ranked=True)[0],'accept')
        for wrong in (line('ĐẤU THƯỜNG',.1,.07),line('XẾP HẠNG',.5,.6),line('BẢNG XẾP HẠNG',.1,.07)):
            self.assertIsNone(button([wrong,start],ranked=True))
        self.assertIsNone(button([title,line('ĐẤU THƯỜNG',.1,.07),start],ranked=True))
        self.assertIsNone(button([title,ready]))

    def test_ranked_cap_archives_before_requeue(self):
        from coach import timed_session as session
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'rounds.json').write_text(json.dumps([dict(start=101,rounds=[dict(stage='5-2')],placement=3)]))
            with patch.object(session,'RUNTIME',root),patch.object(session,'screen') as observe,patch.object(session,'api',return_value=dict(enabled=False,last_action='Kết thúc ván thử, hạng 3')),patch.object(session.subprocess,'Popen'),patch.object(session.time,'time',return_value=1000):
                session.run(5000,99,ranked=True,games_limit=1)
            observe.assert_not_called()
            self.assertEqual(json.loads((root/'session-99/101.json').read_text())['queue'],'ranked')
            self.assertEqual(json.loads((root/'session-99/status.json').read_text())['mode'],'complete')
