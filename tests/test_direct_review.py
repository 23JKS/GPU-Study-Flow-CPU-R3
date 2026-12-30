"""Local mock tests. All questions and excerpts here are synthetic."""
import unittest
from unittest.mock import patch

import start
import cpu_engine as cpu
import direct_review
import flow
import local_runtime as rt
import nanbeige_agent


class DirectReview(unittest.TestCase):
    question = "【单选】一项任务先读 8 次再写 7 次，共访问几次？\nA. 12\nB. 15\nC. 17"
    concept = "【单选】设备 XY 的绿色指示灯代表什么？\nA. 暂停\nB. 运行中\nC. 关机"
    sources = [dict(id='manual',title='设备手册',body='绿灯表示设备正在运行。')]

    def setUp(self):
        start.install()
        self.initial = cpu.ACTIVE
        self.addCleanup(cpu.install, self.initial)

    def exercise(self, tag, question, replies, sources=(), tools=('calc',)):
        with patch.object(cpu,'available',return_value=True):
            cpu.install(tag)
        self.events = []
        self.job = rt.Job(self.events.append)
        self.turns = []

        def fake(job, messages, *args):
            answer = replies[len(self.turns)]
            self.turns.append(messages)
            text, status = answer if isinstance(answer,tuple) else (answer,'done')
            job.used_local_model = True
            if not hasattr(job,'cpu_calls'):
                job.cpu_calls = []
            job.cpu_calls.append(dict(role='answer',status=status,text=text))
            job.answer_messages = messages
            return text,status

        with patch.object(cpu,'generate',fake), \
             patch.object(nanbeige_agent,'lookup',return_value=[]), \
             patch('tool_planner.shortlist',return_value=list(tools)), \
             patch.object(direct_review.evidence_r2,'retrieve',return_value=sources)as lookup:
            result = flow.answer(dict(q=question,provider='nanbeige',backend=tag,
                                 mode='model',verifyNumerical=False),self.job)
            self.searched = lookup.called
        self.roles = [r['role']for r in self.job.cpu_calls]
        self.assertEqual(self.roles[:2], ['answer','independent_review'])
        self.assertEqual([v['role']for v in self.turns[1]],['system','user'])
        self.assertNotIn('SECRET_FIRST_ONLY',str(self.turns[1]))
        self.assertEqual([e['step']for e in self.events if e['event']=='stage'],list(range(1,9)))
        return result

    def test_agreement_needs_two_reads_only(self):
        for tag in ('v4','qwen'):
            with self.subTest(tag=tag):
                r=self.exercise(tag,self.concept,['B','解析：绿灯表示设备运行。\n答案：B'])
                self.assertEqual(r['decision']['method'],'agree')
                self.assertFalse(self.searched)
                self.assertEqual(len(self.turns),2)
                self.assertEqual(r['pick'],'B')
                self.assertIn('运行',r['proof'])

    def test_review_cannot_see_first_answer_and_calc_cannot_see_options(self):
        r=self.exercise('qwen',self.question,['SECRET_FIRST_ONLY\n最终答案 A','解析：合计十五次。\n答案：B',
                        'A 自定义计算(算式=8+7)','B'])
        self.assertEqual(self.roles,['answer','independent_review','tool_plan','verification'])
        self.assertNotIn('A. 12',str(self.turns[2]))
        self.assertFalse(self.searched)
        self.assertEqual((r['decision']['first'],r['decision']['second'],r['pick']),('A','B','B'))
        self.assertTrue(r['decision']['changed'])
        self.assertEqual(r['decision']['method'],'calculator')
        self.assertIn('8+7',r['proof'])

    def test_kb_can_uphold_or_change(self):
        for pick in ('A','B'):
            r=self.exercise('v4',self.concept,['A','解析：灯亮表示运行。\n答案：B',
                    '1 '+pick+' 资料中给出了相应的条件。'],self.sources)
            self.assertEqual(r['decision']['citation'],'manual')
            self.assertTrue(self.searched)
            self.assertIn(self.sources[0]['body'],str(self.turns[2]))
            self.assertEqual(r['pick'],pick)
            self.assertEqual(r['decision']['changed'],pick=='B')
            self.assertEqual(self.roles[-1],'arbitration')

    def test_empty_or_uncertain_evidence_keeps_first(self):
        for sources,reply in [([],[]),(self.sources,['?']),(self.sources,['2 B 不存在的出处'])]:
            r=self.exercise('qwen',self.concept,['A','解析：绿灯表示运行。\n答案：B']+reply,sources)
            self.assertTrue(self.searched)
            self.assertEqual(r['pick'],'A')
            self.assertTrue(r['decision']['uncertain'])
            self.assertIn('保留首答',r['proof'])

    def test_failed_equation_falls_back_to_kb(self):
        r=self.exercise('v4',self.question,['A','解析：合计十五次。\n答案：B',
                'A 自定义计算(算式=8/0)','1 B 总次数为读写次数相加。'],
                [dict(id='mem',title='读写',body='读写次数求和。')])
        self.assertEqual(self.roles,['answer','independent_review','tool_plan','arbitration'])
        self.assertEqual(r['decision']['method'],'knowledge')
        self.assertEqual(r['pick'],'B')

    def test_multiple_is_set_and_dispute_stays_a_set(self):
        q="【不定项】哪些是颜色？\nA. 蓝\nB. 绿\nC. 直线"
        r=self.exercise('qwen',q,['SECRET_FIRST_ONLY\n最终答案 AB','解析：前两项均为颜色。\n答案：BA'])
        self.assertEqual(r['decision']['method'],'agree')
        self.assertEqual(r['pick'],'AB')
        r=self.exercise('v4',q,['A','解析：前两项均为颜色。\n答案：AB','1 AB 蓝和绿都是颜色。'],
                        [dict(id='abc',title='色彩',body='蓝和绿都是颜色。')])
        self.assertEqual(r['decision']['method'],'knowledge')
        self.assertEqual(r['pick'],'AB')

    def test_limit_does_not_feed_truncated_draft_to_reviewer(self):
        r=self.exercise('qwen',self.question,[('SECRET_FIRST_ONLY','limit'),'解析：求和得十五。\n答案：B'])
        self.assertEqual(len(self.turns),2)
        self.assertEqual(r['decision']['method'],'single')
        self.assertEqual(r['pick'],'B')
        self.assertTrue(r['decision']['uncertain'])

if __name__=='__main__':
    unittest.main()
