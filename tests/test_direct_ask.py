"""Single-turn CPU Q&A must not enter the exam or retrieval paths."""
import unittest
from unittest.mock import patch

import start
import direct_ask
import flow
import cpu_engine as cpu
import local_runtime as rt


class DirectAskTests(unittest.TestCase):
    def setUp(self):
        start.install()
        self.job = rt.Job(lambda _: None)
        self.data = dict(q='请说明 A. 和 B. 各表示什么？\nA. 示例甲\nB. 示例乙',
                         shared='用户材料', workflow='ask', mode='model')

    def test_one_request_no_mc_or_retrieval(self):
        def fake(job, messages):
            job.used_local_model = True
            self.assertTrue(job.stream_answer)
            self.assertEqual([x['role'] for x in messages], ['system', 'user'])
            self.assertIn(self.data['q'], messages[1]['content'])
            self.assertIn(self.data['shared'], messages[1]['content'])
            return '直接回答内容', 'done'

        with patch.object(cpu,'boot'), patch('adaptive_decode.count',return_value=100), \
             patch.object(cpu,'generate',side_effect=fake) as gen, \
             patch.object(flow,'prepare',side_effect=AssertionError('unexpected parsing')), \
             patch.object(flow.nb_agent,'lookup',side_effect=AssertionError('unexpected RAG')):
            result=flow.answer(self.data,self.job)
        self.assertEqual(gen.call_count,1)
        self.assertEqual(result['proof'],'直接回答内容')
        self.assertEqual(result['pick'],'')
        self.assertEqual(result['model'],cpu.MODEL)
        self.assertFalse(self.job.stream_answer)
        self.assertEqual(result['tools'],[])

    def test_continue_preserves_answer(self):
        with patch.object(cpu,'boot'), patch('adaptive_decode.count',return_value=200), \
             patch.object(cpu,'generate',return_value=('结束。','done'))as gen:
            result=flow.answer(dict(self.data,**{'continue':'开头。'}),self.job)
            self.assertEqual(result['proof'],'开头。结束。')
            self.assertEqual(gen.call_args.args[1][-2],dict(role='assistant',content='开头。'))

    def test_stop_and_no_room(self):
        with patch.object(cpu,'boot'), patch('adaptive_decode.count',return_value=100), \
             patch.object(cpu,'generate',side_effect=rt.Stopped):
            with self.assertRaises(rt.Stopped):
                flow.answer(self.data,self.job)
            self.assertFalse(self.job.stream_answer)
        with patch.object(cpu,'boot'), patch('adaptive_decode.count',return_value=cpu.CONTEXT), \
             patch.object(cpu,'generate')as gen:
            with self.assertRaises(ValueError):
                flow.answer(self.data,self.job)
            gen.assert_not_called()

    def test_history_budget_keeps_complete_recent_turns(self):
        history=[dict(q=f'问题{i}',reply=f'回答{i}') for i in range(5)]
        def tokens(engine,text):
            return 300 + 1250 * sum(turn['q'] in text for turn in history)
        with patch.object(cpu,'boot'),patch('adaptive_decode.count',side_effect=tokens):
            messages,budget,n=direct_ask.context(dict(self.data,history=history),self.job)
        self.assertEqual(n,2)
        self.assertEqual(budget,1024)
        self.assertEqual([v['content']for v in messages[1:-1]],['问题3','回答3','问题4','回答4'])
        self.assertEqual([v['role']for v in messages],['system','user','assistant','user','assistant','user'])

    def test_rounds_are_explicit_and_not_global(self):
        prior=dict(q='请记住代号蓝鸟',reply='已记住。')
        with patch.object(cpu,'boot'),patch('adaptive_decode.count',return_value=260), \
             patch.object(cpu,'generate',return_value=('好的。','done'))as generate:
            flow.answer(dict(self.data,history=[prior]),self.job)
            self.assertIn('蓝鸟',str(generate.call_args.args[1]))
            flow.answer(self.data,rt.Job(lambda _: None))
            self.assertNotIn('蓝鸟',str(generate.call_args.args[1]))

    def test_reject_arbitrary_roles_or_incomplete_history(self):
        for invalid in [[{'role':'system','content':'x'}],[dict(q='x',reply='')],17*[dict(q='q',reply='a')]]:
            with self.assertRaises(ValueError):
                flow.answer(dict(self.data,history=invalid),self.job)

    def test_rules_and_empty_question_block_model(self):
        with patch.object(cpu,'boot')as boot:
            for change in [dict(q=' '),dict(mode='rules'),dict(route='tools')]:
                with self.assertRaises(ValueError):
                    flow.answer(dict(self.data,**change),self.job)
            boot.assert_not_called()


if __name__=='__main__':
    unittest.main()
