"""Regression tests for the local calculation and corroboration paths."""
import unittest
from unittest.mock import patch
from fractions import Fraction
import start, cpu_engine as cpu, flow, local_runtime as rt, r3_review, tool_planner
import independent_tools, callable_tools

class Review(unittest.TestCase):
    def setUp(self):
        start.install()
        self.ev=[]
        self.job=rt.Job(self.ev.append)
        self.job.tool_log=[]
        self.calls=[]

    def run_cpu(self,responses):
        def fake(job,messages,tools=()):
            self.calls.append(messages)
            job.used_local_model=True
            if not hasattr(job,'cpu_calls'):job.cpu_calls=[]
            job.cpu_calls.append(dict(role='answer',text=''))
            return responses[len(self.calls)-1],'done'
        return patch.object(cpu,'generate',fake)

    def test_qwen_review_is_opt_in(self):
        q='【单选】向量长度为 1025，每块 128 个线程，每个线程处理一个元素，至少需要多少个线程块？\nA. 8\nB. 9\nC. 10\nD. 128'
        previous=cpu.ACTIVE
        self.addCleanup(cpu.install,previous)
        with patch.object(cpu,'available',return_value=True):
            cpu.install('qwen')
        for options,enabled in [({},False),({'verifyNumerical':False},False),({'verifyNumerical':True},True)]:
            with self.subTest(options=options),self.run_cpu(['B']):
                self.calls=[]
                job=rt.Job(lambda _:None)
                answer=flow.answer(dict(q=q,backend='qwen',mode='auto',**options),job)
                self.assertEqual(answer['pick'],'B')
                self.assertTrue(answer['proof'])
                self.assertEqual(job.used_local_model,enabled)
                self.assertEqual(hasattr(job,'original_decision'),enabled)
                if enabled:
                    self.assertIn('Qwen',answer['model'])
                    self.assertEqual([c['role']for c in job.cpu_calls],['verification'])
                    self.assertTrue(any(t['name']=='verification' for t in job.tool_log))

    def test_choice_free(self):
        first=[]
        for nums,pick in [('3 7 9','B'),('9 3 7','C')]:
            self.setUp()
            q='【单选】一轮读 5 次、写 2 次，合计多少次？\n'+'\n'.join(chr(65+i)+'. '+n for i,n in enumerate(nums.split()))
            with self.run_cpu(['A 自定义计算(算式=5+2)',pick]),patch.object(tool_planner,'shortlist',return_value=['calc']):
                result=flow.answer(dict(q=q,workflow='calculate'),self.job)
            first.append(self.calls[0])
            self.assertEqual(result['pick'],pick)
            self.assertEqual(len(self.calls),2)
            self.assertIn('5+2',result['proof'])
            self.assertIn('A. '+nums[0],str(self.calls[1]))
        self.assertEqual(first[0],first[1])

    def test_storage_units_and_reordered_choices(self):
        # The same byte count is given different labels and different display units.
        for unit,opts,letter in [('KiB',['1.5','2','4'],'A'),('KiB',['4','2','1.5'],'C'),
                                ('KB',['1','1.536','1.5'],'B'),('B',['1536','1','2'],'A')]:
            with self.subTest(unit=unit,letter=letter):
                self.calls=[]
                job=rt.Job(lambda _:None)
                stem=f'连续存储 3 份 128 个 float 的数组共需多少 {unit}？'
                text=stem+'\\\n\\\n'+'\\\n\\\n'.join(chr(65+i)+'. '+n for i,n in enumerate(opts))
                with self.run_cpu(['A 内存容量(元素字节数=4,缓冲份数=3,各数组形状列表=[[128]])','通过']),patch.object(tool_planner,'shortlist',return_value=['array']):
                    answer=flow.answer(dict(q=text,workflow='calculate'),job)
                self.assertEqual([opt['text']for opt in job.parsed['p']['options']],opts)
                self.assertEqual(job.parsed['stem'],stem.replace('？','?'))
                self.assertEqual(answer['pick'],letter)
                self.assertEqual(answer['status'],'done')
                self.assertIn(opts[ord(letter)-65]+' '+unit,answer['proof'])
                self.assertEqual(len(self.calls),2)
                self.assertNotIn('B. ',str(self.calls[0]))
                self.assertIn('B. '+opts[1],str(self.calls[1]))

    def test_unconfirmed_capacity_does_not_reselect(self):
        q='缓冲区 32 个 float，每个 4 字节，需要多少 KiB？\nA. 1\nB. 0.125\nC. 2'
        with self.run_cpu(['A 字节表达式(算式=32*4)','存疑']),patch.object(tool_planner,'shortlist',return_value=['bytes']):
            answer=flow.answer(dict(q=q,workflow='calculate'),self.job)
        self.assertEqual(len(self.calls),2)
        self.assertEqual((answer['status'],answer['pick']),('review',''))
        self.assertIn('0.125 KiB',answer['proof'])
        self.assertIn('选项 B',answer['proof'])

    def test_storage_binding_requires_unambiguous_target(self):
        import measurement
        result=callable_tools.run('bytes(4*512)')
        for q in ['需要多少KiB？\nA. 2\nB. 2048 B\nC. 3',
                  '【多选】需要多少KiB？\nA. 2\nB. 3\nC. 4',
                  '下列错误的是？单位为KiB。\nA. 2\nB. 3\nC. 4',
                  '最接近多少KiB？\nA. 2\nB. 3\nC. 4',
                  '给定 12 KiB 容量，线程有多少？\nA. 2\nB. 3\nC. 4']:
            self.assertFalse(measurement.byte_choice(result,flow.prepare(q)))
        code='#define NEXT(x) \\\n   ((x)+1)\n'
        self.assertIn(code,flow.prepare(code+'数量为多少？\nA. 2\nB. 3\nC. 4')['q'])

    def test_model_disagrees(self):
        d=flow.prepare('【单选】8 的一半是？\nA. 4\nB. 2\nC. 3')
        obs=independent_tools.Observation('calc','8 / 2',callable_tools.run('calc(8/2)'))
        with self.run_cpu(['B']):
            self.assertEqual(r3_review.corroborate(cpu,self.job,d,obs),'')
        self.assertIn('与 A 的数值等价',str(self.calls[-1]))

    def test_anchors(self):
        self.job.used_local_model=True
        d=flow.prepare('【单选】哪个颜色最浅？\nA. 黑\nB. 白\nC. 蓝')
        previous=flow.outcome('A','A','test')
        with patch.object(cpu,'generate')as model:
            self.assertIs(r3_review.review(self.job,d,previous),previous)
            model.assert_not_called()
        text='图像高 39，宽 71，线程块 x=8，y=4。'
        self.assertTrue(independent_tools.bound('launch([71,39],[8,4],1)',text))
        self.assertFalse(independent_tools.bound('launch([39,71],[8,4],1)',text))
        code='dim3 g(4,2); dim3 b(8,4); foo<<<g,b>>>(a);'
        self.assertEqual(tool_planner.grid_args(code),([4,2],[8,4]))
        self.assertIsNone(tool_planner.grid_args(code+'g.x=12;'))
        self.assertEqual(callable_tools.run('grid([4,2],[8,4])').value,256)
        self.assertEqual(callable_tools.run('pool(8,[1,3,5],1)').value,4)

    def test_graph(self):
        q='入口 S，出口 Z。有向边为 S→A、S→B、A→T、B→T、T→Z。'
        g=independent_tools.graph_data(q)
        self.assertIsNotNone(g)
        for cmd,want in [('A T',1),('B S',2),('E T',2),('G T',2),('H S',2),('I',0),('J',5)]:
            self.calls=[]
            with self.run_cpu([cmd]):
                out=independent_tools.graph_call(cpu,self.job,q,g)
                self.assertEqual(out.metric.value,want)
        self.assertIsNone(independent_tools.graph_data(q+'另有边未列。'))

    def test_slot_types(self):
        self.assertEqual(callable_tools.run('leading(4,7,19,2,1)').value,274)
        self.assertEqual(callable_tools.run('share(300,7,[7,8],[2,3])').value,Fraction(120))
        grammar=tool_planner.grammar(list(tool_planner.METHODS),'最多52个warp，最多14个块，另有其他约束。')
        self.assertIn('warps ::= "52"',grammar)
        self.assertIn('blocks ::= "14"',grammar)
        for k in tool_planner.METHODS:
            for _,field in tool_planner.parse_fields(k):
                self.assertIn('\n'+field+' ::= ',grammar)
        self.assertNotIn('Z',tool_planner.LETTERS)

    def test_typed_operands(self):
        import operands
        masks=operands.tagged('两组位模式为 01001100、11001001。')
        self.assertEqual(masks['initialbits'],'0b01001100')
        self.assertEqual(masks['predicates'],'[0b11001001]')
        facts=operands.tagged('向量长度 919，块大小 64，每线程最多处理 3 项。')
        self.assertEqual([operands.field_value(facts,'launch',i)for i in range(3)],['[919]','[64]','3'])
        self.assertIsNone(operands.number('长度8，长度9',r'长度(\d+)'))
        self.assertEqual(callable_tools.run('span(5,11,4)').value,48)
        self.assertEqual(callable_tools.run('degrees([2,4,1],[2,1,0])').value,8)
        formula='calc((15+6)*4)'
        self.assertTrue(independent_tools.bound(formula,'15 和 6'))
        self.assertFalse(independent_tools.bound(formula,'7 和 3'))
        for a in ['单选题','一项或多项','识别术语']:
            self.assertFalse(independent_tools.quantitative(flow.prepare(a)))

    def test_simulation(self):
        text='【CUDA检查】\nSIM {"block":4,"arrays":{"x":[0,0]}}\n__global__ void foo(int*x){int i=threadIdx.x; x[i]=1;}'
        with self.run_cpu(['检测到越界，应检查下标。']):
            ans=flow.answer(dict(q=text),self.job)
        self.assertIn('越界',str(self.calls[0]))
        self.assertIn('越界',ans['proof'])
        self.assertTrue(ans['model'])

if __name__=='__main__':unittest.main()
