"""CPU only. Generated property cases and original kernel snippets, no exam files."""
import math,random,unittest
from collections import Counter
from fractions import Fraction
import start,flow,local_runtime as rt,cpu_engine as cpu
import cuda_sim as sim,gpu_costs,callable_tools as tools,program_check
from unittest.mock import patch

class Arithmetic(unittest.TestCase):
    def test_random_resources(self):
        r=random.Random(7241)
        for _ in range(200):
            n=r.randrange(1,769);reg=r.randrange(1,120);b=r.randrange(1,33)
            w=r.choice((16,32,64));limit=r.randrange(12,85)
            smem=r.randrange(16,60000);tmax=r.randrange(512,2049)
            a=gpu_costs.resource_table(n,limit,tmax,b,65536,reg,98304,smem,w)
            admissible=[j for j in range(b+1) if j*n<=tmax and j*n*reg<=65536 and
                        j*smem<=98304 and j*len(range(0,n,w))<=limit]
            self.assertEqual(a['blocks'],max(admissible))
            self.assertEqual(a['rate'],Fraction(max(admissible)*math.ceil(n/w),limit))
    def test_geometry(self):
        rng=random.Random(576)
        for _ in range(100):
            a,b,c=rng.randrange(1,12),rng.randrange(1,10),rng.randrange(1,5)
            i=rng.randrange(a*b*c)
            xyz=sim.coords(i,(a,b,c))
            self.assertEqual(sim.linear(xyz,(a,b,c)),i)
            out=tools.run(f'coordinate({[a,b,c]},{list(xyz)},32)')
            self.assertEqual(out.value,divmod(i,32))
            w,h=rng.randrange(1,90),rng.randrange(1,90)
            out=tools.run(f'launch([{w},{h}],[{a},{b}],1)')
            self.assertIn(f'总越界 {len(range(0,w,a))*len(range(0,h,b))*a*b-w*h}',out.value)

    def test_numeric_calls(self):
        values={'bytes(8,45,79)':28440, 'array(8,2,6*7,9*8)':1824,
                'occupancy(128,48,12,48,65536,16,64,32)':Fraction(1,3),
                'calc(min(40,ceildiv(11,4))**2)':9,'warp(19,20,16)':'38 束，空槽 228',
                'count(71,i%5==3)':14, 'sumover(10,i*i)':285,
                'divergent(96,16,i<63)':1, 'mask(0xf0 & ~0x33,8)':'11000000',
                'simd(16,[6,10],[7,1])':Fraction(52,128),
                'traffic(4,64,0,2,32)':'4 段，跨度 252 B，有效率 50.0000%','gather(4,16,[1,3,4,7])':'2 段，跨度 28 B，有效率 50.0000%',
                'series(7*8,9//2)':(56,4),'window([7,6],[4,2],1)':70,
                'conv([19,11],[3,5],2,0,1)':36, 'dot([5,3],[2,-4])':-2,
                'filter1d([2,8,1,0,4],[3,1,0],2,0)':(14,3),'bank(32,32,10)':2}
        for code,expected in values.items():
            with self.subTest(code=code):
                self.assertEqual(tools.run(code).value,expected)
        self.assertEqual(tools.run('occupancy(threads_per_block=128,max_warps=48,max_blocks=12,regs_per_thread=48,total_regs=65536,shared_per_block_KiB=16,total_shared_KiB=64,warp_width=32)').value,Fraction(1,3))
    def test_unsafe_or_inconsistent_input(self):
        for code in ['calc(x)','calc(9**9999)','calc(1/0)','calc(len([9]))','call(99)',
                     'count(999999,i==5)','calc((1).__class__)','occupancy(100,32,0,22,0,12,10,32)',
                     'launch([10],[0],1)','mask(3,99999)','series(2)','dot([1,4],[2])']:
            with self.subTest(code=code):
                with self.assertRaises((ValueError,ArithmeticError,SyntaxError,TypeError)):tools.run(code)
    def test_memory(self):
        rng=random.Random(809)
        for _ in range(100):
            a,b,c=[rng.randint(1,50)for j in range(3)]
            self.assertEqual(tools.run(f'array(4,2,{a}*{b},{b}*{c})').value,(a+c)*b*8)
            w=rng.randrange(1,128);stride=rng.randrange(1,55)
            stats=sim.bank_reads([stride*i for i in range(w)],32)
            self.assertEqual(stats['depth'],math.ceil(w/(32//math.gcd(stride,32))))
            starts=[i*stride*8+13 for i in range(w)]
            cov=sim.segments(starts,8,64)
            self.assertEqual(cov['sectors'],len({(x+j)//64 for x in starts for j in range(8)}))

class Kernel(unittest.TestCase):
    def test_bounds(self):
        code='int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) out[i]=3*x[i]+1;'
        for n in (3,7,12,31):
            arrays={'x':list(range(n)),'out':[None]*n}
            r=sim.simulate(code,block=5,grid=math.ceil(n/5),params={'n':n},arrays=arrays)
            self.assertFalse(r.issues)
            self.assertEqual(r.arrays['out'],[3*i+1 for i in range(n)])
            self.assertEqual(arrays['out'],[None]*n)
        r=sim.simulate(code.replace('if(i<n)',''),block=5,grid=7,params={'n':n},arrays=arrays)
        self.assertGreater(r.counters['bounds'],0)
    def test_barrier(self):
        code='''__shared__ int sm[8];int t=threadIdx.x;sm[t]=x[t];__syncthreads();
        for(int j=4;j>0;j>>=1){if(t<j)sm[t]+=sm[t+j];__syncthreads();}
        if(t==0)out[0]=sm[0];'''
        def execute(body):return sim.simulate(body,block=8,arrays={'x':list(range(8)),'out':[None]})
        result=execute(code)
        self.assertEqual(result.arrays['out'],[28])
        self.assertEqual(result.shared_bytes,32)
        self.assertEqual(result.counters['barriers'],4)
        self.assertFalse(result.issues)
        self.assertGreater(execute(code.replace('__syncthreads();','')).counters['race'],0)
        self.assertGreater(execute('if(threadIdx.x==0)return;__syncthreads();').counters['barrier'],0)
    def test_shared_2d(self):
        code='__shared__ int s[2][3];int x=threadIdx.x,y=threadIdx.y;s[y][x]=a[2*y+x];__syncthreads();b[2*y+x]=s[x][y];'
        ans=sim.simulate(code,block=(2,2),arrays={'a':[1,2,3,4],'b':[None]*4})
        self.assertEqual(ans.arrays['b'],[1,3,2,4]);self.assertFalse(ans.issues)
    def test_race(self):
        r=sim.simulate('atomicAdd(&v[0],1);',grid=3,block=4,arrays={'v':[0]})
        self.assertEqual(r.arrays['v'],[12]);self.assertFalse(r.issues)
        r=sim.simulate('v[0]+=1;',grid=2,block=3,arrays={'v':[0]})
        self.assertGreater(r.counters['race'],0)
        r=sim.simulate('int i=v[0];',block=1,arrays={'v':[None]})
        self.assertGreater(r.counters['uninitialized'],0)
    def test_reject(self):
        for source in ('while(1){}','system("run");','x=2;','int i=0;for(i=1;i>0;i++){}','int val=1/0;'):
            with self.assertRaises(ValueError):sim.simulate(source,block=4,max_ops=25)
        with self.assertRaises(ValueError):sim.simulate('int x=1;',block=2000)
    def test_qa(self):
        prompt='【CUDA检查】\nSIM {"block":3,"arrays":{"out":[null,null,null]},"expected":{"out":[0,1,2]}}\n__global__ void assign(int* out){int i=threadIdx.x;out[i]=i;}'
        check=program_check.check(prompt)
        self.assertIn('与期望值一致',check)
        self.assertIn('与期望输出不一致',program_check.check(prompt.replace('[0,1,2]','[2,1,0]')))
        self.assertIn('参数数量',program_check.check('cudaMemcpy(dst,src,n);'))
        self.assertIn('模拟未完成',program_check.check('SIM {"block":3}\n__global__ void a(){printf("x");}'))

if __name__=='__main__':unittest.main()
