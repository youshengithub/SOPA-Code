import numpy
class plan():
    def __init__(self, dim,x=-1):  # 这里应该加一个属性 用于保护期

        if(x==-1):
            self.dim = dim
            self.data = numpy.random.rand(dim) # 好像可以在这里面直接去改
        else:
            self.data = numpy.zeros(dim, dtype=int)
            indices = numpy.random.choice(dim, x, replace=False)
            self.data[indices] = 1
        self.score = 0

    def __gt__(self, other):
        return self.score < other.score
    def __lt__(self, other):
        return self.score > other.score
    def __add__(self,other):
        k=plan(self.dim)
        self.copy(k)
        k.data+=other.data
        return k
    def __sub__(self,other):
        k=plan(self.dim)
        self.copy(k)
        k.data-=other.data
        return k
    def __mul__(self,other):
        self.data*=other
        return self
    def __dev__(self,other):
        self.data/=other
        return self
    def copy(self,x):
        x.data=self.data.copy()
        x.dim=self.dim
        x.score=self.score
        return x
class pso():
    def __init__(self):
        self.c1=0.2
        self.c2=0.3
        self.w=0.5
        pass
    def move(self,x,eps):
        for i in range(len(x)):
            k1=self.c1*numpy.random.random()*(self.p_best[i]-x[i]).data
            k2=self.c2*numpy.random.random()*(self.g_best-x[i]).data
            self.v[i].data=self.w*self.v[i].data+k1+k2
            # for w in range(10):
            #     m = int(numpy.random.random()*1024) % x[i].dim
            #     k = int(numpy.random.random()*1024) % x[i].pic_size
            #     l = int(numpy.random.random()*1024) % x[i].pic_size
            #     self.v[i].data[m][k][l]*=(5*numpy.random.random()-2.5)
            x[i]=x[i]+self.v[i]
            x[i].data=numpy.clip(x[i].data,-eps,eps) #这不是限制到-eps,eps了吗 我吐了
    def update(self,x):
        #p_best 和 g_best
        for id,i in enumerate(x):
            if(i<self.p_best[id]):
                i.copy(self.p_best[id])
            if(i<self.g_best):
                i.copy(self.g_best)
        #跟新p_best
    def calc(self,iter_num,x,ga,eps):
        iter_num=20
        #return 0.8 #好烦啊 怎么没有效果啊！
        data_len=len(x)
        self.v=[plan(x[0].dim) for _ in range(data_len)]
        self.g_best=plan(x[0].dim)
        self.p_best=[plan(x[0].dim) for _ in range(data_len)]
        for i in range(iter_num):
            self.w=self.w+(self.w-0.5)(1-i/iter_num) #别人论文里面这么写的
            if(i%10==9):print(i,"/",iter_num,self.g_best.score )
            self.update(x)
            self.move(x,eps)
            flag=ga.score_fn(x) #这里是不是没有限制eps啊！ 我特喵的
        x.sort()
        return x 