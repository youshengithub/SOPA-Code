
# 攻击算法的具体实现
import os,tqdm
import random
import time
from .pso import plan,pso
import numpy as np    
class GA(): #得把请求次数给加上 那就意味着之前跑的结果没用了哦 因为没有请求次数 只有iter_num
    def __init__(self,attack_type,score_func,args,min_bound,max_bound, var_ratio,mutation_func=None): 
        self.attack_type=attack_type
        self.score_func=score_func
        self.args=args
        self.min_bound=min_bound
        self.max_bound=max_bound
        self.var_ratio = var_ratio
        self.plan_size = 10
        self.cut_num = 50
        self.iter = 100
        self.best=None
        # 此处是新增的数据 到时候记得改
        self.dim = min_bound.shape[0]
        assert(min_bound.shape[0]==max_bound.shape[0])
        self.history=[]
        self.restart_num = 0  # 这个属性很重要哦 用来评估需不需要继续攻击他
        self.all_iter = 0
        if hasattr(args["attacker"],"add_num"):
            self.change_num=args["attacker"].add_num+args["attacker"].del_num
        else:
            self.change_num=-1
        self.last_best=plan(self.dim,self.change_num) 
        self.project = [plan(self.dim,self.change_num) for _ in range( self.plan_size*(self.plan_size-1)+self.plan_size)]
        self.best_score_each_start=[]
        self.mutation_func=mutation_func
    def get_score(self):
        x_all = [(self.min_bound + i.data * (self.max_bound - self.min_bound)) for i in self.project]
        score = self.score_func(x_all,**self.args)
        for i in range(len(self.project)): self.project[i].score = score[i]  # 复制得分

    def socre_fn(self,plans): #
        x_all = [(self.min_bound + i.data * (self.max_bound - self.min_bound)) for i in plans]
        score = self.score_func(x_all,**self.args)
        for i in range(len(plans)): plans[i].score = score[i]  # 复制得分
        
    def get_best_score(self):
        if(len(self.best_score_each_start) == 0):
            self.best_score_each_start.append(0)
        return min(self.project[0].score, max(self.best_score_each_start))
    def set_if_best(self,best_plan):
        if(self.best==None):
            self.best=best_plan
        else:
            if(self.best.score>best_plan.score):
                self.best=best_plan
    def restart(self):  # 此函数已被废弃 但是具体有没得用 还要看接下来的效果
        sa = self.project[0]
        self.best_score_each_start.append(self.project[0].score)
        self.project.clear()
        self.iter_from_now = 0
        self.project = [plan(self.dim,self.change_num) for _ in range( self.plan_size*(self.plan_size-1)+self.plan_size)]
        self.restart_num = self.restart_num+1
        #self.project.append(sa)
        self.history.clear()
    

    def intersect(self, a, b, c, d): #不行啊 这个函数必须得缓一缓 每一个维度必须得搞一搞
        self.block_size = int(self.dim/self.cut_num)
        for i in range(self.cut_num):
            i_f = i*self.block_size
            i_t = min((i+1)*self.block_size,self.dim-1) #最后一段取剩下的
            if(np.random.randint(0,2)==1): #任意block
            #if(i%2==1): #任意block
                c.data[i_f:i_t] = a.data[i_f:i_t]
                d.data[i_f:i_t] = b.data[i_f:i_t]
            else:
                c.data[i_f:i_t] = b.data[i_f:i_t]
                d.data[i_f:i_t] = a.data[i_f:i_t]
        return

    def choose(self,vaild):#这一步是选择并交叉的步骤
        #一共有
        non_variate_num=0 
        new_project = [x for x in self.project]
        self.project.clear()
        add_length = self.plan_size
        if(len(new_project) < self.plan_size):
            add_length = len(new_project)
            print("add less:!", self.plan_size, "only:", add_length)

        #这个得改一下嗷
        if(vaild!="no_direct"):
          already=0
          delta=1/len(new_project)
          for i in range(len(new_project)):
              calc_x=i*delta
              if(np.random.random()<1/(calc_x  +1)**8): #运用的三次方函数  可以有选择的加入一些点
                  self.project.append(new_project[i])
                  non_variate_num+=1
                  already+=1
              if(already==add_length):break
        #assert(already==add_length) #这里有可能出现错误
        if(vaild != "no_gradient"):
          self.grad_num=0
          if(self.last_best.score != 0):  # 加入梯度info 用于快速收敛 效果十分好 应该多加几个梯度信息的
              xk = new_project[0].data
              delta = xk-self.last_best.data
              self.grad_num=10
              for k in range(10):
                  newp = plan(self.dim)
                  newp.data = xk.copy()
                  newp.score = 0
                  newp.data = np.clip(newp.data+((k+1)*0.2)*delta, 0,1)  # 多粒度的寻找
                  self.project.append(newp) #感觉没啥用 我靠 陷入迷茫ing  我应该只抽前100张 进行一个实验 而不是这样的瞎搞
                  non_variate_num+=1

        
            # 把好的前几个加进去
        if(vaild!="no_rand_pick"):
          for i in range(add_length):  # 再加入是个从前十里随机选择的吧
              temp = plan( self.dim)
              for l in range(self.dim):
                a = int(random.random()*1024) % (add_length)
                temp.data[l] = new_project[a].data[l]
              self.project.append(temp)
            
        if(vaild != "no_cross"):
          for i in range(add_length-5):  # 20*10*2
              for j in range(i+1, add_length-5):
                  c = plan(self.dim)
                  d = plan(self.dim)
                  self.intersect(new_project[i], new_project[j], c, d)
                  self.project.append(c)
                  self.project.append(d)

        self.last_best = new_project[0]
        return non_variate_num

    def variate(self,non_variate_num):
        if(self.mutation_func!=None): #使用自定义的mutation进行变换
            x_all = [i.data for i in self.project[non_variate_num:-1]] #精度不够会变！ 该如何解决？！
            mutated=self.mutation_func(x_all,self.var_ratio,self.min_bound,self.max_bound,**self.args)
            for id in range(len(mutated)):
                self.project[id+non_variate_num].data=mutated[id]
                #(mutated[id]-self.min_bound)/(self.max_bound - self.min_bound) #仅仅把需要变异的部分传入进去
                #不再需要赋值了 因为已经处理过了
                assert(self.project[id+non_variate_num].data.max()<=1 and self.project[id+non_variate_num].data.min()>=0)
                #这里做一些限制确定都在0-1范围之内哦
            return 
        if self.change_num!=-1:
            all_point=self.change_num
        else:
            all_point = self.dim*(len(self.project)-non_variate_num)
        change_point = int(all_point*self.var_ratio)  # 0.0001最低了
        for w in range(change_point):
            b = int(random.random()*90240) % (len(self.project)-non_variate_num)+non_variate_num
            l = int(random.random()*90240) % self.dim
            if(self.attack_type=="index"):
                self.project[b].data[l] = random.random()
            else:  
                self.project[b].data[l] = 1 if random.random()>0.5 else 0

    def revise(self): #针对进行修真
        return 
        for i in self.project:
            a=i.data
            c=self.change_num
            b = np.sum(a)
            if b < c:
                # 如果1的数量少于c，则随机添加1
                ones_to_add = int(c - b)
                while ones_to_add > 0:
                    index = np.random.randint(0, len(a))
                    if a[index] == 0:
                        a[index] = 1
                        ones_to_add -= 1
            elif b > c:
                # 如果1的数量多于c，则随机删除1
                ones_to_remove = int(b - c)
                while ones_to_remove > 0:
                    index = np.random.randint(0, len(a))
                    if a[index] == 1:
                        a[index] = 0
                        ones_to_remove -= 1
    def solve(self,iters,mute=False,vaild=""):  
        last_time = time.time()
        for i in tqdm.tqdm(range(iters)):
            self.get_score()
            self.project.sort(reverse=True)
            self.set_if_best(self.project[0])
            steps=0
            if(i % 10 == 0 or i < 10):
                avg_num = 100
                if(len(self.history) > avg_num):
                    avg_delta10 = -(self.history[len(
                        self.history)-1]-self.history[len(self.history)-1-avg_num])+1e-10  # 属于[0,1
                    steps = 100*(2+self.project[0].score)/avg_delta10
                    print("steps:",steps)
                now_time = time.time()
                if(mute==False):print("time:%f  iter:%04d/%04d   score:[%f] re_start:%d best:[%f] steps:[%d]" % (
                    now_time-last_time, i, iters, self.project[0].score, self.restart_num
                    ,self.best.score,steps))
                last_time = now_time
            self.history.append(self.project[0].score)
            #self.auto_adjust()
            # if(steps>2*self.iter):
            #     if(self.restart_num>2*self.iter):
            #             return self.project[0].score, self.project[0].data
            #     else: 
            #         if(vaild!="no_pso"): 
            #             self.restart()
            ########################
            self.variate(self.choose(vaild))
            self.auto_adjust(float(i)/iters)
            ########################

        return self.best.score, self.min_bound + self.best.data* (self.max_bound - self.min_bound)

    def skip_local():
        skip_local_tool=pso()
        
        pass
    def auto_adjust(self,iteration_process, is_print=0): #没10代跳动一下
        #根据delta 来改变参数
        avg_num = 50
        if(len(self.history) > avg_num):
            avg_delta100 = -(self.history[-1]-self.history[-1-avg_num]) 
            if(avg_delta100<0.005):
                self.var_ratio=min(self.var_ratio+0.0008,0.1)
                print("变化率:",avg_delta100,"变异率已经增大为:",self.var_ratio)
            else:
                self.var_ratio=max(self.var_ratio-0.0002,0.02)
                print("变化率:",avg_delta100,"变异率已经降低为:",self.var_ratio)
            if(avg_delta100<0.00005):
                self.restart()
                print("变化率:",avg_delta100,"restarted!")