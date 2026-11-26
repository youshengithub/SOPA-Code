import logging
import numpy as np
from tqdm import tqdm
import torch
import torch.optim as optim
import dgl
import copy
import random
import yaml,time,pyswarms
import cProfile
from graphmae.utils import (
    build_args,
    create_optimizer,
    set_random_seed,
    TBLogger,
    get_current_lr,
    load_best_configs,
)
from graphmae.datasets.data_util import load_dataset
from graphmae.evaluation import node_classification_evaluation_return_f
from graphmae.models import build_model
from torch.utils.tensorboard import SummaryWriter
import pyswarms as ps

from attack_method.GA import GA


class attacker:
    def __init__(self,args):
        if(args==None):
            return
        self.mute=False
        self.device = args.device if args.device >= 0 else "cpu"
        self.seeds = args.seeds
        self.dataset_name = args.dataset
        self.max_epoch = args.max_epoch
        self.max_epoch_f = args.max_epoch_f
        self.num_hidden = args.num_hidden
        self.num_layers = args.num_layers
        self.encoder_type = args.encoder
        self.decoder_type = args.decoder
        self.replace_rate = args.replace_rate
        self.optim_type = args.optimizer 
        self.loss_fn = args.loss_fn
        self.lr = args.lr
        self.weight_decay = args.weight_decay
        self.lr_f = args.lr_f
        self.weight_decay_f = args.weight_decay_f
        self.linear_prob = True#args.linear_prob
        self.load_model = args.load_model
        self.save_model = args.save_model
        self.logs = args.logging
        self.use_scheduler = args.scheduler

        self.num_heads = args.num_heads
        self.num_out_heads = args.num_out_heads
        self.num_hidden = args.num_hidden
        self.num_layers = args.num_layers
        self.residual = args.residual
        self.attn_drop = args.attn_drop
        self.in_drop = args.in_drop
        self.norm = args.norm
        self.negative_slope = args.negative_slope
        self.encoder_type = args.encoder
        self.decoder_type = args.decoder
        self.mask_rate = args.mask_rate
        self.drop_edge_rate = args.drop_edge_rate
        self.replace_rate = args.replace_rate
        self.activation = args.activation
        self.loss_fn = args.loss_fn
        self.alpha_l = args.alpha_l
        self.concat_hidden = args.concat_hidden


        self.graph, (num_features, num_classes) = load_dataset(self.dataset_name)
        self.graph=self.graph.to(self.device)
        args.num_features = num_features
        self.num_classes=num_classes
        self.num_node=self.graph.nodes().shape[0]
        self.num_features=num_features
        self.num_edge=self.graph.edges()[0].shape[0]
        self.model = build_model(args)
        self.model.to(self.device)
        self.writer = SummaryWriter(log_dir='./log')
        self.optimizer = create_optimizer(self.optim_type, self.model, self.lr, self.weight_decay)
        self.scheduler_lambda = lambda epoch :( 1 + np.cos((epoch) * np.pi / self.max_epoch) ) * 0.5
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.scheduler_lambda)
        
        #扰动
        self.pertubation=torch.zeros_like(self.graph.ndata["feat"]).to(self.device)
        self.edge_pertubation=np.zeros(0)
        self.node_mask=torch.ones_like(self.graph.ndata["feat"]).to(self.device) #用于节点更新
        self.node_weight=torch.ones(self.graph.number_of_nodes()).to(self.device) #用于边更新
        self.feature_weight=torch.ones(self.num_hidden).to(self.device) #获取到了
        #获取self.graph的领接矩阵
        self.weight_edge_gradient_pertubation=torch.ones_like(self.graph.adjacency_matrix().to_dense(),device=self.device,requires_grad=True,dtype=torch.float)
        self.bias_edge_gradient_pertubation=torch.ones_like(self.graph.adjacency_matrix().to_dense(),device=self.device,requires_grad=True,dtype=torch.float)       
                
        #攻击参数
        self.pertubation.requires_grad=True
        self.node_mask.requires_grad=False
        self.alpha=0.001#5#5
        self.delta=0.05#删除边
        self.beta=0.00# 添加边
        self.N=1
        self.ep=2
        self.num_particle=30
        self.num_iters=100
        self.attack_lf=0.3
        self.graph_loop=False
        self.power=0.1
        #攻击flag
        

        self.enable_node_per=False
        self.enable_node_mask=False
        self.enable_edge_per=False
        self.enable_edge_weight=False
        self.enable_feature_weight=False
        
        self.enable_node_per=True
        self.enable_node_mask=True #额外花4s 
        self.enable_edge_per=True   
        self.enable_edge_weight=True #额外花0.5s
        self.enable_feature_weight=True
        
        


        #结果
        self.sce=[]
        self.classify_loss=[]
        self.attack_loss=[]

        #验证gan的方式效果好不好,直接使用这个来产生边扰动
        # args.num_hidden=self.num_node*self.num_node
        # self.gan_model = build_model(args)
        # self.gan_model.to(self.device)
    def write_ans(self,file):  
            ans=[{   
            "device":self.device
            ,"seeds":self.seeds
            ,"dataset_name":self.dataset_name
            ,"max_epoch":self.max_epoch
            ,"max_epoch_f":self.max_epoch_f
            ,"num_hidden":self.num_hidden
            ,"num_layers":self.num_layers
            ,"encoder_type":self.encoder_type
            ,"decoder_type":self.decoder_type
            ,"replace_rate":self.replace_rate
            ,"optim_type":self.optim_type
            ,"loss_fn":self.loss_fn
            ,"lr":self.lr
            ,"weight_decay":self.weight_decay
            ,"lr_f":self.lr_f
            ,"weight_decay_f":self.weight_decay_f
            ,"linear_prob":self.linear_prob
            ,"load_model":self.load_model
            ,"save_model":self.save_model
            ,"use_scheduler":self.use_scheduler


            ,"num_heads":self.num_heads
            ,"num_out_heads":self.num_out_heads
            ,"num_hidden":self.num_hidden
            ,"num_layers":self.num_layers
            ,"residual":self.residual
            ,"attn_drop":self.attn_drop
            ,"in_drop":self.in_drop
            ,"norm":self.norm
            ,"negative_slope":self.negative_slope
            ,"encoder_type":self.encoder_type
            ,"decoder_type":self.decoder_type
            ,"mask_rate":self.mask_rate
            ,"drop_edge_rate":self.drop_edge_rate
            ,"replace_rate":self.replace_rate
            ,"activation":self.activation
            ,"loss_fn":self.loss_fn
            ,"alpha_l":self.alpha_l
            ,"concat_hidden":self.concat_hidden

            ,"num_classes":self.num_classes
            ,"num_node":self.num_node
            ,"num_features":self.num_features
            ,"num_edge":self.num_edge
            ,"alpha":self.alpha
            ,"delta":self.delta
            ,"N":self.N
            ,"ep":self.ep
            ,"num_particle":self.num_particle
            ,"num_iters":self.num_iters
            ,"attack_lf":self.attack_lf
            ,"graph_loop":self.graph_loop
            ,"power":self.power
            ,"enable_node_per":self.enable_node_per
            ,"enable_node_mask":self.enable_node_mask
            ,"enable_edge_per":self.enable_edge_per
            ,"enable_feature_weight":self.enable_feature_weight
            ,"enable_edge_weight":self.enable_edge_weight
            ,"sce":self.sce
            ,"classify_loss":self.classify_loss
            ,"attack_loss":self.attack_loss
            }]
            with open(file, 'a') as f:
                yaml.dump(ans, f)
            #print(ans,file=f)

    def init_parameters(self,para):
        self.mute=True
        self.device=para["device"]
        self.seeds=para["seeds"]
        self.dataset_name=para["dataset_name"]
        self.max_epoch=para["max_epoch"]
        self.max_epoch_f=para["max_epoch_f"]
        self.num_hidden=para["num_hidden"]
        self.num_layers=para["num_layers"]
        self.encoder_type=para["encoder_type"]
        self.decoder_type=para["decoder_type"]
        self.replace_rate=para["replace_rate"]
        self.optim_type=para["optim_type"]
        self.loss_fn=para["loss_fn"]
        self.lr=para["lr"]
        self.weight_decay=float(para["weight_decay"])
        self.lr_f=para["lr_f"]
        self.weight_decay_f=float(para["weight_decay_f"])
        self.linear_prob=para["linear_prob"]
        self.load_model=para["load_model"]
        self.save_model=para["save_model"]

        self.use_scheduler=para["use_scheduler"]
        
        self.num_heads = para["num_heads"]
        self.num_out_heads = para["num_out_heads"]
        self.num_hidden = para["num_hidden"]
        self.num_layers = para["num_layers"]
        self.residual = para["residual"]
        self.attn_drop = para["attn_drop"]
        self.in_drop = para["in_drop"]
        self.norm = para["norm"]
        self.negative_slope = para["negative_slope"]
        self.encoder_type = para["encoder_type"]
        self.decoder_type = para["decoder_type"]
        self.mask_rate = para["mask_rate"]
        self.drop_edge_rate = para["drop_edge_rate"]
        self.replace_rate = para["replace_rate"]
        self.activation = para["activation"]
        self.loss_fn = para["loss_fn"]
        self.alpha_l = para["alpha_l"]
        self.concat_hidden = para["concat_hidden"]


        self.graph, (num_features, num_classes) = load_dataset(self.dataset_name)
        self.graph=self.graph.to(self.device)
        self.num_classes=num_classes
        self.num_node=self.graph.nodes().shape[0]
        self.num_features=num_features
        self.num_edge=self.graph.edges()[0].shape[0]
        self.model = build_model(self)
        self.model.to(self.device)
        if(para["write_tensorboard"]==False):
            self.writer = None
        else:
            self.writer = SummaryWriter(log_dir='./log')
        self.optimizer = create_optimizer(self.optim_type, self.model, self.lr, self.weight_decay)
        self.scheduler_lambda = lambda epoch :( 1 + np.cos((epoch) * np.pi / self.max_epoch) ) * 0.5
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.scheduler_lambda)

        #扰动
        self.pertubation=torch.zeros_like(self.graph.ndata["feat"]).to(self.device)
        self.node_mask=torch.ones_like(self.graph.ndata["feat"]).to(self.device) #用度来更新点
        self.node_weight=torch.ones(self.graph.number_of_nodes()).to(self.device) #用于边更新
        self.edge_pertubation=np.zeros(0)
        self.feature_weight=torch.ones(self.num_hidden).to(self.device) #获取到了
        self.weight_edge_gradient_pertubation=torch.ones_like(self.graph.adjacency_matrix().to_dense(),device=self.device,requires_grad=True,dtype=torch.float)
        self.bias_edge_gradient_pertubation=torch.ones_like(self.graph.adjacency_matrix().to_dense(),device=self.device,requires_grad=True,dtype=torch.float)
        self.pertubation.requires_grad=True
        self.node_mask.requires_grad=False
        #攻击参数


        # Defaults for attributes that __init__ sets only on its argparse path.
        # attack_with_ga() overwrites attack_type later; build_dirty_graph() needs
        # both of them already on the very first (clean-graph) iteration.
        self.attack_type="index"
        self.beta=float(para.get("beta",0.00))

        self.alpha=para["alpha"]
        self.delta=para["delta"]
        self.N=para["N"]
        self.ep=para["ep"]
        self.num_particle=para["num_particle"]
        self.num_iters=para["num_iters"]
        self.attack_lf=para["attack_lf"]
        self.graph_loop=para["graph_loop"]
        self.power=para["power"]
        self.enable_node_per=para["enable_node_per"]
        self.enable_node_mask=para["enable_node_mask"]
        self.enable_edge_per=para["enable_edge_per"]
        self.enable_feature_weight=para["enable_feature_weight"]
        self.enable_edge_weight=para["enable_edge_weight"]

        self.sce=[]
        self.classify_loss=[]
        self.attack_loss=[]
        #query model
    def get_model_encoder(self):
        return self.model.encoder
    def train_model(self,graph,epoch=None):
        graph = graph.to(self.device)
        feat=graph.ndata["feat"].detach()
        x = feat.to(self.device)
        if(hasattr(self.model,"model_type")):
            if(self.model.model_type=="deepmodel"):
                index=[i for i in range(graph.ndata["train_mask"].shape[0]) if graph.ndata["train_mask"][i]==True]
                self.model.train_model(graph.ndata["feat"],graph.adjacency_matrix().to_dense(),graph.ndata["label"],index,self.max_epoch)
                loss=torch.tensor(1).to(self.device)
        else:
            if(epoch==None):
                epoch_iter=tqdm(range(self.max_epoch),disable=self.mute)
            else:
                epoch_iter=tqdm(range(epoch),disable=self.mute)
            for _epoch in epoch_iter:
                self.model.train()
                loss, loss_dict = self.model(graph, x)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                if(self.mute==False):epoch_iter.set_description(f"# Epoch {_epoch}: train_loss: {loss.item():.4f}")
        self.model.eval()
        return loss
    def get_sce_loss(self,graph):
        self.model.eval()
        loss, loss_dict = self.model(graph, graph.ndata["feat"])
        return loss
    def train_f(self,graph,epoch=None):
        graph = graph.to(self.device)
        x=graph.ndata["feat"]
        self.linear_prob=False
        if(epoch!=None):
            real_epoch=epoch
        else:
            real_epoch=self.max_epoch_f
        return node_classification_evaluation_return_f(self.model, graph, x, self.num_classes, self.lr_f, self.weight_decay_f, real_epoch, self.device, self.linear_prob,self.mute)

    #utls
    def f(self,x):
        mean=x.mean()
        x[x < mean] = 0
        x[x >=mean] = 1
        return x
    def my_normolize(self,w3):
        w3=(w3-w3.mean())/(w3.std()) #这样就可
        w3=w3-w3.min() #加了attention确实有进步嗷！ 
        return w3  
    def get_feature_loss(self,x):
        return torch.var(x, dim=0)

    def vaild_graph(self,dirty_graph=None):#验证dirty graph和 graph是否是差不多的
        #对属性进行验证
        if(dirty_graph==None):
            dirty_graph=self.build_dirty_graph()
        x1=dirty_graph.ndata["feat"]
        x2=self.graph.ndata["feat"]
        per_max=torch.abs(x1-x2).max()
        
        #对边进行验证
        e1=dirty_graph.edges()
        e1_f=e1[0].tolist()
        e1_t=e1[1].tolist()
        e1_e=set(zip(e1_f,e1_t))

        e2=self.graph.edges()
        e2_f=e2[0].tolist()
        e2_t=e2[1].tolist()
        e2_e=set(zip(e2_f,e2_t))
        add_num=0
        del_num=0
        for i in e1_e: 
            if(i not in e2_e):add_num+=1
        for i in e2_e: 
            if(i not in e1_e):del_num+=1
        
        assert(per_max<=self.alpha+1e-3)#eps
        #assert(del_num<=2*self.delta*self.num_edge)
        #assert(add_num<=2*self.beta*self.num_edge)
        #assert(np.array_equal(dirty_graph.adjacency_matrix().to_dense().detach().cpu().numpy(),dirty_graph.adjacency_matrix().to_dense().detach().cpu().numpy().T)) #需要是
        if(self.mute==False):print("**************扰动大小：",per_max,"添加有向边数量：",add_num," 删除有向边数量：",del_num,"**************")
    

    # design
    def update_node_weight(self): #根据梯度的大小
        if(self.enable_edge_weight==False): return
        dirty_graph=self.get_graph_with_node_pertubation()
        if(dirty_graph.ndata["feat"].requires_grad==False):
            dirty_graph.ndata["feat"].requires_grad=True
        x,_ = self.get_model_encoder()(dirty_graph, dirty_graph.ndata["feat"],True)
        loss1=self.get_feature_loss(_[-1]).sum()
        dirty_graph.ndata["feat"].retain_grad()
        loss1.backward(retain_graph=True)
        grad=self.my_normolize(dirty_graph.ndata["feat"].grad.sum(-1))
        self.node_weight=(grad/grad.max()) #
    
    def update_node_mask(self): #换一下 根据节点的度
        if(self.enable_node_mask==False): return
        dirty_graph=self.get_graph_with_node_pertubation()
        degree=self.my_normolize(dirty_graph.in_degrees().detach().cpu().numpy())+1e-8
        sum_degree=sum(degree)
        probabilities = [i /sum_degree  for i in degree]
        selected_indices = np.random.choice(self.num_node, size=int((1-self.power)*self.num_node), replace=False,p=probabilities) #麻烦死了
        self.node_mask=torch.zeros((self.num_node))
        for i in selected_indices:
            self.node_mask[i]=1
        if(self.mute==False):
            print((self.node_mask).sum(),"/",self.num_node," nodes has been selected!")
        self.node_mask=self.node_mask.expand(self.num_features, -1) #修正为nxn
        self.node_mask=self.node_mask.transpose(0, 1).to(self.device)
        if(self.node_mask.requires_grad==True):
            self.node_mask.requires_grad=False
        return 

    def get_loss_on_classfiyer(self,classfiyer,dirty_graph):
        x,_ = self.get_model_encoder()(dirty_graph, dirty_graph.ndata["feat"],True) #拿到了特征
        clonex=x.detach().clone()
        clonex.requires_grad=True
        ans=classfiyer(None,clonex) 
        loss3=torch.nn.CrossEntropyLoss()(ans, dirty_graph.ndata["label"]).requires_grad_(True)
        return loss3
    def update_feature_weight(self,classfiyer):
        if(self.enable_feature_weight==False):return
        dirty_graph=self.get_graph_with_node_pertubation()
        x,_ = self.get_model_encoder()(dirty_graph, dirty_graph.ndata["feat"],True) #拿到了特征
        clonex=x.detach().clone()
        clonex.requires_grad=True
        ans=classfiyer(None,clonex) 
        loss3=torch.nn.CrossEntropyLoss()(ans, dirty_graph.ndata["label"]).requires_grad_(True)
        clonex.retain_grad()
        loss3.backward()
        clonex2=x.detach().clone()
        clonex2.requires_grad=True
        loss4=torch.var(clonex2, dim=0)
        clonex2.retain_grad()
        for id,i in enumerate(loss4):
            grad1=clonex.grad[:,id] 
            i.backward(retain_graph=True)
            grad2=clonex2.grad[:,id]+0.001
            self.feature_weight[id]=torch.abs((grad1/grad2)).sum()
            clonex2.grad.zero_()   
            self.requires_grad=False
        self.feature_weight=(self.num_hidden)*(self.feature_weight/self.feature_weight.sum())
        if(self.feature_weight.requires_grad==False):
            self.feature_weight.requires_grad=True
        #self.feature_weight=self.my_normolize(self.feature_weight)
   


    def get_graph_with_node_pertubation(self):
        dirty_graph=copy.deepcopy(self.graph).to(self.device)
        if(self.enable_node_per==True):
            if(self.enable_node_mask==True):
                dirty_graph.ndata["feat"]+=self.node_mask*self.pertubation
            else:
                dirty_graph.ndata["feat"]+=self.pertubation
        return dirty_graph
    def build_dirty_graph(self):
        dirty_graph= attacker.build_edges(self,self.edge_pertubation)
        self.vaild_graph(dirty_graph)
        return dirty_graph
    @staticmethod 
    def build_edges_by_gradient(attacker):
        weight=attacker.weight_edge_gradient_pertubation
        bias=attacker.bias_edge_gradient_pertubation
        dirty_graph=attacker.get_graph_with_node_pertubation() 
        adj_matrix = dirty_graph.adjacency_matrix().to_dense().int()
        revised_matrix=attacker.f((adj_matrix+bias)*weight).int()
        revised_matrix= revised_matrix+ revised_matrix.T#设置为无向图
        allowed_num=int(attacker.num_edge*(attacker.delta+attacker.beta*attacker.beta))
        xor_matrix = torch.bitwise_xor(revised_matrix, adj_matrix)
        xor_matrix = xor_matrix + xor_matrix.T #设置为无向图
        xor_matrix = (xor_matrix > 0).type(torch.int)
        dirty_graph.remove_edges(torch.arange(0, dirty_graph.number_of_edges()).to(attacker.device))
        src, dst = xor_matrix.nonzero(as_tuple=True)
        dirty_graph.add_edges(src, dst)
        return dirty_graph
        #需要限制revised_matrix和adj_matrix的个数为attacker.num_edge*attacker.delta
         
    @staticmethod 
    def build_edges(attacker,per): # 需要判断per的形状,然后进行改下
        if(attacker.attack_type=="01"): #判断是否是01的形状
            dirty_graph=attacker.get_graph_with_node_pertubation() 
            thresholded_arr = (per > 0.5).astype(int)
            b_matrix = torch.from_numpy(thresholded_arr.reshape(attacker.num_node, attacker.num_node)).to(attacker.device)
            b_matrix.fill_diagonal_(0) #不允许修改自环#还需要设置为对称矩阵
            adj_matrix = dirty_graph.adjacency_matrix().to_dense().int()
            xor_matrix = torch.bitwise_xor(adj_matrix, b_matrix)
            xor_matrix = xor_matrix + xor_matrix.T #设置为无向图
            xor_matrix = (xor_matrix > 0).type(torch.int)
            dirty_graph.remove_edges(torch.arange(0, dirty_graph.number_of_edges()).to(attacker.device))
            src, dst = xor_matrix.nonzero(as_tuple=True)
            dirty_graph.add_edges(src, dst)
            return dirty_graph
        elif attacker.attack_type=="index":
            dirty_graph=attacker.get_graph_with_node_pertubation()
            del_num=int(attacker.num_edge*attacker.delta)
            add_num=int(attacker.num_edge*attacker.beta)
            assert(per.shape[0]==del_num+add_num or per.shape[0]==0)
            if(per.shape[0]>0 and  attacker.enable_edge_per==True):
                #先把删除的边搞出来  然后把增加的边搞出来
                list1=[]
                srclist=[]
                dstlist=[]
                edges=dirty_graph.edges()
                srcedges=edges[0].detach().cpu().numpy()
                dstedges=edges[1].detach().cpu().numpy()
                for i in range(del_num):
                    src_node = srcedges[int(per[i])]
                    dst_node = dstedges[int(per[i])]
                    if(src_node!=dst_node): #有些是自连接边  不要删除这些边
                        srclist.append(src_node)
                        dstlist.append(dst_node)#无向图
                        srclist.append(dst_node)
                        dstlist.append(src_node)
                list1=dirty_graph.edge_ids(srclist,dstlist)        
                dirty_graph.remove_edges(list1)
                list3=[]
                list4=[]
                for i in per[del_num:del_num+add_num]:
                    indexi=int(int(i)%(attacker.num_node))
                    indexj=int(int(i)/(attacker.num_node))
                    assert(indexj <attacker.num_node)
                    list3.append(indexi)
                    list4.append(indexj)#无向图
                    list3.append(indexj)
                    list4.append(indexi)
                dirty_graph.add_edges(list3,list4)
            if(attacker.graph_loop==True):
                dirty_graph = dgl.add_self_loop(dirty_graph)
            assert(dirty_graph.nodes()[-1]==attacker.num_node-1)
            return dirty_graph
        elif attacker.attack_type=="01_partial":
            dirty_graph=attacker.get_graph_with_node_pertubation()
            thresholded_arr = (per > 0.5).astype(int)
            b_matrix = torch.from_numpy(thresholded_arr).to(attacker.device)
            initial_matrix=torch.zeros(attacker.num_node*attacker.num_node,dtype=torch.int64).to(attacker.device)
            initial_matrix.scatter_(0,attacker.indices, b_matrix)  #设置矩阵！
            initial_matrix=initial_matrix.view(attacker.num_node,attacker.num_node)
            initial_matrix.fill_diagonal_(0) #不允许修改自环
            adj_matrix = dirty_graph.adjacency_matrix().to_dense().int()
            xor_matrix = torch.bitwise_xor(adj_matrix, initial_matrix)
            xor_matrix = xor_matrix + xor_matrix.T #设置为无向图
            xor_matrix = (xor_matrix > 0).type(torch.int)
            dirty_graph.remove_edges(torch.arange(0, dirty_graph.number_of_edges()).to(attacker.device))
            src, dst = xor_matrix.nonzero(as_tuple=True)
            dirty_graph.add_edges(src, dst)
            return dirty_graph


    
    def revise_pertubation(self):
        self.pertubation.requires_grad=False
        self.pertubation.clamp_(-self.alpha,self.alpha)
        self.pertubation.requires_grad=True

    @staticmethod  #这里很重要
    def mutation(pers_float,var_ration,min_bound,max_bound,attacker,classfiyer):

        pers_trans=(pers_float*(max_bound-min_bound)+min_bound)
        pers = [arr.astype(int) for arr in pers_trans] #转换为整数
        n=len(pers)
        m=pers[0].shape[0]
        src, dst = attacker.graph.edges()
        src=src.detach().cpu().numpy()[0:attacker.partion]
        dst=dst.detach().cpu().numpy()[0:attacker.partion]
        p_node=attacker.node_weight.detach().cpu().numpy()
        p_existing = p_node[src] * p_node[dst]
       
        sum_p_existing=sum(p_existing)
        sum_p_node=sum(p_node)
        p_existing=[i/sum_p_existing for i in p_existing] #改一下
        p_node=[i/sum_p_node for i in p_node]
        del_num=int(attacker.num_edge*attacker.delta)
        add_num=int(attacker.num_edge*attacker.beta)
        for i in range(0,n):
            if(del_num>0):
                del_mutaion_num=max(int(del_num*var_ration),1)  #首先变异del_part
                del_mutation_pos=random.sample(range(0, del_num), del_mutaion_num)#获取到删除部分的位置索引
                selected_indices = np.random.choice(len(p_existing), del_mutaion_num,replace=False, p=p_existing) #麻烦死了
                for k in range(0,del_mutaion_num):
                    if(selected_indices[k] not in pers[i][0:del_num]):
                        pers[i][del_mutation_pos[k]]=selected_indices[k] #+0.5是为了防止转换的时候出错
                        pers_float[i][del_mutation_pos[k]]=(selected_indices[k]-min_bound[del_mutation_pos[k]])/(max_bound[del_mutation_pos[k]] - min_bound[del_mutation_pos[k]])
            if(add_num>0):
                add_mutaion_num=max(int(add_num*var_ration),1)  #然后处理add_part
                add_mutation_pos=random.sample(range(del_num, add_num+del_num), add_mutaion_num)#获取到删除部分的位置索引
                selected_indices = np.random.choice(len(p_node), 2*add_mutaion_num, replace=False,p=p_node) #选两个节点来。
                for k in range(0,add_mutaion_num):
                    add_edge=selected_indices[2*k]*attacker.num_node+selected_indices[2*k+1]
                    if(add_edge not in pers[i][del_num:del_num+add_num]):
                        pers[i][add_mutation_pos[k]]=add_edge
                        pers_float[i][add_mutation_pos[k]]=(add_edge-min_bound[add_mutation_pos[k]])/(max_bound[add_mutation_pos[k]] - min_bound[add_mutation_pos[k]])
        return pers_float #不要改变其他的float
    @staticmethod 
    def get_score(pers,attacker,classfiyer):
        pers = [arr.astype(int) for arr in pers] #转换为整数
        attacker.update_node_weight() 
        encoder=attacker.get_model_encoder()
        ans=[]
        for per in pers:
            if(attacker.enable_edge_per==False):
                ans.append(0x3f3f3f3f) #压入一个极大的值
            else:
                dirty_graph=attacker.build_edges(attacker,per)
                classfiy_loss=attacker.get_loss_on_classfiyer(classfiyer,dirty_graph).item()
                _,x = encoder(dirty_graph, dirty_graph.ndata["feat"],True)
                x=x[-1]
                loss=1*attacker.get_feature_loss(x)@attacker.feature_weight -classfiy_loss
                ans.append(loss.item())
        best_index=ans.index(min(ans))
        attacker.edge_pertubation=pers[best_index]

        attacker.update_node_mask()
        if(attacker.enable_node_per==True): 
            optimizer=optim.Adam([attacker.pertubation],lr=attacker.attack_lf)
            optimizer.zero_grad()
            dirty_graph=attacker.build_edges(attacker,pers[best_index]) #perbest 停用之后是一样的
            x,_ = attacker.get_model_encoder()(dirty_graph, dirty_graph.ndata["feat"],True)
            loss=attacker.get_feature_loss(_[-1])@attacker.feature_weight
            loss.backward(retain_graph=True )
            optimizer.step()
            optimizer.zero_grad()
        # Optional surrogate-guided edge refinement. self.surrogate is not
        # built by default, so this branch is dormant unless one is attached.
        if(getattr(attacker,"surrogate",None) is not None):
            optimizer=optim.Adam([attacker.weight_edge_gradient_pertubation,attacker.bias_edge_gradient_pertubation],lr=0.01,weight_decay=5e-3)
            optimizer.zero_grad()
            dirty_graph=attacker.build_edges(attacker,pers[best_index]) #perbest 停用之后是一样的
            adj=(dirty_graph.adjacency_matrix().to_dense()+attacker.bias_edge_gradient_pertubation)@attacker.weight_edge_gradient_pertubation
            ndata=dirty_graph.ndata["feat"]
            pred=attacker.surrogate(ndata,adj)
            loss=-torch.nn.functional.nll_loss(pred, dirty_graph.ndata["label"])
            loss.backward(retain_graph=True)
            optimizer.step()
            optimizer.zero_grad()
            attacker.weight_edge_gradient_pertubation=attacker.weight_edge_gradient_pertubation.detach()
            attacker.bias_edge_gradient_pertubation=attacker.bias_edge_gradient_pertubation.detach()
            torch.clamp_(attacker.weight_edge_gradient_pertubation,0,0.5)
            torch.clamp_(attacker.bias_edge_gradient_pertubation,0,1)
            dirty_graph=attacker.build_edges_by_gradient(attacker)
            print(f"!!!梯度更改边loss{loss.item()}")
        attacker.node_mask=torch.ones_like(attacker.graph.ndata["feat"]).to(attacker.device) #将mask复原
        attacker.revise_pertubation()
        
        return ans


    @staticmethod 
    def get_score_by_trans(pers,attacker,classfiyer):
        ans=[]
        for per in pers:
            #dirty_graph=attacker.build_edges(per)
            dirty_graph=attacker.get_graph_with_node_pertubation()
            thresholded_arr = (per > 0.5).astype(int)
            b_matrix = torch.from_numpy(thresholded_arr.reshape(attacker.num_node, attacker.num_node)).to(attacker.device)
            b_matrix.fill_diagonal_(0) #不允许修改自环
            adj_matrix = dirty_graph.adjacency_matrix().to_dense().int()
            xor_matrix = torch.bitwise_xor(adj_matrix, b_matrix)
            xor_matrix = xor_matrix + xor_matrix.T #设置为无向图
            xor_matrix = (xor_matrix > 0).type(torch.int)
            dirty_graph.remove_edges(torch.arange(0, dirty_graph.number_of_edges()).to(attacker.device))
            src, dst = xor_matrix.nonzero(as_tuple=True)
            dirty_graph.add_edges(src, dst)
                
            loss=attacker.get_loss_on_classfiyer(classfiyer,dirty_graph)
            if((thresholded_arr).sum()>(attacker.del_num+attacker.add_num)):
                ans.append(1)
            else:
                encoder=attacker.get_model_encoder()
                _,x = encoder(dirty_graph, dirty_graph.ndata["feat"],True)
                x=x[-1]
                loss2=attacker.get_feature_loss(x)@attacker.feature_weight
                ans.append(loss2.item()
                           -loss.item())
        return ans
    @staticmethod 
    def get_score_by_trans_partial(pers,attacker,classfiyer):
        ans=[]
        for per in pers:
            dirty_graph=attacker.get_graph_with_node_pertubation()
            thresholded_arr = (per > 0.5).astype(int)
            b_matrix = torch.from_numpy(thresholded_arr).to(attacker.device)
            initial_matrix=torch.zeros(attacker.num_node*attacker.num_node,dtype=torch.int64).to(attacker.device)
            initial_matrix.scatter_(0,attacker.indices, b_matrix)  #设置矩阵！
            initial_matrix=initial_matrix.view(attacker.num_node,attacker.num_node)
            initial_matrix.fill_diagonal_(0) #不允许修改自环
            adj_matrix = dirty_graph.adjacency_matrix().to_dense().int()
            xor_matrix = torch.bitwise_xor(adj_matrix, initial_matrix)
            xor_matrix = xor_matrix + xor_matrix.T #设置为无向图
            xor_matrix = (xor_matrix > 0).type(torch.int)
            dirty_graph.remove_edges(torch.arange(0, dirty_graph.number_of_edges()).to(attacker.device))
            src, dst = xor_matrix.nonzero(as_tuple=True)
            dirty_graph.add_edges(src, dst)
            loss=attacker.get_loss_on_classfiyer(classfiyer,dirty_graph)
            if((initial_matrix).sum()>(attacker.del_num+attacker.add_num)):
                ans.append((initial_matrix).sum().item())
            else:
                encoder=attacker.get_model_encoder()
                _,x = encoder(dirty_graph, dirty_graph.ndata["feat"],True)
                x=x[-1]
                loss2=attacker.get_feature_loss(x)@attacker.feature_weight
                ans.append(loss2.item())
        return ans
    def attack_with_ga01_partial(self,classfiyer):
        self.attack_type="01_partial"
        self.update_feature_weight(classfiyer)
        self.update_node_weight()
        self.del_num=int(self.num_edge*self.delta)
        self.add_num=int(self.num_edge*self.beta)
        b = torch.mul(self.node_weight, self.node_weight.view(self.num_node, 1)).view(-1)
        encode_num = 10*(self.add_num+self.del_num)
        values, indices = torch.topk(b, encode_num)
        self.indices=indices
        
        max_bound =np.ones(encode_num)
        min_bound =np.zeros(encode_num)
        kwargs={"attacker":self,"classfiyer":classfiyer}
        optimizer=GA(self.get_score_by_trans_partial,kwargs,min_bound,max_bound,0.2) #使用默认的mutation函数 2%的变异率
        best_score,best_pertubation=optimizer.solve(self.num_iters,self.mute)
        self.edge_pertubation=best_pertubation
        return best_score, best_score
    def attack_with_pso01_partial(self,classfiyer): #只拿部分边来做
        self.attack_type="01_partial"
        self.update_feature_weight(classfiyer)
        self.update_node_weight()
        self.del_num=int(self.num_edge*self.delta)
        self.add_num=int(self.num_edge*self.beta)
        b = torch.mul(self.node_weight, self.node_weight.view(self.num_node, 1)).view(-1)
        encode_num = 3*(self.add_num+self.del_num)
        values, indices = torch.topk(b, encode_num)
        self.indices=indices
        
        max_bound =np.ones(encode_num)
        min_bound =np.zeros(encode_num)
        assert(min_bound.shape[0]==max_bound.shape[0])#如果不同的话需要分开计算
        kwargs={"attacker":self,"classfiyer":classfiyer}
        options = {'c1': 0.5, 'c2': 0.3, 'w':0.9}
        bounds=(min_bound,max_bound)
        self.min_bound=min_bound
        self.max_bound=max_bound
        optimizer = ps.single.GlobalBestPSO(n_particles=10, dimensions=max_bound.shape[0], options=options, bounds=bounds)
        best_score,best_pertubation=optimizer.optimize(self.get_score_by_trans_partial, iters=self.num_iters,**kwargs)
        self.edge_pertubation=best_pertubation
        return best_score, best_score

    #framework
    def attack_with_ga01(self,classfiyer):
        self.attack_type="01"
        self.update_feature_weight(classfiyer)
        self.del_num=int(self.num_edge*self.delta)
        self.add_num=int(self.num_edge*self.beta)
        max_bound =np.ones(self.num_node*self.num_node)
        min_bound =np.zeros(self.num_node*self.num_node)
        assert(min_bound.shape[0]==max_bound.shape[0])#如果不同的话需要分开计算
        kwargs={"attacker":self,"classfiyer":classfiyer}
        self.min_bound=min_bound
        self.max_bound=max_bound
        optimizer=GA(self.get_score_by_trans,kwargs,min_bound,max_bound,0.2) #使用默认的mutation函数 2%的变异率
        best_score,best_pertubation=optimizer.solve(self.num_iters,self.mute)
        self.edge_pertubation=best_pertubation
        return best_score, best_score

    def attack_with_pso01(self,classfiyer):
        self.attack_type="01"
        self.update_feature_weight(classfiyer)
        self.del_num=int(self.num_edge*self.delta)
        self.add_num=int(self.num_edge*self.beta)
        max_bound =np.ones(self.num_node*self.num_node)
        min_bound =np.zeros(self.num_node*self.num_node)
        assert(min_bound.shape[0]==max_bound.shape[0])#如果不同的话需要分开计算
        kwargs={"attacker":self,"classfiyer":classfiyer}
        options = {'c1': 0.5, 'c2': 0.3, 'w':0.9}
        bounds=(min_bound,max_bound)
        self.min_bound=min_bound
        self.max_bound=max_bound
        optimizer = ps.single.GlobalBestPSO(n_particles=10, dimensions=max_bound.shape[0], options=options, bounds=bounds)
        best_score,best_pertubation=optimizer.optimize(self.get_score_by_trans, iters=self.num_iters,**kwargs)
        self.edge_pertubation=best_pertubation
        return best_score, best_score
    def attack_with_pso(self,classfiyer):
        self.attack_type="index"
        self.update_feature_weight(classfiyer)
        src, dst = self.graph.edges()
        src=src.detach().cpu().numpy()
        dst=dst.detach().cpu().numpy()
        for i in range(src.shape[0]):
            self.partion=i
            if(src[i]==dst[i]): break
        del_part=(self.partion)*np.ones(int(self.num_edge*self.delta))
        add_part=(self.num_node*self.num_node-1)*np.ones(int(self.num_edge*self.beta))
        max_bound =np.concatenate((del_part,add_part))#需要解码
        min_bound =np.zeros(int(self.num_edge*self.delta)+int(self.num_edge*self.beta))
        assert(min_bound.shape[0]==max_bound.shape[0])#如果不同的话需要分开计算
        kwargs={"attacker":self,"classfiyer":classfiyer}
        options = {'c1': 0.5, 'c2': 0.3, 'w':0.9}
        bounds=(min_bound,max_bound)
        self.min_bound=min_bound
        self.max_bound=max_bound
        optimizer = ps.single.GlobalBestPSO(n_particles=30, dimensions=max_bound.shape[0], options=options, bounds=bounds)
        best_score,best_pertubation=optimizer.optimize(self.get_score, iters=self.num_iters,**kwargs)
        self.edge_pertubation=best_pertubation
        return best_score, best_score
    def attack_with_gan(self,classfiyer):
        self.gan_model.train()
        self.graph.ndata["feat"].requires_grad=False
        optimizer = create_optimizer(self.optim_type, self.gan_model, self.lr, self.weight_decay)
        for i in range(self.num_iters):
            out_graph=self.gan_model(self.graph)
            dirty_graph=attacker.get_graph_with_node_pertubation()
            b_matrix = out_graph.reshape(self.num_node, self.num_node).int()
            adj_matrix = dirty_graph.adjacency_matrix(scipy_fmt=None).to_dense().int()
            xor_matrix = torch.bitwise_xor(adj_matrix, b_matrix)
            edges_to_add = xor_matrix.nonzero().t()
            edges_to_remove = edges_to_add[:, xor_matrix[edges_to_add[0], edges_to_add[1]] == 0]
            # 更新图g，添加和移除边
            if edges_to_add.size(1) > 0:
                dirty_graph.add_edges(edges_to_add[0], edges_to_add[1])
            if edges_to_remove.size(1) > 0:
                dirty_graph.remove_edges(dirty_graph.edge_ids(edges_to_remove[0], edges_to_remove[1]))
            loss=self.get_loss_on_classfiyer(dirty_graph)
            loss.backward()
            print("loss[%d]" %(loss.item()))
            optimizer.step()
            pass
    def attack_with_ga(self,classfiyer):
        self.attack_type="index"
        self.update_feature_weight(classfiyer)
        src, dst = self.graph.edges()
        src=src.detach().cpu().numpy()
        dst=dst.detach().cpu().numpy()
        for i in range(src.shape[0]):
            self.partion=i
            if(src[i]==dst[i]): break
        del_part=(self.partion)*np.ones(int(self.num_edge*self.delta))
        add_part=(self.num_node*self.num_node-1)*np.ones(int(self.num_edge*self.beta))
        max_bound =np.concatenate((del_part,add_part))#需要解码
        min_bound =np.zeros(int(self.num_edge*self.delta)+int(self.num_edge*self.beta))
        assert(min_bound.shape[0]==max_bound.shape[0])#如果不同的话需要分开计算
        kwargs={"attacker":self,"classfiyer":classfiyer}
        if not hasattr(self,"solver"): #在多次攻击时,需要你保留种群
            if(self.enable_edge_weight==False):
                self.solver=GA(self.attack_type,self.get_score,kwargs,min_bound,max_bound,0.02) #使用默认的mutation函数 2%的变异率
            else:  
                self.solver=GA(self.attack_type,self.get_score,kwargs,min_bound,max_bound,0.02,self.mutation) 
        best_score,best_pertubation=self.solver.solve(self.num_iters,self.mute)
        self.edge_pertubation=best_pertubation
        return best_score, best_score


    def attack_train_loop(self):
        # cora citeseer pubmed ogbn-arxiv
        #return 0

        for i in range(self.N):
            dirty_graph=self.build_dirty_graph()
            sce_loss=self.train_model(dirty_graph)
            final_acc, estp_acc,classfiyer=self.train_f(dirty_graph)

            if(self.writer!=None):self.writer.add_scalar("estp_acc", estp_acc,2*i) #记录信息
            if(self.writer!=None):self.writer.add_scalar("model_sce", sce_loss,2*i)
            self.sce.append(sce_loss.item())
            self.classify_loss.append(estp_acc)
            
            cur_loss,best_loss=self.attack_with_ga(classfiyer)
            
            if(self.writer!=None):self.writer.add_scalar("attackloss", best_loss,i)
            self.attack_loss.append(best_loss)

            dirty_graph=self.build_dirty_graph()
            #sce_loss=self.get_sce_loss(dirty_graph) #攻击后sce的loss如何
            final_acc, estp_acc,classfiyer=self.train_f(dirty_graph)#攻击后训练器的性能
            
            #self.sce.append(sce_loss.item())
            self.classify_loss.append(estp_acc)
            if(self.writer!=None):self.writer.add_scalar("estp_acc", estp_acc,2*i+1)
            if(self.writer!=None):self.writer.add_scalar("model_sce", sce_loss,2*i+1)
        dirty_graph=self.build_dirty_graph()
        sce_loss=self.train_model(dirty_graph)
        final_acc, estp_acc,classfiyer=self.train_f(dirty_graph)
        self.sce.append(sce_loss.item())
        self.classify_loss.append(estp_acc)

class attacker_matrix(attacker):
    def __init__(self,*args):
        super().__init__(args)  # 调用父类的构造器
    def build_edges(self):
        pass

    
def simple_test(tag,key):
    mins=[]
    repeat=3
    for i in range(repeat):
        args = build_args()
        args.dataset="cora"#"citeseer" #背景:
        args = load_best_configs(args, "configs.yml")
        
        #print(args)
        attacker_=attacker(args)
        #attacker_.mute=True
        attacker_.power=50/100.0
        #print("s...................",i,".....................")
        attacker_.N=1
        attacker_.delta=0.000 #删除
        attacker_.beta=0.050 #添加
        attacker_.enable_node_per=False
        attacker_.enable_node_mask=False
        attacker_.enable_edge_per=True
        attacker_.enable_edge_weight=True
        attacker_.enable_feature_weight=False
        attacker_.attack_train_loop()
        #mins.append(max(attacker_.classify_loss)-min(attacker_.classify_loss))
        mins.append(attacker_.classify_loss[0]-attacker_.classify_loss[-1])
        #print("e...................",i,".....................")
    print(tag,"结果",sum(mins)/repeat)
    return mins
if __name__ == "__main__":
    #cProfile.run("simple_test()",sort="cumtime")
    # profiler = cProfile.Profile()
    # profiler.enable()

    # # 运行您的代码

    mins1=simple_test(True,1)
    # mins2=simple_test(False,1)
    
    # mins3=simple_test(True,2)
    # mins4=simple_test(False,2)
    # mins5=simple_test(True,3)
    # mins6=simple_test(False,3)
    # print("true:",sum(mins1),"false:",sum(mins2))
    # print("true:",sum(mins3),"false:",sum(mins4))
    # print("true:",sum(mins5),"false:",sum(mins6))
    # profiler.disable()
    
    
    #args = build_args()
    #args = load_best_configs(args, "configs.yml")
    #print(args)
    # attacker_=attacker(args)
    # print(attacker_.attack_train_loop())
