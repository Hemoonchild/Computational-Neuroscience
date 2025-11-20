from pymonntorch import *
from conex import *

# class BaseLearning(Behavior):
#     # def __init__(self, *args, **kwargs):
#     #     super().__init__(*args, **kwargs)
#     #     self.add_tag("weight_learning")
#     #     # print("hello-------------")

#     def initialize(self,synapse):
#         self.window = self.parameter("window",default=5)
#         self.size = synapse.src.size
#         self.src_spike = torch.zeros((self.size,0))
#         self.dst_spike = torch.zeros((self.size,0))
#         # print("src",self.src_spike)
#         # print("dst",self.dst_spike)
#         # print("hello-------------")
#         self.cnst_mat = []

#     def compute_dw(self, synapse):
#         return 1

#     def forward(self, synapse):
#         synapse.weights += self.compute_dw(synapse)
#         itr = synapse.src.iteration
        

#         # print(itr)
#         # print(synapse.src.size)
        
#         print(synapse.src.spikes.int())
#         print(synapse.dst.spikes.int())
#         print(synapse.weights)


# class STDP(BaseLearning):
#     def initialize(self,synapse):
#         self.a_plus = self.parameter("a_plus",None,required=True)
#         self.a_minus = self.parameter("a_minus",None,required=True)


#     def compute_dw(self, synapse):
        

#         # return super().compute_dw(synapse)



class FlatSTDP(Behavior):
    def initialize(self,synapse):
        self.a_plus = self.parameter("a_plus",None,required=True)
        self.a_minus = self.parameter("a_minus",None,required=True)
        self.window = self.parameter("window",default=5)

        self.src_spike = torch.zeros((synapse.src.size,0))
        self.dst_spike = torch.zeros((synapse.dst.size,0))
        # print("src",self.src_spike)
        # print("dst",self.dst_spike)

        self.cnst_mat = torch.triu(torch.full((
            self.window,self.window),self.a_plus)) + torch.tril(torch.full((self.window,self.window),self.a_minus),diagonal=-1)
        # print(self.cnst_mat)
        


    def compute_dw(self,synapse):
        # print(synapse.weights.shape)
        self.dw = torch.zeros((synapse.weights.shape[0],synapse.weights.shape[1]))
        for i in range(synapse.src.size):
            for j in range(synapse.dst.size):
                mat = torch.outer(self.src_spike[i],self.dst_spike[j])
                # print(mat)
                self.dw[i][j] = torch.sum(mat*self.cnst_mat)
        # print(self.dw)
        return self.dw

    def forward(self,synapse):
                
        itr = synapse.src.iteration
        
        self.src_itr_spike = synapse.src.spikes.int().unsqueeze(1)
        # if itr==2 or itr==5 or itr==9: self.src_itr_spike[0]=1
        
        self.dst_itr_spike = synapse.dst.spikes.int().unsqueeze(1)
        # if(itr==3 or itr==6 or itr==10): self.dst_itr_spike[0]=1

        self.src_spike = torch.cat((self.src_spike,self.src_itr_spike),dim=1)
        self.dst_spike = torch.cat((self.dst_spike,self.dst_itr_spike),dim=1)

        if(itr>self.window):
            self.src_spike = self.src_spike[:,1:]
            self.dst_spike = self.dst_spike[:,1:]
            synapse.weights += self.compute_dw(synapse)

        # print(self.src_spike)
        # print(self.dst_spike)
        # print(synapse.src.spikes.int().reshape([self.size,1]))
        # print(synapse.dst.spikes.int().shape)
        # print(synapse.weights)
        
        
    


class FlatRSTDP(FlatSTDP):
    def initialize(self, synapse):
        super().initialize(synapse)
        self.tau_c = self.parameter("tau_c",None,required=True)
        self.init_c = self.parameter("init_c",None,required=True)
        synapse.c = synapse.tensor(mode=self.init_c, dim=synapse.weights.shape)

    def forward(self,synapse):
        itr = synapse.src.iteration
        self.src_itr_spike = synapse.src.spikes.int().unsqueeze(1)
        # if itr==2 or itr==5 or itr==9: self.src_itr_spike[0]=1
        
        self.dst_itr_spike = synapse.dst.spikes.int().unsqueeze(1)
        # if(itr==3 or itr==6 or itr==10): self.dst_itr_spike[0]=1

        self.src_spike = torch.cat((self.src_spike,self.src_itr_spike),dim=1)
        self.dst_spike = torch.cat((self.dst_spike,self.dst_itr_spike),dim=1)

        if itr>self.window:
            self.src_spike = self.src_spike[:,1:]
            self.dst_spike = self.dst_spike[:,1:]

            stdp = self.compute_dw(synapse)
            synapse.c += (-synapse.c/self.tau_c) + stdp
            # print("stdp",stdp[0][0])
            # print("c",synapse.c[0][0])
            synapse.weights += synapse.c * synapse.network.dopamine_concentration
            # print("weight",synapse.weights[0][0])
        # print(synapse.weights)


# class TripletSTDP(Behavior):
#     def initialize(self, synapse):
#         self.a_plus_triplet = self.parameter("a_plus_triplet",None,required=True)
#         self.a_minus_triplet = self.parameter("a_minus_triplet",None,required=True)
#         self.window = self.parameter("window",default=10)

#         self.src_spike = torch.zeros((synapse.src.size,0))
#         self.dst_spike = torch.zeros((synapse.dst.size,0))

#     def compute_dw(self,synapse):
#         self.dw = torch.zeros((synapse.weights.shape[0],synapse.weights.shape[1]))
#         for i in range(synapse.src.size):
#             for j in range(synapse.dst.size):
#                 for t1 in range(self.window):
#                     for t2 in range(t1+1,self.window):
#                         self.dw[i][j] += self.a_plus_triplet*self.src_spike[i][t1]*self.dst_spike[j][t1]*self.dst_spike[j][t2]
#                         self.dw[i][j] -= self.a_minus_triplet*self.dst_spike[j][t1]*self.src_spike[i][t1]*self.src_spike[i][t2]
#         return self.dw
    
#     def forward(self,synapse):
#         itr = synapse.src.iteration
        
#         self.src_itr_spike = synapse.src.spikes.int().unsqueeze(1)
#         # if itr==2 or itr==5 or itr==9: self.src_itr_spike[0]=1
        
#         self.dst_itr_spike = synapse.dst.spikes.int().unsqueeze(1)
#         # if(itr==3 or itr==6 or itr==10): self.dst_itr_spike[0]=1

#         self.src_spike = torch.cat((self.src_spike,self.src_itr_spike),dim=1)
#         self.dst_spike = torch.cat((self.dst_spike,self.dst_itr_spike),dim=1)

#         if(itr>self.window):
#             self.src_spike = self.src_spike[:,1:]
#             self.dst_spike = self.dst_spike[:,1:]
#             synapse.weights += self.compute_dw(synapse)

class TripletSTDP(Behavior):
    def initialize(self, synapse):
        # self.a_plus_triplet = self.parameter("a_plus_triplet",None,required=True)
        # self.a_minus_triplet = self.parameter("a_minus_triplet",None,required=True)
        self.A2_plus = self.parameter("A2_plus",7.5e-10)
        self.A2_minus = self.parameter("A2_mins",7e-3)
        self.A3_plus = self.parameter("A3_plus",9.3e-3)
        self.A3_minus = self.parameter("A3_minus",2.3e-4)

    # def compute_dw(self,synapse):
    #     # LTP = self.a_plus_triplet*synapse.pre_trace*synapse.last_post_tr2*synapse.post_spike
    #     # LTD = self.a_minus_triplet*synapse.post_trace1*synapse.pre_spike

    #     pre_trace = synapse.pre_trace.unsqueeze(1)         
    #     post_trace2 = synapse.last_post_tr2.unsqueeze(0)   
    #     post_spike = synapse.post_spike.unsqueeze(0)       
    #     LTP = self.a_plus_triplet * pre_trace * post_trace2 * post_spike


    #     pre_spike = synapse.pre_spike.unsqueeze(1)         
    #     post_trace1 = synapse.post_trace1.unsqueeze(0)    
    #     LTD = -self.a_minus_triplet * pre_spike * post_trace1

    #     # print(LTP-LTD)
    #     return LTP-LTD

    # def compute_dw(self,synapse):
    #     dw = -1*synapse.post_trace1*(self.A2_minus+self.A3_minus*synapse.last_pre_tr2)*synapse.pre_spike 
    #     dw += synapse.pre_trace1*(self.A2_plus+self.A3_plus*synapse.last_post_tr2)*synapse.post_spike
    #     print(dw)

    #     return dw


    def compute_dw(self, synapse):
        
        pre_spike = synapse.pre_spike.unsqueeze(1)
        post_trace1 = synapse.post_trace1.unsqueeze(0)
        last_pre_tr2 = synapse.last_pre_tr2.unsqueeze(1)

        pre_trace1 = synapse.pre_trace1.unsqueeze(1)
        last_post_tr2 = synapse.last_post_tr2.unsqueeze(0)
        post_spike = synapse.post_spike.unsqueeze(0)

        ltd = -1 * post_trace1 * (self.A2_minus + self.A3_minus * last_pre_tr2) * pre_spike
        ltp = pre_trace1 * (self.A2_plus + self.A3_plus * last_post_tr2) * post_spike

        dw = ltd + ltp
        # print(dw)
        return dw


        
    def forward(self,synapse):
        itr = synapse.src.iteration
        # synapse.weights += self.a_plus_triplet*synapse.pre_trace*synapse.last_post_tr2*synapse.post_spike
        # synapse.weights -= self.a_minus_triplet*synapse.post_trace1*synapse.pre_spike
        synapse.weights += self.compute_dw(synapse)

        # synapse.weights = synapse.weights.clip(0.0,1.0)


# class TripletRSTDP(TripletSTDP):
#     def initialize(self, synapse):
#         super().initialize(synapse)
#         self.tau_c = self.parameter("tau_c",None,required=True)
#         self.init_c = self.parameter("init_c",None,required=True)
#         synapse.c = synapse.tensor(mode=self.init_c, dim=synapse.weights.shape)

    
#     def forward(self,synapse):
#         itr = synapse.src.iteration
#         self.src_itr_spike = synapse.src.spikes.int().unsqueeze(1)
#         # if itr==2 or itr==5 or itr==9: self.src_itr_spike[0]=1
        
#         self.dst_itr_spike = synapse.dst.spikes.int().unsqueeze(1)
#         # if(itr==3 or itr==6 or itr==10): self.dst_itr_spike[0]=1

#         self.src_spike = torch.cat((self.src_spike,self.src_itr_spike),dim=1)
#         self.dst_spike = torch.cat((self.dst_spike,self.dst_itr_spike),dim=1)

#         if itr>self.window:
#             self.src_spike = self.src_spike[:,1:]
#             self.dst_spike = self.dst_spike[:,1:]

#             stdp = self.compute_dw(synapse)
#             synapse.c += (-synapse.c/self.tau_c) + stdp
#             synapse.weights += synapse.c * synapse.network.dopamine_concentration
#         # print(synapse.weights)

class TripletRSTDP(TripletSTDP):
    def initialize(self, synapse):
        super().initialize(synapse)
        self.tau_c = self.parameter("tau_c",None,required=True)
        self.init_c = self.parameter("init_c",None,required=True)
        synapse.c = synapse.tensor(mode=self.init_c, dim=synapse.weights.shape)

    
    def forward(self,synapse):
        itr = synapse.src.iteration

        stdp = self.compute_dw(synapse)
        synapse.c += (-synapse.c/self.tau_c) + stdp
        synapse.weights += synapse.c * synapse.network.dopamine_concentration

        # synapse.weights = synapse.weights.clip(0.0,0.1)
        # print(synapse.weights) 