from pymonntorch import *
from conex import *


class RandomSelection(Behavior):
    def initialize(self,neurons):
        self.p = self.parameter("p",0.5)
        self.base = self.parameter("base",10)
        self.ratio = self.parameter("ratio",0.01)
        self.T = self.parameter("T",None,required=True)
        self.period = self.parameter("period",20)
        
        self.pattern1 = self.generate_pattern(center=2,neurons=neurons)
        self.pattern2 = self.generate_pattern(center=8,neurons=neurons)

        self.poisson = Poisson(time_window=self.T,ratio=self.ratio)
        self.spikes1 = self.poisson(img=self.pattern1)
        self.spikes2 = self.poisson(img=self.pattern2)

        # self.pat = self.pattern1    
        self.spk = self.spikes1
        self.target = 0
        # print(self.pattern1)
        # print(self.pattern2)



    def generate_pattern(self,center,neurons):
        peak = 255
        sigma = 1
        indices = torch.arange(neurons.size).float()
        pattern = self.base + (peak-self.base) * torch.exp(-((indices - center)**2) / (2 * sigma**2))
        return pattern
    
    def forward(self,neurons):
        itr = neurons.network.iteration
        if(itr%self.period==0):
            rand = torch.rand(1)
            if rand<self.p:
                # print("pattern 1")
                self.spk = self.spikes1
                # neurons.network.target = 0
                self.target = 0
                # neurons.v[self.spikes1[itr].view(-1)] = 0
            else:
                # print("pattern 2")
                self.spk = self.spikes2
                # neurons.network.target = 1
                self.target = 1
                # neurons.v[self.spikes2[itr].view(-1)] = 0

        neurons.v[self.spk[itr-1].view(-1)] = 0
        neurons.network.target = self.target


class DecisionMaker(Behavior):
    def initialize(self,neurons):
        self.window = self.parameter("window",10)
        self.spk1 = 0
        self.spk2 = 0

    def forward(self,neurons):
        itr = neurons.network.iteration-1
        self.spk1 += neurons.spikes[0]
        self.spk2 += neurons.spikes[1]
        # print("1: ", self.spk1)
        # print("2: ", self.spk2)
        neurons.network.decision = -1
        if(itr%self.window==0):
            if(self.spk1>self.spk2):
                neurons.network.decision = 0
            if(self.spk2>self.spk1):
                neurons.network.decision = 1
            self.spk1 = 0
            self.spk2 = 0