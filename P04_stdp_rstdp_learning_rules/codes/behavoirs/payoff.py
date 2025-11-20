from pymonntorch import *
from conex import *


class PayoffUpdate(Payoff):
    def __init__(self, *args, initial_payoff=0, **kwargs):
        super().__init__(*args, initial_payoff=initial_payoff, **kwargs)

    def initialize(self, network):
        super().initialize(network)
        self.a_plus = self.parameter("a_plus",1)
        self.a_mins = self.parameter("a_mins",-1)
    
    def forward(self,network):
        print("itr:",network.iteration)
        print("tar:",network.target)
        print("dec:",network.decision)

        if(network.decision!=-1):
            if(network.decision==network.target):
                network.payoff = self.a_plus
            else:
                network.payoff = self.a_mins

        network.dopamine = torch.tensor([network.dopamine_concentration])