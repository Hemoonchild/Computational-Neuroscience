from pymonntorch import *
from conex import *

class PulsCurrent(Behavior):
    def initialize(self,neurons):
        self.current = self.parameter("I",None,required=True)
        neurons.I = neurons.vector(0)
    
    def forward(self,neurons):
        it = neurons.network.iteration
        pulse = [20+i for i in range(0,2)]+[24+i for i in range(0,2)]+[43+i for i in range(0,2)]+[47+i for i in range(0,2)]
        if it in pulse:
            neurons.I = neurons.vector(self.current)
