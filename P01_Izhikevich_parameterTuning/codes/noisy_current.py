from conex import *
from pymonntorch import *

class NoisyCurrent(Behavior):
    def initialize(self,neurons):
        self.initial_current = self.parameter("I",None,required=True)
        neurons.I = neurons.vector(mode =self.initial_current)

    def forward(self,neurons):
        neurons.I = neurons.vector(self.initial_current) + neurons.vector("normal(0,1)")
