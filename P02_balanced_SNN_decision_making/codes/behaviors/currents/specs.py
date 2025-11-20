from conex import *
from pymonntorch import *

class NoisyCurrent(Behavior):
    def initialize(self,neurons):
        self.initial_current = self.parameter("I",None,required=True)
        neurons.I = neurons.vector(mode =self.initial_current)

    def forward(self,neurons):
        neurons.I = neurons.vector(self.initial_current) + neurons.vector("normal(0,0.5)")

class PulseCurrent(Behavior):
    def initialize(self,neurons):
        self.current = self.parameter("I",None,required=True)
        neurons.I = neurons.vector(0)
    
    def forward(self,neurons):
        it = neurons.network.iteration
        if it>=20:
            neurons.I = neurons.vector(self.current)

class PulseWithNoiseInBackground(Behavior):
    def initialize(self,neurons):
        self.initial_current = self.parameter("I",None,required=True)
        neurons.I = neurons.vector(mode =self.initial_current)

    def forward(self,neurons):
        itr = neurons.network.iteration
        if itr in [10,11,12] : 
            neurons.I = neurons.vector(self.initial_current+30) 
        else:
            neurons.I = neurons.vector(self.initial_current) + neurons.vector("normal(0,0.5)")


class NoisyThenLinear(Behavior):
    def initialize(self,neurons):
        self.initial_current = self.parameter("I",None,required=True)
        neurons.I = neurons.vector(mode =self.initial_current)

    def forward(self,neurons):
        itr = neurons.network.iteration
        if itr>20:
            x = self.initial_current+(itr-20)*0.1
            if x<=6: 
                neurons.I = neurons.vector(x) 
            else:
                neurons.I = neurons.vector(6) + neurons.vector("normal(0,0.5)")
        else:
            neurons.I = neurons.vector(self.initial_current) + neurons.vector("normal(0,0.5)")