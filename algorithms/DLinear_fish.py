import copy
from .DLinear import DLinear

class DLinear_fish(DLinear):
    def reset_weights(self, weights):
        self.load_state_dict(copy.deepcopy(weights))