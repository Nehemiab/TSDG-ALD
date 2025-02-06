import copy
from .deepar import deepar

class deepar_fish(deepar):
    def reset_weights(self, weights):
        self.load_state_dict(copy.deepcopy(weights))