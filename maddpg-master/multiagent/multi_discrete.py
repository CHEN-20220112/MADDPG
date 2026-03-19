import numpy as np
from gym import spaces

class MultiDiscrete(spaces.Discrete):
    """
    - The multi-discrete action space consists of a series of discrete action spaces with different parameters
    - It can be adapted to both a Discrete action space or a continuous (Box) action space
    - It is useful to represent game controllers or keyboards where each key can be represented as a discrete action space
    - It is parametrized by passing an array of arrays containing [min, max] for each discrete action space
       where the discrete action space can take any integers from `min` to `max` (both inclusive)
    Note: A value of 0 always need to represent the NOOP action.
    e.g. Nintendo Game Controller
    - Can be conceptualized as 3 discrete action spaces:
        1) Arrow Keys: Discrete 5  - NOOP[0], UP[1], RIGHT[2], DOWN[3], LEFT[4]  - params: min: 0, max: 4
        2) Button A:   Discrete 2  - NOOP[0], Pressed[1] - params: min: 0, max: 1
        3) Button B:   Discrete 2  - NOOP[0], Pressed[1] - params: min: 0, max: 1
    - Can be initialized as
        MultiDiscrete([ [0,4], [0,1], [0,1] ])
    """
    def __init__(self, array_of_param_arrays):
        self.low = np.array([x[0] for x in array_of_param_arrays])
        self.high = np.array([x[1] for x in array_of_param_arrays])
        self.num_discrete_space = self.low.shape[0]
        self.n = np.sum(self.high - self.low + 1)
        super(MultiDiscrete, self).__init__(self.n)

    def sample(self, seed=None):
        """
        Randomly sample a vector of discrete actions of size self.num_discrete_space
        Each action in the vector is sampled uniformly from its corresponding range [low, high]
        """
        # 使用新版Gym的随机数生成方式
        if seed is not None:
            np.random.seed(seed)
        random_int = np.random.randint(low=self.low, high=self.high + 1, size=self.num_discrete_space)
        return random_int

    def contains(self, x):
        return len(x) == self.num_discrete_space and (np.all(x >= self.low) and np.all(x <= self.high))

    @property
    def shape(self):
        return self.num_discrete_space,

    def __repr__(self):
        return "MultiDiscrete" + str(self.num_discrete_space)

    def __eq__(self, other):
        return isinstance(other, MultiDiscrete) and np.all(self.low == other.low) and np.all(self.high == other.high)