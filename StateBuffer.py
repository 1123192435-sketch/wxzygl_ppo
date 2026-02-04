# StateBuffer.py
import numpy as np


class StateBuffer:
    def __init__(self, max_length=5):
        self.max_length = max_length
        self.states = [np.zeros(37, dtype=np.float32) for _ in range(max_length)]
        self.actions = [np.zeros(37, dtype=np.float32) for _ in range(max_length-1)]
        self.return_to_go = [0.0] * max_length
        self.timesteps = [0] * max_length

    def add(self, state, action, return_to_go, timestep):
        # 检查每个参数是否为None，如果不是None则添加到对应缓冲区
        if state is not None:
            state = np.array(state, dtype=np.float32).flatten()
            self.states.append(state)

        if action is not None:
            action = np.array(action, dtype=np.float32).flatten()
            self.actions.append(action)

        if return_to_go is not None:
            self.return_to_go.append(float(return_to_go))

        if timestep is not None:
            self.timesteps.append(int(timestep))

        # 逐个判断并保持各缓冲区大小
        if len(self.states) > self.max_length:
            self.states.pop(0)

        if len(self.actions) > self.max_length - 1:
            self.actions.pop(0)

        if len(self.return_to_go) > self.max_length:
            self.return_to_go.pop(0)

        if len(self.timesteps) > self.max_length:
            self.timesteps.pop(0)



    def get_sequence(self):

        # 转换为numpy数组
        states = np.array(self.states, dtype=np.float32)
        actions = np.array(self.actions, dtype=np.float32)
        return_to_go = np.array(self.return_to_go, dtype=np.float32)
        timesteps = np.array(self.timesteps, dtype=np.int64)

        return states, actions, return_to_go, timesteps

    def __len__(self):
        return len(self.states)
