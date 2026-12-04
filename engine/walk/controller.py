import ctypes as ct
import os
import numpy as np
import onnxruntime as ort

FloatPtr = ct.POINTER(ct.c_float)
Callback = ct.CFUNCTYPE(ct.c_int, FloatPtr, FloatPtr)
lib = None
session = None

def initialize():
    global lib, session
    lib = ct.CDLL(os.environ['WALK_LIBRARY'])
    lib.make_balance.argtypes = [ct.c_double, ct.c_double]
    lib.make_balance.restype = ct.c_void_p
    lib.drop_balance.argtypes = [ct.c_void_p]
    lib.drop_balance.restype = None
    lib.step_balance.argtypes = [ct.c_void_p, FloatPtr, FloatPtr, Callback]
    lib.step_balance.restype = ct.c_int
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(os.environ['WALK_ACTOR'], options, providers=['CPUExecutionProvider'])

class Policy:
    def __init__(self, gains):
        self.handle = lib.make_balance(*gains)
        self.last_error = None
        self.callback = Callback(self.infer)

    def infer(self, obs, out):
        try:
            x = np.ctypeslib.as_array(obs, shape=(450,)).reshape(1,450)
            action, = session.run(['actions'], {'obs':x})
            np.ctypeslib.as_array(out, shape=(12,))[:] = action.reshape(12)
            return 0
        except Exception as exc:
            self.last_error = exc
            return -1

    def run(self, outputs, inputs):
        obs = np.require(inputs['obs'],dtype=np.float32,requirements=['C'])
        if obs.shape != (1,450):
            raise ValueError(obs.shape)
        result = np.empty((1,12),dtype=np.float32)
        if lib.step_balance(self.handle, obs.ctypes.data_as(FloatPtr),result.ctypes.data_as(FloatPtr),self.callback):
            raise RuntimeError('Balance inference failed') from self.last_error
        return [result]

    def close(self):
        if self.handle:
            lib.drop_balance(self.handle)
            self.handle = None
            self.callback = None
