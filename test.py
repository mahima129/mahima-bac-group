from pathlib import Path

from dataProcessing import *
from photoToJoints.dataProcessing import _load_bases

#random things I tested

if __name__ == "__main__":


    T_s, S_s, T_h, S_h = _load_bases("female")
    print(T_s.shape, S_s.shape)  # expect (20670,) and (20670, 10)
    print(T_h.shape, S_h.shape)  # expect (20670,) and (20670, 16)
    print(regressBetas(np.zeros(10), "female"))