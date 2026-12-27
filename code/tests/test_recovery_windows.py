"""Test that training never copies an artificial offset into a target."""
from collections import Counter
import numpy as np
from index_v3 import valid_lengths
from windows_v3 import FrameBank, QUOTAS

def test_truncated_prefix():
    sizes=valid_lengths(64,[18,39])
    assert sizes[0]==16 and sizes[17]==1 and sizes[18]==0 and sizes[19]==16
    assert sizes[38]==1 and sizes[39]==0 and sizes[-1]==1
    for i,k in enumerate(sizes):
        assert i+k<=64 and not {18,39}.intersection(range(i,i+k))
def test_start_and_terminal():
    np.testing.assert_array_equal(valid_lengths(5,[0,4]),[0,3,2,1,0])
def test_step_indexed_sampling():
    bank=FrameBank.__new__(FrameBank)
    bank.groups={i:[(np.arange(200)+1000*i,[],[])] for i in range(17)}
    bank.canonical={i:1000*i for i in range(5,17)}
    bank.paired=[{i:bank.groups[i][0] for i in [0,1]}]
    bank.extra=[(np.arange(20)+18000,[],[])]
    for step in range(1,40):
        x=bank.sample(step)
        np.testing.assert_array_equal(x,bank.sample(step))
        assert Counter(x//1000)==dict(enumerate(QUOTAS))
        assert sum(bank.sample(step,True)>=18000)==32

