"""Group split helper to ensure test devices never appear in training."""
from sklearn.model_selection import GroupShuffleSplit

def split_by_device(frame, test_size=.25, seed=17):
    splitter=GroupShuffleSplit(n_splits=1,test_size=test_size,random_state=seed)
    train,test=next(splitter.split(frame,groups=frame.device_id.astype(str)))
    assert set(frame.iloc[train].device_id).isdisjoint(set(frame.iloc[test].device_id))
    return train,test
