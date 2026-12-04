import torch


def transition(stage, natural_stop, was_stopped, resetting, flight, enabled):
    force = (stage == 2) & ~was_stopped & ~resetting & flight & bool(enabled)
    stopped = natural_stop | force
    following = stage.clone()
    following[(stage == 0) & stopped] = 1
    following[(stage == 1) & ~stopped] = 2
    following[stage == 2] = torch.where(stopped[stage == 2], 3, 0)
    following[(stage == 3) & ~stopped] = 0
    following[resetting | ~flight] = 0
    return force, stopped, following


def self_test():
    for enabled in (False, True):
        stage=torch.zeros(3,dtype=torch.long); flight=torch.tensor([True,True,False]);reset=torch.zeros(3,dtype=torch.bool)
        for natural,was,expected in [(True,False,1),(False,True,2),(False,False,3 if enabled else 0),(False,True,0)]:
            force,stopped,stage=transition(stage,torch.full((3,),natural),torch.full((3,),was),reset,flight,enabled)
            assert stage[0]==expected and stage[2]==0
            assert not force[2]
            if not enabled:assert torch.equal(stopped,torch.full((3,),natural))
    stage=torch.tensor([2,2,2]);force,_,new=transition(stage,torch.zeros(3,dtype=torch.bool),torch.zeros(3,dtype=torch.bool),torch.tensor([True,False,False]),torch.tensor([True,True,False]),True)
    assert force.tolist()==[False,True,False] and new.tolist()==[0,3,0]
    print('paired stop math: sequence, disabled equivalence, reset isolation and nonflight exclusion passed')

if __name__=='__main__':self_test()
