import math
import pytest
import torch
from src import metrics as m

A = torch.tensor([[0,0],[1,0],[0,2],[1,2]])
P = torch.tensor([.4,.3,.2,.1], dtype=torch.float64)


def test_distribution():
    q = m.align_probabilities(A, A[[0,0,2]], [.2,.3,.5])
    assert torch.allclose(q, torch.tensor([.5,0,.5,0], dtype=q.dtype))
    assert m.total_variation_distance(P,q) == pytest.approx(.4)
    assert m.kl_divergence(P,q) == pytest.approx(.5*math.log(.5/.4)+.5*math.log(.5/.2))
    assert m.kl_divergence(P,P) == pytest.approx(0)
    assert math.isinf(m.kl_divergence([1,0],[0,1]))
    with pytest.raises(ValueError): m.align_probabilities(A, [[2,2]])


def test_gradient_metrics():
    assert m.relative_gradient_error([1,0],[0,1]) == pytest.approx(math.sqrt(2))
    assert m.gradient_cosine_similarity([1,0],[-1,0]) == -1
    assert math.isnan(m.relative_gradient_error([0,0],[1,0]))
    assert math.isnan(m.gradient_cosine_similarity([1,0],[0,0]))


def test_diversity():
    assert m.expected_hedging_loss([1,2,3,4],P) == pytest.approx(2)
    assert m.high_loss_coverage(A,[1,2,3,4], A[[3]]) == 1
    assert m.high_loss_coverage(A,[1,2,3,4], A[[0]]) == 0
    assert m.jump_count_distribution(A,P,D=2).tolist() == pytest.approx([.4,.5,.1])
    assert m.jump_timing_distribution(A,P).tolist() == pytest.approx([.4,.3])
    assert m.jump_type_distribution(A,P,n_jump_types=2).tolist() == pytest.approx([4/7,3/7])
    assert m.failure_mode_statistics(A,[0,-.1,.1],P) == pytest.approx({'gap_risk':.3,'whipsaw':.1,'no_jump':.4})
    assert m.jump_type_distribution(A[:1],n_jump_types=2).tolist() == [0,0]


class Hedger(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
    def loss(self, r):
        return (self.theta*r.sum(1)-1).square()


def test_dro_gradient():
    h = Hedger()
    h.theta.requires_grad_(False)
    r = torch.tensor([.01,.02],dtype=torch.float64)
    s = torch.tensor([0.,-.1,.1],dtype=torch.float64)
    x = (r+s[A]).sum(1)
    truth = (P*2*(2*x-1)*x).sum()/2
    g = m.exact_dro_gradient(h,r,s,A,P,f_scale=2,batch_size=2)
    assert g.item() == pytest.approx(truth.item())
    g2 = m.estimated_dro_gradient(h,r,s,A[[0,0,1,2,3]],[.2,.2,.3,.2,.1],f_scale=2)
    assert g2.item() == pytest.approx(truth.item())
    assert not h.theta.requires_grad and h.theta.grad is None and h.training
    assert h.theta.item() == 2
