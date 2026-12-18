"""Regression tests for the #16 PyTorch demo, if its stack is installed."""
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name == "torch":
        raise unittest.SkipTest("PyTorch não instalado") from error
    raise

from src.feigenbaum_mlp import FeigenbaumMLP


class GrowthTest(unittest.TestCase):
    def test_new_parameters_train_without_resetting_existing_adam(self):
        model = FeigenbaumMLP(4, 6, 2, max_hidden_layers=3, emit=False)
        optimizer = torch.optim.Adam(model.parameters())
        with torch.no_grad():
            for p in (model.input_layer.linear, model.hidden_layers[0].linear):
                p.weight.fill_(0.1)
                p.bias.fill_(0.1)
            model.output_layer.weight[0].fill_(0.15)
            model.output_layer.weight[1].fill_(0.05)
        x = torch.ones(4, 4)
        labels = torch.ones(4, dtype=torch.long)

        def train():
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x), labels).backward()
            optimizer.step()

        train()
        first = model.input_layer.linear.weight
        first_state = optimizer.state[first]
        self.assertEqual(first_state["step"].item(), 1)
        model.hidden_layers[0]._entropy = 1.0
        transition = model.policy_step(optimizer=optimizer)
        self.assertEqual(len(transition["spawned"]), 1)
        c = model.hidden_layers[-1].linear.weight
        self.assertTrue(any(p is c for g in optimizer.param_groups for p in g["params"]))
        before = c.detach().clone()
        train()
        self.assertGreater(torch.linalg.vector_norm(c.grad).item(), 0.0)
        self.assertFalse(torch.equal(before, c))
        self.assertIs(optimizer.state[first], first_state)
        self.assertEqual(first_state["step"].item(), 2)

    def test_eval_does_not_mutate_entropy_or_age(self):
        model = FeigenbaumMLP(4, 6, 2, emit=False)
        model(torch.ones(2, 4))
        layers = [model.input_layer, *model.hidden_layers]
        before = [(l.entropy, l.age) for l in layers]
        model.eval()
        with torch.no_grad():
            model(torch.zeros(2, 4))
        self.assertEqual(before, [(l.entropy, l.age) for l in layers])


if __name__ == "__main__":
    unittest.main()
