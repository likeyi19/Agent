from contextlib import nullcontext

import pytest
import torch

from epiagent import train


@pytest.mark.parametrize(('selection', 'expected', 'rates'), [
    ({}, 'LambdaLR', [2 ** -1.5, 2 ** -0.5, 3 ** -0.5, 4 ** -0.5]),
    ({'scheduler': 'LambdaLR'}, 'LambdaLR', [2 ** -1.5, 2 ** -0.5, 3 ** -0.5, 4 ** -0.5]),
    ({'scheduler': 'NoamLR'}, 'NoamLR', [0.5, 0.5, 1.0, (2 / 3) ** 0.5]),
])
def test_shared_trainer_advances_on_skipped_updates(monkeypatch, tmp_path, selection, expected, rates):
    class Scaler:
        def __init__(self):
            self.iteration = 0
            self.current_scale = 1024

        def scale(self, loss):
            return loss

        def get_scale(self):
            return self.current_scale

        def step(self, optimizer):
            self.iteration += 1
            attempted_rates.append(optimizer.param_groups[0]['lr'])
            if self.iteration != 2:
                optimizer.step()

        def update(self):
            if self.iteration == 2:
                self.current_scale /= 2

    class Model(torch.nn.Linear):
        def forward(self, input_ids, **kwargs):
            loss = super().forward(input_ids).square().sum()
            return dict(cca_loss=loss, sr_loss=loss, predicted_cca_accessibility=None)

    monkeypatch.setattr(train, 'GradScaler', Scaler)
    monkeypatch.setattr(train, 'autocast', nullcontext)
    attempted_rates, progress = [], []
    model = Model(1, 1)
    model._iteration_observer = lambda *row: progress.append(row)
    value = torch.ones(1, 1)
    batch = (value, value, [value], value)
    base = 5e-5
    train.fine_tune_epiagent_for_UFE(model, [batch, batch], num_steps=3, save_dir=tmp_path,
        device='cpu', learning_rate=base, warmup_steps=2, is_logging=False, **selection)

    assert progress == [(0, 3, 0), (1, 3, 1), (2, 3, 1), (3, 3, 2)]
    assert model.training_observations == dict(executed_iterations=3, optimizer_updates=2, amp_skipped_updates=1)
    assert attempted_rates == pytest.approx([base * rate for rate in rates[:3]])
    config = model._agent_training_config
    assert (config['scheduler'], config['learning_rate'], config['warmup_steps']) == (expected, base, 2)
    assert config['initial_optimizer_learning_rates'] == [attempted_rates[0]]
    assert config['last_iteration_optimizer_learning_rates'] == [attempted_rates[-1]]
    assert config['final_optimizer_learning_rates'] == pytest.approx([base * rates[3]])
