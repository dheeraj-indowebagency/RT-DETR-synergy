import torch
import pytest
import sys
import types
import importlib.util
import os

# Set up mock for relative imports before loading warmup.py
# warmup.py does: from ..core import register  and  @register()
# We need to set up src, src.core, src.optim in sys.modules

_BASE = os.path.join(os.path.dirname(__file__), '..')

# Create mock src package hierarchy
if 'src' not in sys.modules:
    src_mock = types.ModuleType('src')
    src_mock.__path__ = [os.path.join(_BASE, 'src')]
    sys.modules['src'] = src_mock

if 'src.core' not in sys.modules:
    core_mock = types.ModuleType('src.core')
    core_mock.register = lambda *a, **kw: (lambda cls: cls)  # no-op decorator
    sys.modules['src.core'] = core_mock

if 'src.optim' not in sys.modules:
    optim_mock = types.ModuleType('src.optim')
    optim_mock.__path__ = [os.path.join(_BASE, 'src', 'optim')]
    sys.modules['src.optim'] = optim_mock

# Now load warmup as part of src.optim package
warmup_path = os.path.join(_BASE, 'src', 'optim', 'warmup.py')
spec = importlib.util.spec_from_file_location('src.optim.warmup', warmup_path)
warmup_mod = importlib.util.module_from_spec(spec)
sys.modules['src.optim.warmup'] = warmup_mod
spec.loader.exec_module(warmup_mod)

Warmup = warmup_mod.Warmup
LinearWarmup = warmup_mod.LinearWarmup


def _make_scheduler(lr=0.01):
    model = torch.nn.Linear(10, 10)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    return scheduler, optimizer


class TestLinearWarmup:
    def test_initial_lr_is_small(self):
        scheduler, optimizer = _make_scheduler(lr=0.1)
        warmup = LinearWarmup(scheduler, warmup_duration=10)
        lr = optimizer.param_groups[0]['lr']
        assert lr == pytest.approx(0.01, abs=1e-6)

    def test_lr_increases_during_warmup(self):
        scheduler, optimizer = _make_scheduler(lr=0.1)
        warmup = LinearWarmup(scheduler, warmup_duration=10)

        lrs = [optimizer.param_groups[0]['lr']]
        for _ in range(9):
            warmup.step()
            lrs.append(optimizer.param_groups[0]['lr'])

        for i in range(1, len(lrs)):
            assert lrs[i] >= lrs[i - 1]

    def test_lr_reaches_target_at_end(self):
        target_lr = 0.1
        scheduler, optimizer = _make_scheduler(lr=target_lr)
        warmup = LinearWarmup(scheduler, warmup_duration=5)

        for _ in range(4):
            warmup.step()

        lr = optimizer.param_groups[0]['lr']
        assert lr == pytest.approx(target_lr, abs=1e-6)

    def test_finished_flag(self):
        scheduler, optimizer = _make_scheduler()
        warmup = LinearWarmup(scheduler, warmup_duration=3)
        # __init__ calls step() once (last_step goes -1 -> 0)
        assert warmup.finished() is False
        warmup.step()  # last_step = 1
        assert warmup.finished() is False
        warmup.step()  # last_step = 2
        assert warmup.finished() is False
        warmup.step()  # last_step = 3 >= warmup_duration(3)
        assert warmup.finished() is True

    def test_no_change_after_warmup(self):
        scheduler, optimizer = _make_scheduler(lr=0.1)
        warmup = LinearWarmup(scheduler, warmup_duration=3)

        for _ in range(5):
            warmup.step()

        lr_before = optimizer.param_groups[0]['lr']
        warmup.step()
        lr_after = optimizer.param_groups[0]['lr']
        assert lr_before == lr_after

    def test_state_dict(self):
        scheduler, optimizer = _make_scheduler()
        warmup = LinearWarmup(scheduler, warmup_duration=10)
        warmup.step()
        warmup.step()

        state = warmup.state_dict()
        assert 'last_step' in state
        assert 'warmup_duration' in state
        assert state['last_step'] == 2

    def test_load_state_dict(self):
        scheduler, optimizer = _make_scheduler()
        warmup = LinearWarmup(scheduler, warmup_duration=10)

        state = {'last_step': 5, 'warmup_duration': 10, 'warmup_end_values': [0.01]}
        warmup.load_state_dict(state)
        assert warmup.last_step == 5

    def test_linear_warmup_factor(self):
        scheduler, optimizer = _make_scheduler(lr=0.01)
        warmup = LinearWarmup(scheduler, warmup_duration=10)
        factor = warmup.get_warmup_factor(4)
        expected = min(1.0, 5 / 10)
        assert factor == pytest.approx(expected, abs=1e-6)
