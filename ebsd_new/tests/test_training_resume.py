import csv
import logging
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as training


class StochasticSamples(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        base = torch.arange(4, dtype=torch.float32) / 4 + index / 8
        noise = random.random() + float(np.random.random()) + float(torch.rand(()))
        return {
            'lr_quat': base + noise / 10,
            'hr_quat': base / 3,
            'hr_phase': torch.zeros(1),
        }


class TinyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.dropout = nn.Dropout(0.25)
        self.register_buffer('steps', torch.zeros((), dtype=torch.int64))

    def forward(self, lr_quat, hr_phase):
        if self.training:
            self.steps.add_(1)
        return {'prediction': self.linear(self.dropout(lr_quat))}


class TinyLoss(nn.Module):
    def __init__(self, config):
        super().__init__()

    def forward(self, output, target):
        loss = (output['prediction'] - target['hr_quat']).square().mean()
        value = float(loss.detach())
        return loss, dict(total=value, loss_bcc=value, loss_hcp=value, loss_grad=value)


class TrainingResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.logger = logging.getLogger(f'resume-test-{id(self)}')
        self.logger.handlers = [logging.NullHandler()]
        self.logger.propagate = False

    def run_training(self, name, epochs, seed, resume=None, learning_rate=0.01):
        directory = self.root / name
        config = SimpleNamespace(
            log_dir=str(directory / 'logs'), checkpoint_dir=str(directory / 'checkpoints'),
            resume_checkpoint=str(resume) if resume else None,
            train_hr_dir='', val_hr_dir='', test_hr_dir='', batch_size=2,
            learning_rate=learning_rate, num_epochs=epochs, save_freq=1,
            rot_frobenius_weight=10.0,
        )

        def data_loader(config, mode):
            return DataLoader(StochasticSamples(), batch_size=2, shuffle=mode == 'train')

        original_validate = training.validate

        def validation(model, loader, criterion, device):
            losses = original_validate(model, loader, criterion, device)
            # The first epoch remains best while the optimizer keeps updating.
            losses['total'] = float(model.steps)
            return losses

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with mock.patch.multiple(
            training, config=config, MultiModalSRNet=TinyModel, EBSDCombinedLoss=TinyLoss,
            setup_logger=lambda path: self.logger, get_dataloader=data_loader,
            auto_detect_phase_colors=lambda *args, **kwargs: [(0, 255, 0), (255, 0, 0)],
            validate=validation,
        ), mock.patch.object(torch.cuda, 'is_available', return_value=False):
            # setup_logger normally creates this directory.
            Path(config.log_dir).mkdir(parents=True, exist_ok=True)
            training.main()
        return directory

    def checkpoint(self, directory):
        return torch.load(directory / 'checkpoints' / 'latest.pt', weights_only=True)

    def assert_nested_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for value, expected in zip(left, right):
                self.assert_nested_equal(value, expected)
        else:
            self.assertEqual(left, right)

    def test_main_resume_matches_uninterrupted_adam_rng_history_and_best(self):
        complete = self.run_training('complete', 3, 42)
        initial = self.run_training('initial', 1, 42)
        resumed = self.run_training(
            'resumed', 3, 999, initial / 'checkpoints' / 'latest.pt', learning_rate=0.9)

        expected, actual = self.checkpoint(complete), self.checkpoint(resumed)
        self.assert_nested_equal(actual, expected)
        self.assertEqual(actual['epoch'], 3)
        self.assertEqual(actual['best_loss'], 4)
        self.assertEqual(actual['optimizer']['param_groups'][0]['lr'], 0.01)
        self.assertEqual([row['epoch'] for row in actual['history']], [1, 2, 3])
        self.assertEqual([row['is_best'] for row in actual['history']], [1, 0, 0])
        best = torch.load(resumed / 'checkpoints' / 'best_model.pth', weights_only=True)
        self.assert_nested_equal(best, expected['best_model'])
        TinyModel(None).load_state_dict(best)
        periodic = torch.load(resumed / 'checkpoints' / 'model_ep3.pth', weights_only=True)
        TinyModel(None).load_state_dict(periodic)
        with next((resumed / 'logs').glob('metrics_*.csv')).open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(row['epoch']) for row in rows], [1, 2, 3])

    def test_legacy_weight_checkpoint_starts_fine_tuning(self):
        raw = self.root / 'legacy.pth'
        torch.save(TinyModel(None).state_dict(), raw)
        with self.assertLogs(self.logger, level='WARNING') as logs:
            directory = self.run_training('legacy', 1, 7, raw)
        self.assertIn('只含模型权重', '\n'.join(logs.output))
        state = self.checkpoint(directory)
        self.assertEqual(state['epoch'], 1)
        self.assertEqual(len(state['history']), 1)
        self.assertEqual(state['model']['steps'].item(), 4)
        self.assertTrue(state['optimizer']['state'])

    def test_main_recovers_outputs_after_checkpoint_committed_before_best_write(self):
        complete = self.run_training('reference', 3, 42)
        real_save = training.atomic_torch_save

        def fail_best(value, path):
            if Path(path).name == 'best_model.pth':
                raise OSError('simulated interrupted output write')
            real_save(value, path)

        with mock.patch.object(training, 'atomic_torch_save', side_effect=fail_best):
            with self.assertRaisesRegex(OSError, 'interrupted output'):
                self.run_training('interrupted', 3, 42)
        interrupted = self.root / 'interrupted'
        self.assertEqual(self.checkpoint(interrupted)['epoch'], 1)
        self.assertFalse((interrupted / 'checkpoints' / 'best_model.pth').exists())
        recovered = self.run_training('recovered', 3, 123, interrupted / 'checkpoints' / 'latest.pt')
        self.assert_nested_equal(self.checkpoint(recovered), self.checkpoint(complete))
        self.assertTrue((recovered / 'checkpoints' / 'best_model.pth').is_file())

    def test_failed_atomic_replacement_preserves_previous_checkpoint(self):
        target = self.root / 'latest.pt'
        training.atomic_torch_save({'epoch': 1}, target)
        with mock.patch.object(training.os, 'replace', side_effect=OSError('interrupted replace')):
            with self.assertRaisesRegex(OSError, 'interrupted replace'):
                training.atomic_torch_save({'epoch': 2}, target)
        self.assertEqual(torch.load(target, weights_only=True), {'epoch': 1})
        self.assertEqual(list(self.root.glob('.checkpoint-*')), [])


if __name__ == '__main__':
    unittest.main()
