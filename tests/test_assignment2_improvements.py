import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from utils.activation_compression import estimate_payload_bytes, quantize_dequantize
from utils.meta_learning import first_order_meta_update
from run_assignment2 import write_results


class ActivationCompressionTests(unittest.TestCase):
    def test_int8_quantization_reduces_payload_and_bounds_error(self):
        tensor = torch.linspace(-1, 1, 1024, dtype=torch.float32)

        compressed = quantize_dequantize(tensor)

        self.assertEqual(compressed.shape, tensor.shape)
        self.assertLessEqual(
            (tensor - compressed).abs().max().item(),
            tensor.abs().max().item() / 127,
        )
        self.assertLess(estimate_payload_bytes(tensor), tensor.numel() * tensor.element_size())

    def test_zero_tensor_quantizes_without_nan(self):
        compressed = quantize_dequantize(torch.zeros(8))

        self.assertTrue(torch.isfinite(compressed).all())
        self.assertEqual(torch.count_nonzero(compressed).item(), 0)


class MetaPersonalizationTests(unittest.TestCase):
    def test_first_order_meta_update_changes_shared_initialization(self):
        torch.manual_seed(7)
        model = nn.Linear(2, 2)
        initial_parameters = [parameter.detach().clone() for parameter in model.parameters()]
        client_tasks = [
            (
                [(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))],
                (torch.tensor([[0.8, 0.2], [0.2, 0.8]]), torch.tensor([0, 1])),
            ),
            (
                [(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([1, 0]))],
                (torch.tensor([[0.8, 0.2], [0.2, 0.8]]), torch.tensor([1, 0])),
            ),
        ]

        query_loss = first_order_meta_update(
            model,
            client_tasks,
            F.cross_entropy,
            inner_lr=0.1,
            meta_lr=0.1,
        )

        self.assertTrue(torch.isfinite(torch.tensor(query_loss)))
        self.assertTrue(
            any(
                not torch.equal(initial, updated)
                for initial, updated in zip(initial_parameters, model.parameters())
            )
        )


class AssignmentReportTests(unittest.TestCase):
    def test_comparison_report_calculates_deltas_and_writes_csv(self):
        baseline = {
            "configuration": "Baseline",
            "accuracy": 0.6,
            "macro_f1": 0.5,
            "loss": 1.0,
            "communication_float_bytes": 1000,
            "communication_transmitted_bytes": 1000,
            "log": "baseline.log",
        }
        quantized = {
            "configuration": "Int8 quantization",
            "accuracy": 0.62,
            "macro_f1": 0.52,
            "loss": 0.9,
            "communication_float_bytes": 1000,
            "communication_transmitted_bytes": 250,
            "log": "int8.log",
        }

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            write_results([baseline, quantized], output_dir)

            report = (output_dir / "comparison.md").read_text(encoding="utf-8")
            csv_output = (output_dir / "comparison.csv").read_text(encoding="utf-8")

        self.assertIn("+2.00", report)
        self.assertIn("75.0%", report)
        self.assertIn("Int8 quantization", csv_output)


if __name__ == "__main__":
    unittest.main()
