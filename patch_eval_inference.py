"""Opt-in, evaluation-only patch: --eval_inference   (apply AFTER patch_esl_extensions.py)

Problem: load_best_models() rebuilds front_model and center_front_model as new objects. They start in
train mode, .eval() is only called on them at start-up, and inference() never calls it, so BatchNorm
may use test-batch statistics in the test pass (validation uses cached activations and is unaffected).

Fix (measurement only): with --eval_inference, inference() puts the four models of every client into eval
mode for the test pass and then restores each model's previous train/eval mode, so training and
validation behave exactly as before. Default (flag off) behaviour is unchanged.

Usage: python patch_eval_inference.py <project_dir>
"""
import sys
from pathlib import Path
root = Path(sys.argv[1])

def patch(path, marker, old, new):
    raw = path.read_bytes().decode("utf-8"); crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    if marker in text:
        print(f"already patched ({marker}): {path.name}"); return
    if text.count(old) != 1:
        sys.exit(f"ANCHOR NOT FOUND exactly once in {path} for {marker} (found {text.count(old)}). Apply patch_esl_extensions.py first. Nothing was changed.")
    text = text.replace(old, new)
    if crlf: text = text.replace("\n", "\r\n")
    path.write_bytes(text.encode("utf-8")); print(f"patched ({marker}): {path.name}")

ARG = root / "utils" / "argparser.py"
TRN = root / "ImageClassification_Task" / "ic_trainer.py"

patch(ARG, "--eval_inference",
'''        help="Load best weights in place so the optimizers keep pointing at the live parameters"
    )
''',
'''        help="Load best weights in place so the optimizers keep pointing at the live parameters"
    )

    parser.add_argument(
        "--eval_inference",
        action="store_true",
        default=False,
        help="Put all client/server models in eval mode during the test-set inference pass (restored afterwards)"
    )
''')

patch(TRN, "_inference_impl",
'''    @torch.no_grad()
    def inference(self, tag="inference"):
''',
'''    @torch.no_grad()
    def inference(self, tag="inference"):
        if not getattr(self.args, "eval_inference", False):
            return self._inference_impl(tag)
        _mods = []
        for _c in self.client_ids:
            _mods += [self.clients[_c].front_model, self.clients[_c].back_model,
                      self.sc_clients[_c].center_front_model, self.sc_clients[_c].center_back_model]
        _was = [m.training for m in _mods]
        for m in _mods:
            m.eval()
        try:
            return self._inference_impl(tag)
        finally:
            for m, t in zip(_mods, _was):
                m.train(t)

    @torch.no_grad()
    def _inference_impl(self, tag="inference"):
''')
print("done")
