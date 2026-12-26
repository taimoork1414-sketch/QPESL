"""Opt-in / logging-only extensions to the ESL code. Idempotent: safe to run more than once.

1. --keep_model_objects : load the best weights IN PLACE so the optimizers keep pointing at the live parameters.
2. --no_early_stop      : never stop the generalization phase early.
3. test metrics         : inference() also computes macro-F1 and reports it; a final call reports stage 'inference_final'
                          (test accuracy and macro-F1 of the final models, averaged over clients). Logging only.
4. FMNIST               : environment variable ESL_DATASET=FMNIST makes the data builder use Fashion-MNIST
                          (grayscale converted to 3 channels). Default stays CIFAR-10.
5. partition seed       : environment variable ESL_PARTITION_SEED (default 42) sets the seed of the Dirichlet split.

Usage:  python patch_esl_extensions.py <project_dir>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def patch(path, marker, old, new):
    raw = path.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    if marker in text:
        print(f"already patched ({marker}): {path.name}")
        return
    if text.count(old) != 1:
        sys.exit(f"ANCHOR NOT FOUND exactly once in {path} for {marker} (found {text.count(old)}). Nothing more was changed.")
    text = text.replace(old, new)
    if crlf:
        text = text.replace("\n", "\r\n")
    path.write_bytes(text.encode("utf-8"))
    print(f"patched ({marker}): {path.name}")


ARG = root / "utils" / "argparser.py"
TRN = root / "ImageClassification_Task" / "ic_trainer.py"
BLD = root / "ImageClassification_Task" / "cifarbuilder.py"

# ---- 1 and 2: flags -------------------------------------------------------------------------------------------
patch(ARG, "--keep_model_objects",
      '''        help="Apply a first-order MAML initialization before client personalization"
    )
''',
      '''        help="Apply a first-order MAML initialization before client personalization"
    )

    parser.add_argument(
        "--keep_model_objects",
        action="store_true",
        default=False,
        help="Load best weights in place so the optimizers keep pointing at the live parameters"
    )
''')
patch(ARG, "--no_early_stop",
      '''        help="Load best weights in place so the optimizers keep pointing at the live parameters"
    )
''',
      '''        help="Load best weights in place so the optimizers keep pointing at the live parameters"
    )

    parser.add_argument(
        "--no_early_stop",
        action="store_true",
        default=False,
        help="Never stop the generalization phase early (run all epochs)"
    )
''')
patch(TRN, "keep_model_objects",
      '''            self.clients[c_id].front_model = front
            self.clients[c_id].back_model = back
            self.sc_clients[c_id].center_front_model = center_front
            self.sc_clients[c_id].center_back_model = center_back
''',
      '''            self.clients[c_id].front_model = front
            self.sc_clients[c_id].center_front_model = center_front
            if getattr(self.args, "keep_model_objects", False):
                # load the best weights in place, so the optimizers keep pointing at the live parameters
                self.clients[c_id].back_model.load_state_dict(back.state_dict())
                self.sc_clients[c_id].center_back_model.load_state_dict(center_back.state_dict())
            else:
                self.clients[c_id].back_model = back
                self.sc_clients[c_id].center_back_model = center_back
''')
patch(TRN, "no_early_stop",
      '''                if self.early_stop_counter == 5:
                    self.early_stop = True
''',
      '''                if self.early_stop_counter == 5 and not getattr(self.args, "no_early_stop", False):
                    self.early_stop = True
''')

# ---- 3: test metrics (logging only) ---------------------------------------------------------------------------
patch(TRN, 'def inference(self, tag=',
      '''    def inference(self,):
        """
        run inference on the main test dataset
        """
''',
      '''    def inference(self, tag="inference"):
        """
        run inference on the main test dataset
        """
''')
patch(TRN, "avg_f1=0",
      '''        avg_acc=0
        for c_id in tqdm(self.client_ids,desc="Testing"):
''',
      '''        avg_acc=0
        avg_f1=0
        for c_id in tqdm(self.client_ids,desc="Testing"):
''')
patch(TRN, "f1_client",
      '''            accuracy = correct / total
            #bacc = balanced_accuracy_score(targets, preds)
''',
      '''            accuracy = correct / total
            f1_client = f1_score(
                preds=torch.from_numpy(preds).float(),
                target=torch.from_numpy(targets).long(),
                task='multiclass',
                num_classes=10,
                average='macro'
            ).item()
            avg_f1 += f1_client
            #bacc = balanced_accuracy_score(targets, preds)
''')
patch(TRN, "avg_f1 /= self.num_clients",
      '''        print(f'Average inference score: {avg_acc}')
''',
      '''        print(f'Average inference score: {avg_acc}')
        avg_f1 /= self.num_clients
        self.report_assignment_metrics(tag, len(self.assignment_metrics), avg_acc, avg_f1, 0.0)
''')
patch(TRN, 'self.inference("inference_final")',
      '''                self.test_one_epoch_personalise(epoch)
                self.clear_cache()
                #self.save_models()
                self.inference()
''',
      '''                self.test_one_epoch_personalise(epoch)
                self.clear_cache()
                #self.save_models()
                self.inference()
        self.inference("inference_final")
''')

# ---- 4 and 5: FMNIST option and partition seed ----------------------------------------------------------------
patch(BLD, "ESL_DATASET",
      '''        train_dataset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
        return train_dataset, test_dataset
''',
      '''        if os.environ.get("ESL_DATASET", "CIFAR10").upper() == "FMNIST":
            train_dataset = datasets.FashionMNIST(root=data_root, train=True, download=True, transform=transform)
            test_dataset = datasets.FashionMNIST(root=data_root, train=False, download=True, transform=transform)
            for ds in (train_dataset, test_dataset):
                ds.data = ds.data.numpy()          # uint8 array (N, 28, 28), like CIFAR's .data
                ds.targets = ds.targets.tolist()   # list of ints, like CIFAR's .targets
            return train_dataset, test_dataset
        train_dataset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
        return train_dataset, test_dataset
''')
patch(BLD, "FMNIST_GRAY",
      '''            transform_train, transform_test = self.get_default_transforms()
''',
      '''            transform_train, transform_test = self.get_default_transforms()
            if os.environ.get("ESL_DATASET", "CIFAR10").upper() == "FMNIST":  # FMNIST_GRAY
                gray = transforms.Grayscale(num_output_channels=3)
                transform_train = transforms.Compose([gray, transform_train])
                transform_test = transforms.Compose([gray, transform_test])
''')
patch(BLD, "ESL_PARTITION_SEED",
      '''def setting2_dirch_val2(train_full_dataset, test_full_dataset, num_users):
    np.random.seed(42)  # Set the seed for reproducibility
''',
      '''def setting2_dirch_val2(train_full_dataset, test_full_dataset, num_users):
    np.random.seed(int(os.environ.get("ESL_PARTITION_SEED", "42")))  # ESL_PARTITION_SEED, default 42
''')
print("done")
